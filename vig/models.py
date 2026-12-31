"""
Model wrappers with one interface used by vig.experiment:

  linear   LR (cls) / Ridge (reg) on DE features            hp grid searched in inner CV
  emocaps  EfficientCapsNetSEEDVIG (repo defaults)          no hp; 30 epochs, early stop on train loss
  eegnet   EEGNet-8,2 on raw EEG                            #epochs searched in inner CV

Every model is trained on ALL training subjects of the outer fold (20 subjects).
Outputs: cls -> [n, 3] class scores; reg -> [n] predicted PERCLOS.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LINEAR_GRID = {'cls': [{'C': c} for c in (1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0)],
               'reg': [{'alpha': a} for a in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7)]}


def set_seed(seed):
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ----------------------------------------------------------------------------- linear
def linear_fit_predict(Xtr, ttr, Xte_list, task, hp):
    from sklearn.linear_model import LogisticRegression, Ridge
    Xtr = Xtr.reshape(len(Xtr), -1)
    if task == 'cls':
        m = LogisticRegression(max_iter=500, C=hp['C'], class_weight='balanced').fit(Xtr, ttr)
        return [m.predict_proba(X.reshape(len(X), -1)) for X in Xte_list]
    m = Ridge(alpha=hp['alpha']).fit(Xtr, ttr)
    return [m.predict(X.reshape(len(X), -1)) for X in Xte_list]


# ----------------------------------------------------------------------------- EmoCaps
EMOCAPS_HP = dict(epochs=30, batch_size=512, lr=5e-4, lr_dec=0.97, patience=4)


def _emocaps_input(E):
    """[n, ch, 4] z-scored -> [n, ch, 4, 1] in [0, 1] (decoder ends in a sigmoid)."""
    return ((np.clip(E, -3, 3) + 3) / 6)[..., None].astype(np.float32)


def emocaps_fit_predict(Xtr, ttr, Xte_list, task, seed):
    """task 'cls': repo EmoCaps (margin loss on the 3 class capsules).
    task 'reg' (P2): the same network; a linear head maps the 3 capsule lengths to PERCLOS through a
    sigmoid and is trained with MSE + the margin loss on the thresholded classes + reconstruction."""
    try:
        from eeg_network import EfficientCapsNetSEEDVIG
        from utils.tools import margin_loss
    except ImportError as err:
        raise ImportError('The EmoCaps baseline (PyTorch port of EmoCaps-Tf) is not included in this repository; '
                          'see THIRD_PARTY.md. Run without the EmoCaps experiments (run_all.py skips them).') from err
    from .data import to_class
    set_seed(seed)
    dev = device()
    hp = EMOCAPS_HP
    Xtr = torch.from_numpy(_emocaps_input(Xtr)).to(dev)
    cls = ttr if task == 'cls' else to_class(np.asarray(ttr))
    Ytr = F.one_hot(torch.from_numpy(np.asarray(cls, dtype=np.int64)), 3).float().to(dev)
    Ptr = torch.from_numpy(np.asarray(ttr, dtype=np.float32)).to(dev) if task == 'reg' else None
    shape = list(Xtr.shape[1:])
    model = EfficientCapsNetSEEDVIG(shape, 3).to(dev)
    head = torch.nn.Linear(3, 1).to(dev) if task == 'reg' else None
    recon_r = 0.0005 * float(np.prod(shape))
    params = list(model.parameters()) + (list(head.parameters()) if head is not None else [])
    opt = torch.optim.Adam(params, lr=hp['lr'])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: max(hp['lr_dec'] ** e, 5e-5 / hp['lr']))
    best, bad = np.inf, 0
    g = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(hp['epochs']):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev, generator=g)
        tot, nb = 0.0, 0
        for i in range(0, len(Xtr), hp['batch_size']):
            idx = perm[i:i + hp['batch_size']]
            _, caps_len, rec = model(Xtr[idx], y=Ytr[idx])
            loss = margin_loss(Ytr[idx], caps_len) + recon_r * F.mse_loss(rec, Xtr[idx])
            if head is not None:
                loss = loss + F.mse_loss(torch.sigmoid(head(caps_len).squeeze(1)), Ptr[idx]) * 10.0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        if tot / nb < best - 1e-4:              # repo rule: early stop on TRAINING loss
            best, bad = tot / nb, 0
        else:
            bad += 1
            if bad >= hp['patience']:
                break
    model.eval()
    outs = []
    with torch.no_grad():
        for X in Xte_list:
            Xt = torch.from_numpy(_emocaps_input(X))
            L = torch.cat([model(Xt[i:i + 4096].to(dev))[1] for i in range(0, len(Xt), 4096)])
            outs.append((torch.sigmoid(head(L).squeeze(1)) if head is not None else L).cpu().numpy())
    return outs


# ----------------------------------------------------------------------------- EEGNet
EEGNET_HP = dict(max_epochs=20, batch_size=256, lr=1e-3, dropout=0.5)


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al. 2018), kernel 64 = half of 128 Hz."""
    def __init__(self, n_ch, n_t, n_out, F1=8, D=2, F2=16, kern=64, drop=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        with torch.no_grad():
            n_feat = self.block2(self.block1(torch.zeros(1, 1, n_ch, n_t))).numel()
        self.fc = nn.Linear(n_feat, n_out)

    def forward(self, x):
        return self.fc(self.block2(self.block1(x.unsqueeze(1))).flatten(1))

    def max_norm(self):
        with torch.no_grad():
            w = self.block1[2].weight
            w.copy_(torch.renorm(w, 2, 0, 1.0))
            self.fc.weight.copy_(torch.renorm(self.fc.weight, 2, 0, 0.25))


def _gather(X, idx, ctx=None):
    """Batch of windows; with ctx [N, c] (indices of the c most recent windows of the same session,
    oldest first) the c windows are concatenated in time -> [B, C, c*T] (P2 temporal context)."""
    if ctx is None:
        return X[idx]
    x = X[ctx[idx]]                                   # [B, c, C, T]
    return x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)


def _eegnet_out(model, X, idx, task, bs=2048, ctx=None, linear=False):
    model.eval()
    with torch.no_grad():
        o = torch.cat([model(_gather(X, idx[i:i + bs], ctx)) for i in range(0, len(idx), bs)])
    return (torch.softmax(o, 1) if task == 'cls' else o.squeeze(1) if linear else torch.sigmoid(o.squeeze(1))).cpu().numpy()


# ----------------------------------------------------------------------------- P4-1: other raw-EEG baselines
# braindecode implementations; same input, alignment, epoch search (1-20) and loss as EEGNet. Optimiser settings
# follow the original papers: ShallowConvNet AdamW lr 6.25e-4 (braindecode default for this model),
# EEG-Conformer Adam lr 2e-4, betas (0.5, 0.999) (Song et al. 2023).
DEEP_MODELS = ('eegnet', 'shallow', 'conformer', 'cbramod', 'labram', 'vignet', 'icnn', 'deformer', 'gru')
# P4-2 CBraMod fine-tuning (Wang et al. 2025): AdamW, backbone lr 1e-4, head lr 1e-3, weight decay 0.05, gradient
# clipping 1.0, as in the authors' fine-tuning scripts. Epochs 1-5 by the same inner CV (compute budget; the
# pre-trained backbone converges within a few epochs).
DEEP_EPOCHS = {'cbramod': 5, 'labram': 5}     # LaBraM: same fine-tuning settings as CBraMod
LABRAM_RECIPE = dict(lr=5e-4, layer_decay=0.65, weight_decay=0.05, min_lr=1e-6)   # P8 (LaBraM authors' fine-tuning)
DEEP_OPT = {'eegnet': dict(cls='Adam', lr=1e-3), 'shallow': dict(cls='AdamW', lr=6.25e-4, weight_decay=0.0),
            'conformer': dict(cls='Adam', lr=2e-4, betas=(0.5, 0.999)),
            # P9-M fatigue networks, optimiser as in each authors' code (VIGNet / InterpretableCNN: Adam 1e-3;
            # EEG-Deformer: Adam 1e-3, weight decay 1e-5; its cosine schedule over 200 epochs is not used, epochs 1-20 by inner CV)
            'vignet': dict(cls='Adam', lr=1e-3), 'icnn': dict(cls='Adam', lr=1e-3),
            'deformer': dict(cls='Adam', lr=1e-3, weight_decay=1e-5),
            'gru': dict(cls='Adam', lr=1e-3)}


def build_deep(arch, n_ch, n_t, n_out, drop=0.5, sfreq=128, ch_names=None):
    if arch == 'eegnet':
        return EEGNet(n_ch, n_t, n_out, drop=drop)
    if arch == 'shallow':
        from braindecode.models import ShallowFBCSPNet
        return ShallowFBCSPNet(n_chans=n_ch, n_outputs=n_out, n_times=n_t, sfreq=sfreq, final_conv_length='auto')
    if arch == 'cbramod':
        from .cbramod import CBraModNet
        return CBraModNet(n_out)
    if arch == 'labram':
        from .labram import LaBraMNet
        return LaBraMNet(ch_names, n_out)
    if arch == 'vignet':                         # P9-M: n_t = number of DE bands (input [N, C, bands])
        from .fatigue_nets import VIGNet
        return VIGNet(n_ch, n_t, n_out)
    if arch == 'gru':                            # 2026-12-22: causal GRU over the last c windows (input [N, C, c * bands])
        from .fatigue_nets import CausalGRU
        return CausalGRU(n_ch, n_t, n_out, drop=drop)
    if arch == 'icnn':
        from .fatigue_nets import InterpretableCNN
        return InterpretableCNN(n_ch, n_t, n_out)
    if arch == 'deformer':                       # temporal kernel Odd[0.1 fs] (EEG-Deformer README)
        from .fatigue_nets import Deformer
        k = int(round(0.1 * sfreq)); k += (k % 2 == 0)
        return Deformer(num_chan=n_ch, num_time=n_t, temporal_kernel=k, num_classes=n_out)
    if arch == 'conformer':
        from braindecode.models import EEGConformer
        return EEGConformer(n_chans=n_ch, n_outputs=n_out, n_times=n_t, sfreq=sfreq)
    raise ValueError(arch)


def session_mse(o, y, g, n):
    """Within-session loss: squared error after the mean error of every session (g: 0..n-1) in the batch has been removed."""
    e, M = o - y, F.one_hot(g, n).to(o.dtype)
    mean = (M.T @ e) / M.sum(0).clamp(min=1)
    return ((e - M @ mean) ** 2).mean()


def eegnet_train(X, t, tr_idx, task, epochs, seed, eval_idx=(), ctx=None, arch='eegnet', ch_names=None, stride=None,
                 partial=None, loss_log=None, recipe=None, bb_lr=None, sched_epochs=None, groups=None, linear=False):
    """Train for a FIXED number of epochs on windows tr_idx of X.
    X [N, C, T] and t [N] live on the device once; batches are gathered by index
    (no per-fold copies). Returns (model, curves): curves[e][j] = output on
    eval_idx[j] after epoch e+1.  groups [N]: session of every window (regression with the within-session loss).
    linear: no sigmoid at the output; the within-session loss does not fix the level, so a bounded output can drift to its limit and stop learning."""
    set_seed(seed)
    hp = EEGNET_HP
    dev = X.device
    n_out = 3 if task == 'cls' else 1
    n_t = X.shape[2] * (1 if ctx is None else ctx.shape[1])
    model = build_deep(arch, X.shape[1], n_t, n_out, drop=hp['dropout'], ch_names=ch_names).to(dev)
    if arch in ('cbramod', 'labram'):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        bb, hd = ((model.backbone.parameters(), model.head.parameters()) if arch == 'cbramod'
                  else (model.backbone_parameters(), model.head_parameters()))
        if partial == 'last2' and arch == 'cbramod':   # P7-2: only the last 2 transformer layers (+ head) are trained
            for p_ in model.backbone.parameters():
                p_.requires_grad = False
            for lay in model.backbone.encoder.layers[-2:]:
                for p_ in lay.parameters():
                    p_.requires_grad = True
            bb = [p_ for p_ in model.backbone.parameters() if p_.requires_grad]
        if recipe == 'labram' and arch == 'labram':     # P8: the authors' recipe (layer decay 0.65, base lr 5e-4)
            opt = torch.optim.AdamW(model.layer_decay_groups(LABRAM_RECIPE['lr'], LABRAM_RECIPE['layer_decay'],
                                                             LABRAM_RECIPE['weight_decay']))
        else:                                           # bb_lr: P8 lower backbone learning rate
            opt = torch.optim.AdamW([{'params': bb, 'lr': bb_lr or 1e-4}, {'params': hd, 'lr': 1e-3}],
                                    weight_decay=0.05)
    else:
        o_hp = dict(DEEP_OPT[arch])
        opt = getattr(torch.optim, o_hp.pop('cls'))(model.parameters(), **o_hp)
    if task == 'cls':
        cnt = torch.bincount(t[tr_idx], minlength=3).float()
        wts = cnt.sum() / (3 * cnt.clamp(min=1))
    g = torch.Generator(device=dev).manual_seed(seed)
    if arch in ('cbramod', 'labram'):          # every 4th training window (see configs/experiments.yaml, p4_2)
        tr_idx = tr_idx[::stride or 4]
    sched = None
    if recipe == 'labram':                     # 1 warm-up epoch, then cosine decay over sched_epochs (the inner-CV maximum,
        import math                            # so the curve at epoch e equals a final fit stopped at e)
        per_ep = math.ceil(len(tr_idx) / hp['batch_size'])
        total, warm = (sched_epochs or epochs) * per_ep, per_ep
        floor = LABRAM_RECIPE['min_lr'] / LABRAM_RECIPE['lr']
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                                  max(floor, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))))
    curves = []
    n_g = None if groups is None else int(groups.max()) + 1
    for _ in range(epochs):
        model.train()
        ep_loss, n_b = 0.0, 0
        perm = tr_idx[torch.randperm(len(tr_idx), device=dev, generator=g)]
        for i in range(0, len(perm), hp['batch_size']):
            idx = perm[i:i + hp['batch_size']]
            o = model(_gather(X, idx, ctx))
            loss = (F.cross_entropy(o, t[idx], weight=wts) if task == 'cls'
                    else F.mse_loss(torch.sigmoid(o.squeeze(1)), t[idx]) if groups is None
                    else session_mse(o.squeeze(1) if linear else torch.sigmoid(o.squeeze(1)), t[idx], groups[idx], n_g))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if arch in ('cbramod', 'labram'):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            if loss_log is not None:
                ep_loss += float(loss.detach()); n_b += 1
            if arch == 'eegnet':
                model.max_norm()
        if loss_log is not None:
            loss_log.append(ep_loss / max(n_b, 1))
        if eval_idx:
            curves.append([_eegnet_out(model, X, ix, task, ctx=ctx, linear=linear) for ix in eval_idx])
    return model, curves
