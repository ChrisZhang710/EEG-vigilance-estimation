"""
Domain-generalization networks on the features of the ridge model (post hoc; the plan was written before the runs).

Ma et al. (2019, ICONIP, "Reducing the subject variability of EEG signals with adversarial domain generalization") report
that DG-DANN and DResNet beat a linear baseline on SEED-VIG under leave-one-subject-out validation (EEG + EOG). This
script tests that class of models under the protocol of this paper. CPU only; about 1 h per set and core with a C compiler.

models   MLP          feature layer (64 ReLU) + predictor (64 ReLU -> sigmoid)
         DG-DANN      + domain classifier over the training subjects behind a gradient reversal layer
         DResNet      DG-DANN whose feature layer has common weights + one set of biased weights per training subject;
                      a new subject is predicted with the common weights only
         DANN-calib   domain classifier "training windows vs the unlabeled 5-min calibration of the held-out subjects"
choices  learning rate {1e-4, 1e-3}, lambda {0.001, 0.01, 0.1, 1}, epochs 1-20 and the EMA factor: inner group 4-fold on
         the training subjects, mean per-subject Pearson r (as for every other network); three seeds.
The paper gives no layer sizes; the sizes above were fixed before the first run.

  python scripts/domain_generalization.py --set realtime        # SEED-VIG, features of Ridge-8 (real time)
  python scripts/domain_generalization.py --set offline         #           features of Ridge-8 (offline)
  python scripts/domain_generalization.py --set eog             #           8 electrodes + 6 EOG features (real time)
  python scripts/domain_generalization.py --set driving         # driving dataset (real time, log RT)
  python scripts/domain_generalization.py --set realtime --within   # within-session loss (also --set driving) -> dg_<set>_within
  python scripts/domain_generalization.py --diagnose            # is the subject still recognisable from the features?
  python scripts/domain_generalization.py --analyse             # tests against the ridge -> runs/2026-12-28/domain_generalization.json
"""
import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUNS, OUT = ROOT / 'runs' / '2026-11-23', ROOT / 'runs' / '2026-12-28'
SETS = {'realtime': 'realtime__Ridge-8', 'offline': 'offline__Ridge-8', 'eog': 'realtime__Ridge-8-EOG',
        'driving': 'cao/realtime__Ridge-ours8'}
MODELS = ('MLP', 'DG-DANN', 'DResNet', 'DANN-calib')
LRS, LAMS = (1e-4, 1e-3), (1e-3, 1e-2, 1e-1, 1.0)
HID, BATCH, EPOCHS, SEEDS, CLIP = 64, 256, 20, 3, 10.0


def configs():
    c = [('MLP', lr, 0.0) for lr in LRS]
    for m in MODELS[1:]:
        c += [(m, lr, lam) for lr in LRS for lam in LAMS]
    return c


def load(name):
    """-> X [N, F], y (regression target in [0, 1]-like units), valid, meta, scoring mask, calibration mask"""
    if name == 'driving':
        from vig.cao_bench import ALL, MONTAGES, de_features, load_meta
        m = load_meta()
        X = de_features('realtime', m)[:, [ALL.index(c) for c in MONTAGES['ours8']]].reshape(len(m['t']), -1)
        y = m['perclos'].astype(np.float64)
        valid = np.isfinite(y)
    else:
        from vig.constants import DATA, GREEDY8
        from vig.data import channel_idx, load_de, load_meta, zscore_sessions
        m = load_meta()
        y, valid = m['perclos'].astype(np.float64), np.ones(len(m['t']), bool)
        if name == 'eog':
            F = np.load(DATA / 'X_p8_eeg8_eog.npy').astype(np.float64)
            X = zscore_sessions(F.reshape(len(F), -1, 1), m['session'], 'calib')[:, :, 0]
        else:
            X = load_de('lds' if name == 'offline' else 'causal', 'full' if name == 'offline' else 'calib')
            X = X[:, channel_idx(GREEDY8)].reshape(len(y), -1)
    X = np.clip(X, -CLIP, CLIP).astype(np.float32)
    calib = m['t'] < 38
    return X, y, valid, m, valid & ~calib, calib


def weights(seed, a, b, k):
    """range of torch.nn.Linear, U(-1/sqrt(a), 1/sqrt(a)); the same start for every configuration of a seed"""
    return ((np.random.default_rng([int(seed), k]).random((a, b)) * 2 - 1) / a ** .5).astype(np.float32)


def draws(seed, n, n_cal):
    """per epoch: order of the training windows and the calibration windows drawn for DANN-calib"""
    r = np.random.default_rng(int(seed))
    z = [(r.permutation(n), r.integers(0, n_cal, n)) for _ in range(EPOCHS)]
    return np.stack([v[0] for v in z]), np.stack([v[1] for v in z])


def clib():
    """compiled training loop (about ten times faster); None without a C compiler"""
    src = Path(__file__).with_suffix('.c')
    so = Path(tempfile.gettempdir()) / f'vig_dg_{os.getpid()}.so'
    cc = shutil.which('gcc') or shutil.which('cc')
    if not cc or subprocess.run([cc, '-O3', '-march=native', '-ffast-math', '-funroll-loops', '-w', '-shared', '-fPIC', '-o', str(so), str(src), '-lm'] + (
            ['-mprefer-vector-width=512'] if 'avx512f' in Path('/proc/cpuinfo').read_text() else [])).returncode:
        return None
    return ctypes.CDLL(str(so))


def train_bank_c(X, y, dom, n_dom, tr, te, cal, cfgs, seeds, lib):
    """same computation as train_bank (checked: identical up to the accumulation of rounding differences)"""
    f = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    i = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    I = lambda a: np.ascontiguousarray(a, np.int32)
    X, y, dom, tr, te, cal, F = np.ascontiguousarray(X), y.astype(np.float32), I(dom), I(tr), I(te), I(cal), X.shape[1]
    out = np.zeros((len(cfgs), len(seeds), EPOCHS, len(te)), np.float32)
    for s, seed in enumerate(seeds):
        W = [weights(seed, *k) for k in ((F, HID, 0), (HID, HID, 1), (HID, 1, 2), (HID, HID, 3), (HID, n_dom, 4))]
        perm, pick = map(I, draws(seed, len(tr), len(cal)))
        for c, (m, lr, lam) in enumerate(cfgs):
            assert lib.train(f(X), F, f(y), i(dom), n_dom, i(tr), len(tr), i(cal), i(te), len(te), MODELS.index(m), ctypes.c_float(lr),
                             ctypes.c_float(lam), EPOCHS, i(perm), i(pick), *map(f, W), f(out[c, s])) == 0
    return out.transpose(2, 0, 1, 3)


def train_bank(X, y, dom, n_dom, tr, te, cal, cfgs, seeds, torch, features=False):
    """Train len(cfgs) x len(seeds) networks at once. -> predictions [epoch, cfg, seed, len(te)]"""
    C, S = len(cfgs), len(seeds)
    M, F = C * S, X.shape[1]
    kind = [c[0] for c in cfgs for _ in seeds]
    lr = torch.tensor([c[1] for c in cfgs for _ in seeds]).view(M, 1, 1)
    lam = torch.tensor([c[2] for c in cfgs for _ in seeds]).view(M, 1, 1)
    is_res = torch.tensor([k == 'DResNet' for k in kind])
    is_cal = torch.tensor([k == 'DANN-calib' for k in kind])
    res, cb = torch.where(is_res)[0], torch.where(is_cal)[0]
    dg = torch.where(~is_cal)[0]

    def init(a, b, k):
        return torch.stack([torch.from_numpy(weights(s, a, b, k)) for s in seeds]).repeat(C, 1, 1).clone()
    P = {'Wf': init(F, HID, 0), 'bf': torch.zeros(M, 1, HID), 'Wp': init(HID, HID, 1), 'bp': torch.zeros(M, 1, HID),
         'Wo': init(HID, 1, 2), 'bo': torch.zeros(M, 1, 1), 'Wd': init(HID, HID, 3), 'bd': torch.zeros(M, 1, HID),
         'Wk': init(HID, n_dom, 4), 'bk': torch.zeros(M, 1, n_dom),
         'Wr': torch.zeros(len(res), n_dom, F, HID), 'br': torch.zeros(len(res), n_dom, HID)}
    for p in P.values():
        p.requires_grad_(True)
    m1 = {k: torch.zeros_like(p) for k, p in P.items()}
    m2 = {k: torch.zeros_like(p) for k, p in P.items()}
    lr_of = {k: (lr[res].view(-1, 1, 1, 1) if k == 'Wr' else lr[res] if k == 'br' else lr) for k in P}
    Xt, yt, dt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(dom)
    xe, tr_t, cal_t = Xt[te], torch.from_numpy(tr), torch.from_numpy(cal)
    n, step, preds = len(tr), 0, []
    order = [draws(s, n, len(cal)) for s in seeds]
    seed_of = torch.arange(S).repeat(C)
    for ep in range(EPOCHS):
        perm = torch.from_numpy(np.stack([o[0][ep] for o in order]))
        pick = torch.from_numpy(np.stack([o[1][ep] for o in order]))
        for i in range(0, n - BATCH + 1, BATCH):
            b = tr_t[perm[:, i:i + BATCH]]                   # [S, B]
            x = Xt[b][seed_of]                               # [M, B, F]
            yb, db = yt[b][seed_of], dt[b][seed_of]
            h = torch.baddbmm(P['bf'], x, P['Wf'])
            if len(res):                                     # biased weights of the sample's own training subject
                ix = torch.arange(len(res)).unsqueeze(1)
                w = P['Wr'][ix, db[res]].reshape(-1, F, HID)                          # [R x B, F, HID]
                hr = torch.bmm(x[res].reshape(-1, 1, F), w).view(len(res), BATCH, HID) + P['br'][ix, db[res]]
                h = h.index_add(0, res, hr)
            f = torch.relu(h)
            o = torch.sigmoid(torch.baddbmm(P['bo'], torch.relu(torch.baddbmm(P['bp'], f, P['Wp'])), P['Wo'])).squeeze(2)
            loss = ((o - yb) ** 2).mean(1).sum()

            def domain(fx, ix):
                rv = -lam[ix] * fx + (1 + lam[ix]) * fx.detach()                      # gradient reversal
                z = torch.relu(torch.baddbmm(P['bd'][ix], rv, P['Wd'][ix]))
                return torch.baddbmm(P['bk'][ix], z, P['Wk'][ix])
            on = dg[lam[dg, 0, 0] > 0]
            if len(on):
                z = domain(f[on], on)
                loss = loss + torch.nn.functional.cross_entropy(z.reshape(-1, n_dom), db[on].reshape(-1), reduction='sum') / BATCH
            if len(cb):                                      # source (label 0) against the unlabeled calibration windows (label 1)
                xc = Xt[cal_t[pick[:, i:i + BATCH]]][seed_of[cb]]
                fc = torch.relu(torch.baddbmm(P['bf'][cb], xc, P['Wf'][cb]))
                z = torch.cat([domain(f[cb], cb), domain(fc, cb)], 1)[..., :2]
                t = torch.cat([torch.zeros(BATCH), torch.ones(BATCH)]).long().repeat(len(cb))
                loss = loss + torch.nn.functional.cross_entropy(z.reshape(-1, 2), t, reduction='sum') / (2 * BATCH)
            grads = torch.autograd.grad(loss, list(P.values()), allow_unused=True)
            step += 1
            with torch.no_grad():                            # Adam
                for (k, p), g in zip(P.items(), grads):
                    if g is None:
                        continue
                    m1[k].mul_(.9).add_(g, alpha=.1)
                    m2[k].mul_(.999).addcmul_(g, g, value=.001)
                    p.sub_(lr_of[k] * (m1[k] / (1 - .9 ** step)) / ((m2[k] / (1 - .999 ** step)).sqrt() + 1e-8))
        with torch.no_grad():                                # common weights only
            f = torch.relu(torch.matmul(xe, P['Wf']) + P['bf'])
            o = torch.sigmoid(torch.matmul(torch.relu(torch.matmul(f, P['Wp']) + P['bp']), P['Wo']) + P['bo'])
            preds.append(o.squeeze(2).view(C, S, -1).numpy().copy())
    if features:                                             # feature layer of the training windows, for diagnose()
        return torch.relu(torch.matmul(Xt[tr], P['Wf']) + P['bf']).detach().numpy()
    return np.stack(preds)


def diagnose():
    """does the adversarial branch work?  Accuracy of a linear classifier of the training subject (20 classes, chance 5 %) on the
    feature layer after 10 epochs, six of the 21 folds, real-time features -> runs/2026-12-28/dg_diagnose.json"""
    import torch
    from sklearn.linear_model import LogisticRegression
    from vig.splits import outer_splits
    global EPOCHS
    EPOCHS = 10
    X, y, _, meta, _, calib = load('realtime')
    sub, acc = meta['subject'], []
    cfgs = [('MLP', 1e-3, 0.0)] + [(m, 1e-3, lam) for m in ('DG-DANN', 'DResNet') for lam in LAMS]
    for _, tr, te in list(outer_splits(sub))[::4]:
        dom = np.zeros(len(y), np.int64)
        for k, s in enumerate(np.unique(sub[tr])):
            dom[sub == s] = k
        F = train_bank(X, y, dom, 20, tr, te, te[calib[te]], cfgs, [1], torch, features=True)
        ix = np.random.default_rng(0).permutation(len(tr))
        a, b = ix[:5000], ix[-5000:]
        acc.append([LogisticRegression(max_iter=300).fit((f[a] - f[a].mean(0)) / (f[a].std(0) + 1e-6), dom[tr][a]).score(
            (f[b] - f[a].mean(0)) / (f[a].std(0) + 1e-6), dom[tr][b]) for f in F])
        print(np.round(acc[-1], 3), flush=True)
    r = {f'{m}, lambda {lam}': float(v) for (m, _, lam), v in zip(cfgs, np.mean(acc, 0))}
    (OUT / 'dg_diagnose.json').write_text(json.dumps(r, indent=1))
    print(r)


def ema_cols(x, a, sess):
    if not a:
        return x
    o = np.empty_like(x)
    for s in np.unique(sess):
        m = np.where(sess == s)[0]
        o[m], _ = lfilter([1 - a], [1, -a], x[m], axis=0, zi=a * x[m][:1])
    return o


def mean_r(x, y, sub, mask):
    """mean per-subject Pearson r of every column"""
    R = []
    for s in np.unique(sub[mask]):
        m = mask & (sub == s)
        a, b = x[m] - x[m].mean(0), y[m] - y[m].mean()
        d = np.sqrt((a ** 2).sum(0) * (b ** 2).sum())
        R.append(np.where(d > 1e-9, (a * b[:, None]).sum(0) / np.maximum(d, 1e-12), 0.0))
    return np.mean(R, 0)


def run(name, part=(0, 1), limit=1e9, within=False):
    from vig.constants import SEED
    from vig.metrics import ALPHAS, causal_ema
    from vig.splits import inner_splits, outer_splits
    lib, bank = clib(), train_bank_c
    if lib is None:
        import torch as lib
        lib.set_num_threads(1)
        bank = train_bank
    start = time.time()
    X, y, valid, meta, mask, calib = load(name)
    sub, sess, N, cfgs = meta['subject'], meta['session'], len(y), configs()
    d = OUT / f"dg_{name}{'_within' if within else ''}"
    d.mkdir(parents=True, exist_ok=True)
    if within:                                               # squared error after the mean error of every session in the batch is removed
        assert bank is train_bank_c, 'the within-session loss needs a C compiler'
        grp = np.unique(sess, return_inverse=True)[1].astype(np.int32)
        lib.set_groups(grp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), int(grp.max()) + 1)
    units = [(t, k) for t in outer_splits(sub) for k in range(SEEDS)]
    for u, ((test_s, tr, te), k) in enumerate(units):        # one held-out subject and one seed
        ck, t0 = d / f'fold_{test_s}_{k}.npz', time.time()
        if ck.exists() or u % part[1] != part[0] or t0 - start > limit:
            continue
        fit = tr[valid[tr]]
        lo, hi = np.percentile(y[fit], [1, 99]) if name == 'driving' else (0.0, 1.0)     # sigmoid range, as the other networks
        yy = np.clip((np.where(valid, y, lo) - lo) / (hi - lo), 0, 1)
        subs = np.unique(sub[tr])
        dom, pos = np.zeros(N, np.int64), np.full(N, -1)
        for j, s in enumerate(subs):
            dom[sub == s] = j
        seed, pos[tr] = SEED + 100 * int(test_s) + 1000 * k, np.arange(len(tr))
        oof = np.full((EPOCHS, len(cfgs), len(tr)), np.nan, np.float32)
        for j, (itr, iva) in enumerate(inner_splits(sub, tr)):
            oof[..., pos[iva]] = bank(X, yy, dom, len(subs), itr[valid[itr]], iva, iva[calib[iva]], cfgs, [seed + j + 1], lib)[:, :, 0]
        ph = bank(X, yy, dom, len(subs), fit, te, te[calib[te]], cfgs, [seed], lib)[:, :, 0]
        flat = oof.reshape(-1, len(tr)).T.astype(np.float64)
        sc = np.stack([mean_r(ema_cols(flat, a, sess[tr]), y[tr], sub[tr], mask[tr]) for a in ALPHAS], -1)
        sc = sc.reshape(EPOCHS, len(cfgs), len(ALPHAS))
        res, info = np.zeros((len(MODELS), len(te))), {}
        for i, m in enumerate(MODELS):
            ci = [c for c, v in enumerate(cfgs) if v[0] == m]
            e, c, a = np.unravel_index(np.argmax(sc[:, ci]), sc[:, ci].shape)
            res[i] = causal_ema((ph[e, ci[c]] * (hi - lo) + lo).astype(np.float64), ALPHAS[a], sess[te])
            info[m] = dict(lr=cfgs[ci[c]][1], lam=cfgs[ci[c]][2], epochs=int(e) + 1, alpha=ALPHAS[a], inner_score=float(sc[e, ci[c], a]))
        info['at_limit'] = float(((ph[-1] < .01) | (ph[-1] > .99)).mean())
        np.savez(ck, out=res, te=te, info=json.dumps(info))
        print(f'[{name}] test {test_s} seed {k} {time.time() - t0:.0f}s ' + ' '.join(
            f'{m} {mean_r(res[i][:, None], y[te], sub[te], mask[te])[0]:.3f}' for i, m in enumerate(MODELS)), flush=True)


def ridge_by(name, crit):
    """the ridge on the same input, but with lambda and the smoothing chosen by the RMSE or the CCC instead of r: a reference
    that is not penalised for the shrinkage that tuning by r allows"""
    from vig.metrics import ALPHAS, causal_ema, select_score
    from vig.splits import inner_splits, outer_splits
    X, y, valid, meta, mask, _ = load(name)
    sub, sess, lams, out = meta['subject'], meta['session'], 10.0 ** np.arange(0, 8), np.zeros(len(y))
    X = X.astype(np.float64)

    def fit(tr, te):                                          # all lambdas at once
        mu, ym = X[tr].mean(0), y[tr].mean()
        w, V = np.linalg.eigh((X[tr] - mu).T @ (X[tr] - mu))
        b = V.T @ ((X[tr] - mu).T @ (y[tr] - ym))
        return ((X[te] - mu) @ V) @ (b[:, None] / (w[:, None] + lams)) + ym
    for _, tr, te in outer_splits(sub):
        oof = np.full((len(y), len(lams)), np.nan)
        for itr, iva in inner_splits(sub, tr):
            oof[iva] = fit(itr[valid[itr]], iva)
        sc = [[select_score(np.nan_to_num(causal_ema(oof[tr][:, i], a, sess[tr])), 'reg', None, np.nan_to_num(y[tr]), sub[tr], mask[tr], crit)
               for a in ALPHAS] for i in range(len(lams))]
        i, a = np.unravel_index(np.argmax(sc), (len(lams), len(ALPHAS)))
        out[te] = causal_ema(fit(tr[valid[tr]], te)[:, i], ALPHAS[a], sess[te])
    return out


def analyse():
    from scipy.stats import spearmanr
    from vig.metrics import bootstrap_ci, ccc, holm, paired_wilcoxon, pearson
    R = {}
    for name, ref in SETS.items():
        d = OUT / f'dg_{name}'
        _, y, valid, meta, mask, _ = load(name)
        sub = meta['subject']
        S = np.unique(sub)
        if len(list(d.glob('fold_*_*.npz'))) < len(S) * SEEDS:
            continue
        out = np.full((len(MODELS), SEEDS, len(y)), np.nan)
        info = {}
        for s in S:
            for k in range(SEEDS):
                z = np.load(d / f'fold_{s}_{k}.npz')
                out[:, k, z['te']] = z['out']
                info[int(s), k] = json.loads(str(z['info']))
        ridge = np.load(RUNS / ref / 'predictions.npz')['out'].astype(float)

        def score(o):
            r = []
            for s in S:
                i, j = mask & (sub == s), mask & (sub != s)
                z = y[j].mean() + y[j].std() / o[j].std() * (o[i] - o[j].mean())
                r.append((pearson(o[i], y[i]), ccc(o[i], y[i]), ccc(z, y[i]), np.sqrt(np.mean((o[i] - y[i]) ** 2))))
            return np.array(r)
        A = score(ridge)
        B = np.array([[score(out[i, s]) for s in range(SEEDS)] for i in range(len(MODELS))])     # model, seed, subject, metric
        KEYS = ('r', 'ccc', 'ccc_post', 'rmse')
        q = {'ridge': dict(zip(KEYS, A.mean(0)))}
        level = lambda o: float(spearmanr([o[mask & (sub == s)].mean() for s in S], [y[mask & (sub == s)].mean() for s in S])[0])
        for crit in ('r', 'rmse', 'ccc'):                    # post hoc: ridge tuned for the scale-dependent metrics
            o = ridge_by(name, crit)
            C = score(o)
            q[f'ridge_by_{crit}'] = dict(zip(KEYS, C.mean(0)), level_rho=level(o), versus={
                m: {k: dict(diff=float((B[i, :, :, c].mean(0) - C[:, c]).mean()), ci=bootstrap_ci(B[i, :, :, c].mean(0) - C[:, c], 10000),
                            p=paired_wilcoxon(B[i, :, :, c].mean(0), C[:, c])) for c, k in enumerate(KEYS)} for i, m in enumerate(MODELS)})
        sess = meta['session']                               # mean over sessions, the convention of the published results
        q['per_session'] = {m: {k: float(np.mean([[f(out[i, s][mask & (sess == u)], y[mask & (sess == u)]) for u in np.unique(sess)] for s in range(SEEDS)]))
                                for k, f in (('r', pearson), ('rmse', lambda a, b: np.sqrt(np.mean((a - b) ** 2))))} for i, m in enumerate(MODELS)}
        q['level_rho'] = {m: [level(out[i, s]) for s in range(SEEDS)] for i, m in enumerate(MODELS)}
        for k, met in enumerate(('r', 'ccc', 'ccc_post', 'rmse')):
            p = holm([paired_wilcoxon(B[i, :, :, k].mean(0), A[:, k]) for i in range(len(MODELS))])
            for i, m in enumerate(MODELS):
                D = B[i, :, :, k].mean(0) - A[:, k]
                lo, hi = bootstrap_ci(D, 10000)
                q.setdefault(m, {})[met] = dict(mean=float(B[i, :, :, k].mean()), seeds=B[i, :, :, k].mean(1).tolist(), minus_ridge=float(D.mean()),
                                                ci=[lo, hi], better=int((D > 0).sum()), p=paired_wilcoxon(B[i, :, :, k].mean(0), A[:, k]), p_holm=float(p[i]))
        for i, m in enumerate(MODELS[1:], 1):                # does the adversarial part help? (against the same network without it)
            D = B[i, :, :, 0].mean(0) - B[0, :, :, 0].mean(0)
            q[m]['r_minus_mlp'] = dict(mean=float(D.mean()), ci=bootstrap_ci(D, 10000), p=paired_wilcoxon(B[i, :, :, 0].mean(0), B[0, :, :, 0].mean(0)))
        q['choices'] = {m: {k: {str(v): sum(f[m][k] == v for f in info.values()) for v in sorted({f[m][k] for f in info.values()})}
                            for k in ('lr', 'lam', 'epochs', 'alpha')} for m in MODELS}
        R[name] = q
        print(name, {m: tuple(round(q[m][k]['mean'], 3) for k in ('r', 'ccc_post', 'rmse')) + (round(q[m]['r']['p_holm'], 3),) for m in MODELS},
              'ridge', {k: round(v, 3) for k, v in q['ridge'].items()})
    (OUT / 'domain_generalization.json').write_text(json.dumps(R, indent=1, default=float))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', choices=list(SETS))
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--diagnose', action='store_true')
    ap.add_argument('--within', action='store_true', help='within-session loss')
    ap.add_argument('--part', default='0/1', help='i/n: only every n-th fold and seed (to use several cores)')
    ap.add_argument('--limit', type=float, default=1e9, help='start nothing new after this many seconds')
    a = ap.parse_args()
    diagnose() if a.diagnose else analyse() if a.analyse else run(a.set, tuple(map(int, a.part.split('/'))), a.limit, a.within)
