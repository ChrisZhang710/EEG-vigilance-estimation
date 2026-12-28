"""
Run one experiment = (model, task, channels, mode) under the shared protocol.

Protocol (identical for every model)
  * outer: leave-one-subject-out, 21 folds (vig.splits.outer_splits)
  * every model is trained on all 20 training subjects
  * every choice -- LR C / Ridge alpha, EEGNet #epochs, causal-EMA alpha, nested
    channels -- is made by group 4-fold CV over the 20 training subjects only
  * mode=offline : de_LDS (DE models) / zero-phase filtered raw EEG (EEGNet),
                   whole-session normalisation
  * mode=realtime: per-window DE / causally filtered raw EEG, normalisation from
                   the first 38 windows (~5 min, no labels), causal EMA on outputs
  * scoring excludes the first 38 windows of every session (the calibration
    period) for BOTH modes, so offline and real-time are scored on the same windows
"""
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .constants import CALIB_WINDOWS, GREEDY8, SEED
from .data import channel_idx, load_de, load_meta, load_raw
from .metrics import ALPHAS, VM_POSTS, causal_ema, select_score, varmatch_params
from .splits import inner_splits, outer_splits, random_kfold, subsample_train


@dataclass
class Exp:
    name: str
    model: str                      # linear | emocaps | eegnet | shallow | conformer (P4-1)
    task: str                       # cls | reg
    channels: object = 'greedy8'    # greedy8 | all17 | nested8 | [names]
    mode: str = 'realtime'          # offline | realtime
    split: str = 'subject'          # subject | random (leakage demo only)
    fixed_hp: dict = None           # skip inner search (legacy reproduction / leakage demo)
    fixed_alpha: float = None
    score_all: bool = False         # legacy: also score the calibration windows
    raw_norm: str = 'ea'            # EEGNet input normalisation
    select: str = 'r'               # reg: inner-CV criterion for lambda / EMA alpha (r | rmse | ccc)
    post: str = None                # reg, linear only: 'varmatch' = label-free scale correction
    norm: str = None                # real-time DE normalisation override (P1-5b: run:<tau>, runsd:<tau>, block:<n>)
    note: str = ''
    extra: dict = field(default_factory=dict)


FM_SD = 0.11                        # typical SD of the calibration signal in units of 100 uV (median over sessions, electrodes)
_TEST_NORM = {}                     # P7-1: test-side normalisation, computed once per channel set


def raw_features(exp, channels):
    kind = 'offline' if exp.mode == 'offline' else 'causal'
    if exp.model in ('vignet', 'gru'):          # P9-M: VIGNet (and the GRU) takes the DE of Ridge (offline smoothed / real-time causal)
        E = load_de('lds' if exp.mode == 'offline' else 'causal', exp.norm or ('full' if exp.mode == 'offline' else 'calib'))
        return np.ascontiguousarray(E[:, channel_idx(channels)], dtype=np.float32)
    if exp.model in ('cbramod', 'labram'):      # 200 Hz, 0.3-75 Hz + 50 Hz notch, units of 100 uV (the checkpoint's input)
        if exp.extra.get('fm_calib'):            # 2026-12-28: per-user calibration as for the other models (causal z-score per
            # electrode with the first 5 min), rescaled by one constant to the amplitude the checkpoints were trained on
            return load_raw(kind, 'full' if exp.mode == 'offline' else 'calib', channels, mode='zscore', fs=200) * np.float32(FM_SD)
        return load_raw(kind, None, channels, mode='none', fs=200)
    variant = 'bw50' if exp.extra.get('raw_band') == 50 else ''     # P9-H: 1-50 Hz band-pass (real time only)
    return load_raw(kind, 'full' if exp.mode == 'offline' else 'calib', channels, mode=exp.raw_norm, variant=variant)


def features(exp):
    if exp.model in ('eegnet', 'shallow', 'conformer', 'cbramod', 'labram', 'vignet', 'icnn', 'deformer', 'gru', 'time'):
        return None                     # loaded per channel set (see raw_features); 'time' uses no signal
    feat = exp.extra.get('feat')
    if feat:                            # P8: precomputed per-window features data/<feat>.npy, [N, F] or [N, C, B]
        from .constants import DATA
        from .data import zscore_sessions
        F = np.load(DATA / f'{feat}.npy').astype(np.float64)
        F = F.reshape(len(F), -1, 1) if F.ndim <= 2 else F
        F = zscore_sessions(F, load_meta()['session'], exp.norm or ('full' if exp.mode == 'offline' else 'calib'))
        c = exp.extra.get('clip')       # P8 EOG: blink features can have (near-)zero calibration spread -> clip the z-score
        return np.clip(F, -c, c) if c else F
    if exp.extra.get('emb') == 'cbramod':   # P4-2 linear probe: frozen CBraMod embeddings [N, C, 200]
        from .cbramod import embed
        from .constants import ALL_CHANNELS, GREEDY8
        from .data import zscore_sessions
        chans = GREEDY8 if exp.channels == 'greedy8' else ALL_CHANNELS
        E = embed('offline' if exp.mode == 'offline' else 'causal', list(chans)).astype(np.float64)
        return zscore_sessions(E, load_meta()['session'], exp.norm or ('full' if exp.mode == 'offline' else 'calib'))
    return load_de('lds' if exp.mode == 'offline' else 'causal',
                   exp.norm or ('full' if exp.mode == 'offline' else 'calib'))


def resolve_channels(exp, test_s, nested):
    if exp.channels == 'greedy8':
        return GREEDY8
    if exp.channels == 'all17':
        from .constants import ALL_CHANNELS
        return ALL_CHANNELS
    if exp.channels == 'nested8':
        return nested[test_s]
    return list(exp.channels)


def _choose_alpha(outs, idx, task, meta, mask, fixed, crit='r'):
    """outs: output aligned with idx. Returns (alpha, score)."""
    if fixed is not None:
        return fixed, np.nan
    best = (None, -np.inf)
    for a in ALPHAS:
        sm = causal_ema(outs, a, meta['session'][idx])
        sc = select_score(sm, task, meta['label'][idx], meta['perclos'][idx],
                          meta['subject'][idx], mask[idx], crit)
        if sc > best[1]:
            best = (a, sc)
    return best


def run(exp, out_dir, nested=None, log=print):
    from .models import LINEAR_GRID, emocaps_fit_predict, linear_fit_predict
    meta = load_meta()
    out_dir = Path(out_dir) / exp.name
    out_dir.mkdir(parents=True, exist_ok=True)
    X = features(exp)
    target = meta['label'] if exp.task == 'cls' else meta['perclos'].astype(np.float32)
    mask = np.ones(len(target), bool) if exp.score_all else meta['t'] >= CALIB_WINDOWS
    N = len(target)
    out = np.full((N, 3) if exp.task == 'cls' else N, np.nan)
    folds_info = {}

    if exp.split == 'subject':
        splits = outer_splits(meta['subject'])
    else:
        splits = random_kfold(meta['label'])
    gpu, gpu_ch = None, None
    if exp.model in ('eegnet', 'shallow', 'conformer', 'cbramod', 'labram', 'vignet', 'icnn', 'deformer', 'gru'):
        import torch
        from .models import device
        tgt_gpu = torch.from_numpy(target).to(device())
        ctx = None
        c = int(exp.extra.get('context', 1))
        if c > 1:                                # P2: the c most recent windows of the same session
            order = {(s_, t_): i for i, (s_, t_) in enumerate(zip(meta['session'], meta['t']))}
            ctx = np.array([[order[(s_, max(t_ - k, 0))] for k in range(c - 1, -1, -1)]
                            for s_, t_ in zip(meta['session'], meta['t'])])
            ctx = torch.from_numpy(ctx).to(device())

    ck = out_dir / 'partial.npz'                       # per-fold checkpoint (2026-11-27): an interrupted run resumes
    if ck.exists():
        with np.load(ck, allow_pickle=True) as z:
            out = z['out'].copy()
            folds_info = json.loads(str(z['info']))
        log(f'[{exp.name}] resuming after {len(folds_info)} folds')
    for k, (test_s, tr, te) in enumerate(splits):
        if str(test_s) in folds_info:
            continue
        t0 = time.time()
        ch = channel_idx(resolve_channels(exp, test_s, nested))
        seed = SEED + 100 * int(test_s) + 1000 * int(exp.extra.get('seed_offset', 0))   # P8: extra seeds
        info = {'channels': [c for c in resolve_channels(exp, test_s, nested)]}
        k_in = 4
        if exp.extra.get('n_train'):             # P9-F: learning curve, n random training subjects (inner k = min(4, n))
            tr, kept = subsample_train(meta['subject'], tr, test_s, int(exp.extra['n_train']), int(exp.extra.get('draw', 0)))
            info['train_subjects'] = kept
            k_in = min(4, len(kept))
        inner = None if (exp.fixed_hp is not None and exp.fixed_alpha is not None) \
            else inner_splits(meta['subject'], tr, k=k_in)

        if exp.model == 'linear':
            Xc = X if (exp.extra.get('emb') or exp.extra.get('feat')) else X[:, ch, :]
            if exp.norm == 'pop':                  # P8: population normalisation, training subjects' statistics only
                mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
                Xc = (Xc - mu) / sd
            grid = [exp.fixed_hp] if exp.fixed_hp is not None else LINEAR_GRID[exp.task]
            best = (None, None, -np.inf)
            best_oof = None
            if inner is not None:
                for hp in grid:
                    oof = np.full((len(tr), 3) if exp.task == 'cls' else len(tr), np.nan)
                    pos = {v: i for i, v in enumerate(tr)}
                    for itr, iva in inner:
                        o = linear_fit_predict(Xc[itr], target[itr], [Xc[iva]], exp.task, hp)[0]
                        oof[[pos[v] for v in iva]] = o
                    a, sc = _choose_alpha(oof, tr, exp.task, meta, mask, exp.fixed_alpha, exp.select)
                    if sc > best[2] or best[0] is None:
                        best = (hp, a, sc)
                        best_oof = oof
            else:
                best = (exp.fixed_hp, exp.fixed_alpha, np.nan)
            hp, alpha, sc = best
            hp_fit = hp
            if exp.post in ('vm_n', 'vm_nw') and exp.task == 'reg' and inner is not None:
                # P8: the inner models saw ~15 of the 20 subjects; with the same lambda the final model shrinks less,
                # so its output is wider than the out-of-fold output the VM scale was learnt on. Rescale lambda.
                n_in = float(np.mean([len(itr) for itr, _ in inner]))
                hp_fit = {'alpha': hp['alpha'] * len(tr) / n_in}
                info['hp_fit'] = hp_fit
            o = linear_fit_predict(Xc[tr], target[tr], [Xc[te]], exp.task, hp_fit)[0]
            info.update(hp=hp, alpha=alpha, inner_score=sc)
            if exp.post in VM_POSTS:
                # Label-free scale correction, learnt on the training subjects only: map the
                # smoothed out-of-fold predictions so that their mean / SD equal those of the
                # training PERCLOS. Applied to the test subject without any of its labels.
                info['varmatch'] = varmatch_params(best_oof, alpha, meta['session'][tr], target[tr], mask[tr],
                                                   meta['subject'][tr], within=exp.post in ('vm_w', 'vm_nw'))

        elif exp.model in ('index', 'time'):
            # P8 no-learning baselines: a fixed spectral index (weights over the bands, averaged over the electrodes)
            # or the time on task. Only the EMA (index) and an affine map to PERCLOS units are fitted on the training
            # subjects; r does not depend on the map.
            if exp.model == 'time':
                idx = meta['t'].astype(np.float64)
                alpha, sc = 0.0, np.nan
            else:
                Z = X if exp.extra.get('feat') else X[:, ch, :]
                w = np.asarray(exp.extra.get('weights', [1.0]), float)
                idx = (Z * w[None, None, :]).sum(-1).mean(1)
                alpha, sc = _choose_alpha(idx[tr], tr, 'reg', meta, mask, exp.fixed_alpha, 'r')
            sm = causal_ema(idx[tr], alpha, meta['session'][tr])
            mt = mask[tr]
            slope, icpt = np.polyfit(sm[mt], target[tr][mt], 1)
            o = icpt + slope * idx[te]
            info.update(alpha=alpha, inner_score=sc, hp={'intercept': float(icpt), 'slope': float(slope)})

        elif exp.model == 'emocaps':
            Xc = X if exp.extra.get('emb') else X[:, ch, :]
            if inner is not None and exp.fixed_alpha is None:
                oof = np.full((len(tr), 3) if exp.task == 'cls' else len(tr), np.nan)
                pos = {v: i for i, v in enumerate(tr)}
                for j, (itr, iva) in enumerate(inner):
                    oof[[pos[v] for v in iva]] = emocaps_fit_predict(
                        Xc[itr], target[itr], [Xc[iva]], exp.task, seed + j + 1)[0]
                alpha, sc = _choose_alpha(oof, tr, exp.task, meta, mask, None)
            else:
                alpha, sc = exp.fixed_alpha or 0.0, np.nan
            o = emocaps_fit_predict(Xc[tr], target[tr], [Xc[te]], exp.task, seed)[0]
            info.update(alpha=alpha, inner_score=sc)

        elif exp.model in ('eegnet', 'shallow', 'conformer', 'cbramod', 'labram', 'vignet', 'icnn', 'deformer', 'gru'):
            import torch
            from .models import DEEP_EPOCHS, EEGNET_HP, eegnet_train
            names = tuple(info['channels'])
            if gpu_ch != names:                      # (re)load only when the channel set changes
                gpu = None
                torch.cuda.empty_cache()
                gpu = torch.from_numpy(raw_features(exp, list(names))).to(device())
                gpu_ch = names
            Xg = gpu
            dev = gpu.device
            E = int(exp.extra.get('max_epochs', DEEP_EPOCHS.get(exp.model, EEGNET_HP['max_epochs'])))
            hp_from = exp.extra.get('hp_from')         # P7-1: training identical to that run -> reuse its per-fold choice
            if hp_from:
                f0 = json.loads((out_dir.parent / f'{exp.mode}__{hp_from}' / 'exp.json').read_text())['folds'][str(test_s)]
                epochs, alpha, sc = int(f0['epochs']), f0['alpha'], f0['inner_score']
                info['hp_from'] = hp_from
            elif exp.fixed_hp is None:
                pos = {v: i for i, v in enumerate(tr)}
                curves = np.full((E,) + ((len(tr), 3) if exp.task == 'cls' else (len(tr),)), np.nan)
                for j, (itr, iva) in enumerate(inner):
                    _, c = eegnet_train(Xg, tgt_gpu, torch.from_numpy(itr).to(dev), exp.task, E,
                                        seed + j + 1, eval_idx=[torch.from_numpy(iva).to(dev)], ctx=ctx,
                                        arch=exp.model, ch_names=list(names), stride=exp.extra.get('stride'),
                                        partial=exp.extra.get('partial'), recipe=exp.extra.get('recipe'),
                                        bb_lr=exp.extra.get('bb_lr'), sched_epochs=E)
                    rows = [pos[v] for v in iva]
                    for e in range(E):
                        curves[e][rows] = c[e][0]
                best = (None, None, -np.inf)
                for e in range(E):
                    a, sc = _choose_alpha(curves[e], tr, exp.task, meta, mask, exp.fixed_alpha)
                    if sc > best[2]:
                        best = (e + 1, a, sc)
                epochs, alpha, sc = best
            else:
                epochs, alpha, sc = exp.fixed_hp['epochs'], exp.fixed_alpha or 0.0, np.nan
            test_norm = exp.extra.get('test_raw_norm')   # P7-1: test person normalised differently from training
            if test_norm:
                saved = Xg[te].clone()
                key = (names, test_norm)
                if key not in _TEST_NORM:
                    _TEST_NORM.clear()
                    _TEST_NORM[key] = load_raw('offline' if exp.mode == 'offline' else 'causal',
                                               'full' if exp.mode == 'offline' else 'calib', list(names), mode=test_norm)
                xt = _TEST_NORM[key][te]
                Xg[te] = torch.from_numpy(xt).to(dev)
                info['test_raw_norm'] = test_norm
            _, c = eegnet_train(Xg, tgt_gpu, torch.from_numpy(tr).to(dev), exp.task, epochs, seed,
                                eval_idx=[torch.from_numpy(te).to(dev)], ctx=ctx, arch=exp.model,
                                ch_names=list(names), stride=exp.extra.get('stride'), partial=exp.extra.get('partial'),
                                recipe=exp.extra.get('recipe'), bb_lr=exp.extra.get('bb_lr'), sched_epochs=E)
            if test_norm:
                Xg[te] = saved
                del saved
            o = c[-1][0]
            info.update(epochs=epochs, alpha=alpha, inner_score=sc)
            torch.cuda.empty_cache()
        else:
            raise ValueError(exp.model)

        out[te] = causal_ema(o, info['alpha'], meta['session'][te]) if exp.split == 'subject' else o
        if 'varmatch' in info:
            v = info['varmatch']
            out[te] = v['true_mean'] + v['scale'] * (out[te] - v['pred_mean'])
        folds_info[str(test_s)] = info
        np.savez(out_dir / 'partial.tmp.npz', out=out, info=json.dumps(folds_info, default=float))
        (out_dir / 'partial.tmp.npz').replace(ck)
        log(f'[{exp.name}] fold {k + 1}/{len(splits)} test={test_s} '
            f'{json.dumps({kk: v for kk, v in info.items() if kk != "channels"}, default=float)} '
            f'({time.time() - t0:.0f}s)')

    if exp.split == 'subject' and exp.model != 'time':
        from .data import check_output
        check_output(out, meta['session'], exp.name, CALIB_WINDOWS)
    np.savez(out_dir / 'predictions.npz', out=out, mask=mask)
    ck.unlink(missing_ok=True)
    (out_dir / 'exp.json').write_text(json.dumps(
        {'exp': asdict(exp), 'folds': folds_info}, indent=1, default=float))
    return out
