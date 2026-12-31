"""
P6-2: the full protocol inside Cao et al. 2019 (26 people, 61 sessions, see DUPLICATE in vig/cao_data.py; caches from vig/cao_data.py).

  python run_all.py caobench --date 2026-11-23 [--only <substrings>] [--block linear|probe|leakage|deep]
      -> runs/<date>/cao/<run>/predictions.npz + exp.json, then the report (cao_report)

Protocol (same as SEED-VIG): leave-one-subject-out (26 folds; every session of the test person together), every choice
(lambda / C, epochs, EMA alpha, electrodes of cao8) by group 4-fold CV on the training people; offline (whole-session
z-score, smoothed DE) and real time (per-window DE, 5-min unlabelled calibration, causal EMA). Models are fitted on the
labelled windows only (regression: a completed trial within +-45 s; classes: label >= 0) but predict every window, so the
EMA runs over the full session. Scored: labelled windows after the calibration (window index >= 38).
Electrode sets: ours8 (TP8 PO4 T7 O2 POZ TP7 P2 OZ; POZ / PO4 / P2 from neighbours), cao8 (nested greedy, as
vig/channels.py: LR C 0.1, macro-F1, offline features, 30 electrodes), frontal (FP1 FP2 F7 F3 FZ F4 F8 FCZ),
frontal-noFp (without FP1 / FP2), unicorn-default (FZ C3 CZ C4 PZ PO7 OZ PO8; PO7 / PO8 from neighbours), all30.
"""
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .cao_data import ALL, CACHE, CALIB, CH30, RAW, load_meta
from .constants import GREEDY8, SEED
from .metrics import VM_POSTS, causal_ema, varmatch_params
from .splits import inner_splits, outer_splits, random_kfold, subsample_train

MONTAGES = {'ours8': list(GREEDY8), 'frontal': ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'FCZ'],
            'frontal-noFp': ['F7', 'F3', 'FZ', 'F4', 'F8', 'FCZ'],
            'unicorn-default': ['FZ', 'C3', 'CZ', 'C4', 'PZ', 'PO7', 'OZ', 'PO8'], 'all30': list(CH30), 'cao8': None}


@dataclass
class CaoExp:
    name: str
    model: str                     # linear | probe | eegnet | conformer | index (P9-F)
    task: str                      # reg | cls
    montage: str
    mode: str                      # offline | realtime
    block: str = 'linear'
    split: str = 'subject'
    post: str = None               # 'varmatch' (Ridge + VM)
    fixed_hp: dict = None
    fixed_alpha: float = None
    score_all: bool = False
    extra: dict = field(default_factory=dict)


def experiments():
    E = []
    for mode in ('realtime', 'offline'):
        for mt in ('ours8', 'cao8', 'frontal', 'frontal-noFp', 'unicorn-default', 'all30'):
            E.append(CaoExp(f'{mode}__Ridge-{mt}', 'linear', 'reg', mt, mode))
            E.append(CaoExp(f'{mode}__LR-{mt}', 'linear', 'cls', mt, mode))
        for mt in ('ours8', 'all30'):
            E.append(CaoExp(f'{mode}__Ridge-{mt}-VM', 'linear', 'reg', mt, mode, post='varmatch'))
            E.append(CaoExp(f'{mode}__Probe-{mt}-reg', 'probe', 'reg', mt, mode, block='probe'))
            if mt == 'ours8':
                E.append(CaoExp(f'{mode}__Probe-{mt}-cls', 'probe', 'cls', mt, mode, block='probe'))
    for sp in ('random10fold', 'LOSubO'):
        s = 'random' if sp == 'random10fold' else 'subject'
        E.append(CaoExp(f'offline__LR-ours8-{sp}', 'linear', 'cls', 'ours8', 'offline', 'leakage', s,
                        fixed_hp={'C': 0.1}, fixed_alpha=0.0, score_all=True))
        E.append(CaoExp(f'offline__EEGNet-ours8-{sp}', 'eegnet', 'cls', 'ours8', 'offline', 'leakage', s,
                        fixed_hp={'epochs': 15}, fixed_alpha=0.0, score_all=True))
    for mt in ('ours8', 'all30'):                 # priority: ours8 real time first (the deployable setting)
        for mode in ('realtime', 'offline'):
            for arch, lab in (('eegnet', 'EEGNet'), ('conformer', 'Conformer')):
                for task in ('reg', 'cls'):
                    E.append(CaoExp(f'{mode}__{lab}-{mt}-{task}', arch, task, mt, mode, 'deep'))
    for arch, lab in (('vignet', 'VIGNet'), ('icnn', 'ICNN'), ('deformer', 'Deformer')):   # P9-M fatigue networks
        # P9-N: EEG-Deformer stopped (own block, not in the paper)
        E.append(CaoExp(f'realtime__{lab}-ours8-reg', arch, 'reg', 'ours8', 'realtime',
                        'p9_deformer' if arch == 'deformer' else 'p9_fatigue'))
    for norm, lab in (('zscore', 'noEA'), ('ea_inc', 'incEA')):     # P7-1: EA ablation, Cao ours8, real time
        for task in ('reg', 'cls'):
            E.append(CaoExp(f'realtime__EEGNet-ours8-{task}-{lab}', 'eegnet', task, 'ours8', 'realtime', 'p7_ea',
                            extra={'raw_norm': norm}))
    for mt in ('ours8', 'all30'):             # P8: variance-matching fixes (lambda rescaled / within-subject SDs)
        for post, lab in (('vm_n', 'VMn'), ('vm_w', 'VMw'), ('vm_nw', 'VMnw')):
            E.append(CaoExp(f'realtime__Ridge-{mt}-{lab}', 'linear', 'reg', mt, 'realtime', 'p8_vm', post=post))
    for mode in ('realtime', 'offline'):      # slowest linear runs last (6000 features, logistic regression)
        E.append(CaoExp(f'{mode}__Probe-all30-cls', 'probe', 'cls', 'all30', mode, block='probe_slow'))
    return E


# ----------------------------------------------------------------------------- data
def zscore(E, sess, norm):
    E = E.astype(np.float32).copy()
    for s in np.unique(sess):
        m = np.where(sess == s)[0]
        ref = E[m] if norm == 'full' else E[m[:CALIB]]
        E[m] = (E[m] - ref.mean(0)) / (ref.std(0) + 1e-6)
    return E


_CACHE = {}


def de_features(mode, meta):
    k = ('de', mode)
    if k not in _CACHE:
        _CACHE.clear()
        E = np.load(CACHE / f'de_{"offline" if mode == "offline" else "causal"}.npy')
        _CACHE[k] = zscore(E, meta['session'], 'full' if mode == 'offline' else 'calib')
    return _CACHE[k]


def emb_features(mode, meta, chans):
    E = np.load(CACHE / f'emb_{"offline" if mode == "offline" else "causal"}.npy', mmap_mode='r')
    E = np.asarray(E[:, [RAW.index(c) for c in chans]], dtype=np.float32)
    return zscore(E, meta['session'], 'full' if mode == 'offline' else 'calib')


def raw_features(mode, meta, chans):
    from .data import normalize_raw_session
    X = np.load(CACHE / f'raw128_{"offline" if mode == "offline" else "causal"}.npy', mmap_mode='r')
    ci = [RAW.index(c) for c in chans]
    out = np.empty((X.shape[0], len(ci), X.shape[2]), np.float32)
    for s in np.unique(meta['session']):
        m = np.where(meta['session'] == s)[0]
        out[m] = normalize_raw_session(np.asarray(X[m[0]:m[-1] + 1][:, ci], dtype=np.float32), 'ea',
                                       None if mode == 'offline' else CALIB)
    return out


def raw_to_gpu(mode, meta, chans, dev, norm='ea'):
    """Same as raw_features, but filled into a GPU tensor one session at a time, so the host never holds the whole
    float32 array (all30: 4.5 GB) while two workers run."""
    import gc
    import torch
    from .data import normalize_raw_session
    X = np.load(CACHE / f'raw128_{"offline" if mode == "offline" else "causal"}.npy', mmap_mode='r')
    ci = [RAW.index(c) for c in chans]
    out = torch.empty((X.shape[0], len(ci), X.shape[2]), dtype=torch.float32, device=dev)
    for s in np.unique(meta['session']):
        m = np.where(meta['session'] == s)[0]
        x = normalize_raw_session(np.asarray(X[m[0]:m[-1] + 1][:, ci], dtype=np.float32), norm,
                                  None if mode == 'offline' else CALIB)
        out[m[0]:m[-1] + 1] = torch.from_numpy(x).to(dev)
        del x
    del X
    gc.collect()
    return out


# ----------------------------------------------------------------------------- cao8 (nested greedy)
def _greedy(E, label, subject, tr, k=8):
    from .channels import _inner_f1
    folds = inner_splits(subject, tr)
    folds = [(a[label[a] >= 0], b[label[b] >= 0]) for a, b in folds]
    cand = [ALL.index(c) for c in CH30]
    chosen, trace = [], []
    for _ in range(k):
        sc = {i: _inner_f1(E, label, subject, folds, chosen + [i]) for i in cand if i not in chosen}
        b = max(sc, key=sc.get)
        chosen.append(b); trace.append(sc[b])
    return [ALL[i] for i in chosen], trace


def nested_cao8(meta, path, n_jobs=8):
    if path.exists():
        return {int(k): v['channels'] for k, v in json.loads(path.read_text()).items()}
    from joblib import Parallel, delayed
    E = de_features('offline', meta)
    jobs = [(s, tr) for s, tr, _ in outer_splits(meta['subject'])]
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_greedy)(E, meta['label'], meta['subject'], tr) for s, tr in jobs)
    out = {int(s): dict(channels=c, inner_f1_trace=t) for (s, _), (c, t) in zip(jobs, res)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return {s: v['channels'] for s, v in out.items()}


# ----------------------------------------------------------------------------- one experiment
def run(e, out_dir, nested=None, log=print):
    from .experiment import _choose_alpha
    from .models import LINEAR_GRID, linear_fit_predict
    meta = load_meta()
    out_dir = Path(out_dir) / e.name
    out_dir.mkdir(parents=True, exist_ok=True)
    target = meta['label'] if e.task == 'cls' else meta['perclos']
    valid = (target >= 0) if e.task == 'cls' else np.isfinite(target)
    mask = valid if e.score_all else valid & (meta['t'] >= CALIB)
    N = len(target)
    out = np.full((N, 3) if e.task == 'cls' else N, np.nan)
    raw = np.full_like(out, np.nan)
    splits = outer_splits(meta['subject']) if e.split == 'subject' else random_kfold(meta['label'])
    folds_info = {}
    ck = out_dir / 'partial.npz'                       # per-fold checkpoint: an interrupted run resumes at its next fold
    if ck.exists():
        with np.load(ck, allow_pickle=True) as z:           # close the file: Windows cannot overwrite an open file
            out, raw = z['out'].copy(), z['raw'].copy()
            folds_info = json.loads(str(z['info']))
        log(f'[cao {e.name}] resuming after {len(folds_info)} folds')
    X = gpu = None
    if e.model == 'linear' and e.montage != 'cao8':
        X = de_features(e.mode, meta)[:, [ALL.index(c) for c in MONTAGES[e.montage]]]
    if e.model == 'probe':
        X = emb_features(e.mode, meta, MONTAGES[e.montage])
    if e.model in ('eegnet', 'conformer', 'vignet', 'icnn', 'deformer', 'gru'):
        import torch
        from .models import device
        dev = device()
        ctx = None
        c = int(e.extra.get('context', 1))
        if c > 1:                                # the c most recent windows of the same session, oldest first
            i0 = np.array([np.flatnonzero(meta['session'] == s)[0] for s in np.unique(meta['session'])])
            first = i0[np.searchsorted(np.unique(meta['session']), meta['session'])]
            now = np.arange(N)
            ctx = torch.from_numpy(np.stack([np.maximum(now - k, first) for k in range(c - 1, -1, -1)], 1)).to(dev)
        if e.model in ('vignet', 'gru'):                  # P9-M: VIGNet takes the DE features (as Ridge)
            gpu = torch.from_numpy(np.ascontiguousarray(
                de_features(e.mode, meta)[:, [ALL.index(c) for c in MONTAGES[e.montage]]], dtype=np.float32)).to(dev)
        else:
            gpu = raw_to_gpu(e.mode, meta, MONTAGES[e.montage], dev, e.extra.get('raw_norm', 'ea'))
        if e.task == 'cls':
            tgt = torch.from_numpy(np.where(valid, target, 0).astype(np.int64)).to(dev)
    for kf, (test_s, tr, te) in enumerate(splits):
        if str(test_s) in folds_info:
            continue
        t0 = time.time()
        seed = SEED + 100 * int(test_s) + 1000 * int(e.extra.get('seed_offset', 0))
        info = {}
        k_in = 4
        if e.extra.get('n_train'):               # P9-F: learning curve, n random training people (inner k = min(4, n))
            tr, kept = subsample_train(meta['subject'], tr, test_s, int(e.extra['n_train']), int(e.extra.get('draw', 0)))
            info['train_subjects'] = kept
            k_in = min(4, len(kept))
        fit = tr[valid[tr]]
        inner = None if (e.fixed_hp is not None and e.fixed_alpha is not None) else inner_splits(meta['subject'], tr, k=k_in)
        if e.model == 'index':                   # P9-F: fixed spectral index (as SEED-VIG Index-8), EMA + affine map only
            from .experiment import _choose_alpha as _ca
            Z = de_features(e.mode, meta)[:, [ALL.index(c) for c in MONTAGES[e.montage]]]
            w = np.asarray(e.extra.get('weights', [1.0, 1.0, 0.0, -1.0]), float)
            idx = (Z * w[None, None, :]).sum(-1).mean(1).astype(np.float64)
            alpha, sc = _ca(idx[tr], tr, 'reg', meta, mask, e.fixed_alpha)
            sm = causal_ema(idx[tr], alpha, meta['session'][tr])
            mt = mask[tr]
            slope, icpt = np.polyfit(sm[mt], target[tr][mt], 1)
            o = icpt + slope * idx[te]
            info.update(alpha=alpha, inner_score=sc, hp={'intercept': float(icpt), 'slope': float(slope)})
        elif e.model in ('linear', 'probe'):
            Xc = X
            if e.montage == 'cao8':
                ch = nested[int(test_s)]
                Xc = de_features(e.mode, meta)[:, [ALL.index(c) for c in ch]]
                info['channels'] = ch
            grid = [e.fixed_hp] if e.fixed_hp is not None else LINEAR_GRID[e.task]
            best, best_oof = (None, None, -np.inf), None
            if inner is not None:
                pos = {v: i for i, v in enumerate(tr)}
                for hp in grid:
                    oof = np.full((len(tr), 3) if e.task == 'cls' else len(tr), np.nan)
                    for itr, iva in inner:
                        f_ = itr[valid[itr]]
                        oof[[pos[v] for v in iva]] = linear_fit_predict(Xc[f_], target[f_], [Xc[iva]], e.task, hp)[0]
                    a, sc = _choose_alpha(oof, tr, e.task, meta, mask, e.fixed_alpha)
                    if sc > best[2] or best[0] is None:
                        best, best_oof = (hp, a, sc), oof
            else:
                best = (e.fixed_hp, e.fixed_alpha, np.nan)
            hp, alpha, sc = best
            hp_fit = hp
            if e.post in ('vm_n', 'vm_nw') and e.task == 'reg' and inner is not None:   # P8: see vig/experiment.py
                n_in = float(np.mean([valid[itr].sum() for itr, _ in inner]))
                hp_fit = {'alpha': hp['alpha'] * len(fit) / n_in}
                info['hp_fit'] = hp_fit
            o = linear_fit_predict(Xc[fit], target[fit], [Xc[te]], e.task, hp_fit)[0]
            info.update(hp=hp, alpha=alpha, inner_score=sc)
            if e.post in VM_POSTS:
                info['varmatch'] = varmatch_params(best_oof, alpha, meta['session'][tr], target[tr], mask[tr],
                                                   meta['subject'][tr], within=e.post in ('vm_w', 'vm_nw'))
        else:
            import torch
            from .models import EEGNET_HP, eegnet_train
            Emax = EEGNET_HP['max_epochs']
            t_ = lambda ix: torch.from_numpy(np.asarray(ix)).to(gpu.device)
            if e.task == 'reg':
                # the networks end in a sigmoid (PERCLOS in [0, 1]); log RT is mapped to [0, 1] with the 1st / 99th
                # percentile of the training people's targets and mapped back afterwards (selection uses r: scale-free)
                lo, hi = np.percentile(target[fit], [1, 99])
                y01 = np.clip((np.where(valid, target, lo) - lo) / (hi - lo), 0, 1).astype(np.float32)
                tgt = torch.from_numpy(y01).to(gpu.device)
                info['target_map'] = dict(lo=float(lo), hi=float(hi))
            if e.fixed_hp is None:
                pos = {v: i for i, v in enumerate(tr)}
                curves = np.full((Emax,) + ((len(tr), 3) if e.task == 'cls' else (len(tr),)), np.nan)
                for j, (itr, iva) in enumerate(inner):
                    _, c = eegnet_train(gpu, tgt, t_(itr[valid[itr]]), e.task, Emax, seed + j + 1,
                                        eval_idx=[t_(iva)], arch=e.model, ctx=ctx)
                    rows = [pos[v] for v in iva]
                    for ep in range(Emax):
                        curves[ep][rows] = c[ep][0]
                best = (None, None, -np.inf)
                for ep in range(Emax):
                    a, sc = _choose_alpha(curves[ep], tr, e.task, meta, mask, e.fixed_alpha)
                    if sc > best[2]:
                        best = (ep + 1, a, sc)
                epochs, alpha, sc = best
            else:
                epochs, alpha, sc = e.fixed_hp['epochs'], e.fixed_alpha or 0.0, np.nan
            _, c = eegnet_train(gpu, tgt, t_(fit), e.task, epochs, seed, eval_idx=[t_(te)], arch=e.model, ctx=ctx)
            o = c[-1][0]
            if e.task == 'reg':
                o = lo + o * (hi - lo)
            info.update(epochs=epochs, alpha=alpha, inner_score=sc)
            torch.cuda.empty_cache()
        raw[te] = o
        out[te] = causal_ema(o, info['alpha'], meta['session'][te]) if e.split == 'subject' else o
        if 'varmatch' in info:
            v = info['varmatch']
            out[te] = v['true_mean'] + v['scale'] * (out[te] - v['pred_mean'])
        folds_info[str(test_s)] = info
        tmp = out_dir / 'partial.tmp.npz'
        np.savez(tmp, out=out, raw=raw, info=json.dumps(folds_info, default=float))
        tmp.replace(ck)
        log(f'[cao {e.name}] fold {kf + 1}/{len(splits)} test={test_s} '
            f'{json.dumps({k: v for k, v in info.items() if k not in ("channels", "varmatch", "target_map")}, default=float)} '
            f'({time.time() - t0:.0f}s)')
    if e.split == 'subject':
        from .data import check_output
        check_output(raw, meta['session'], e.name)
    np.savez(out_dir / 'predictions.npz', out=out, raw=raw, mask=mask)
    if ck.exists():
        ck.unlink()
    (out_dir / 'exp.json').write_text(json.dumps({'exp': asdict(e), 'folds': folds_info}, indent=1, default=float))
    return out


def run_all_exps(out_dir, only=None, block=None, log=print):
    import os
    out_dir = Path(out_dir) / os.environ.get('VIG_CAO_SUB', 'cao')     # P7-5: 'cao_raw'
    meta = load_meta()
    nested = None
    for e in experiments():
        if block and e.block != block:
            continue
        if not block and e.block == 'p9_deformer':   # P9-N: opt-in only (EEG-Deformer stopped, not in the paper)
            continue
        if only and not any(s in e.name for s in only):
            continue
        if (out_dir / e.name / 'predictions.npz').exists():
            log(f'skip {e.name} (exists)')
            continue
        if not _lock(out_dir / e.name):              # another worker is running it (several workers may share a block)
            log(f'skip {e.name} (running in another worker)')
            continue
        try:
            if e.montage == 'cao8' and nested is None:
                nested = nested_cao8(meta, out_dir / 'cao8_nested_channels.json')
            log(f'=== cao: {e.name}')
            run(e, out_dir, nested, log)
        finally:
            (out_dir / e.name / 'lock').unlink(missing_ok=True)


def _lock(d):
    """Claim a run directory for this process; a lock whose process no longer exists is taken over."""
    import os
    import psutil
    d.mkdir(parents=True, exist_ok=True)
    f = d / 'lock'
    if f.exists():
        try:
            pid = int(f.read_text().strip())
        except ValueError:
            pid = -1
        if pid != os.getpid() and psutil.pid_exists(pid):
            return False
    f.write_text(str(os.getpid()))
    return True
