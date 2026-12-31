"""Driving dataset: does the lead of the networks depend on the conditions?  Recordings (cleaned offline as released | raw) x electrodes (ours | factory positions
of the headset) x loss (squared error | within-session) x inner scores (windows of a subject pooled | within sessions).  Every network against the ridge of the same condition.

  python scripts/driving_conditions.py windows      # raw release -> 8-s windows at 200 Hz for the encoders (CPU, 10 min)
  python scripts/driving_conditions.py embed        # frozen CBraMod and LaBraM (needs torch; 40 min on two CPU cores)
  python scripts/driving_conditions.py fit mlp      # ridge read-outs; MLP (needs a C compiler; both resume)
  python scripts/driving_conditions.py nets         # VIGNet and GRU on band power (needs torch)
  python scripts/driving_conditions.py summary      # -> runs/2026-12-28/jne/check_conditions.json

Raw recordings: mastoid reference, causal filters only.  Band power 1-50 Hz (vig/cao_raw.py); encoders 0.3-75 Hz with notches at 50 Hz (as for the cleaned recordings)
and 60 Hz (mains in Taiwan), started at the first sample.  EEGNet, InterpretableCNN and EEG-Conformer were trained on the cleaned recordings only (GPU)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from vig.constants import GREEDY8, UNICORN_DEFAULT                                                            # noqa: E402

OUT = ROOT / 'runs' / '2026-12-28' / 'jne' / 'conditions'
WINDOWS = ROOT / 'runs' / '2026-12-28' / '_to_delete' / 'raw200'                                              # 1.7 GB, only needed by embed
CH = GREEDY8 + [c for c in UNICORN_DEFAULT if c not in GREEDY8]
SETS = {'ours': GREEDY8, 'factory': UNICORN_DEFAULT}


def windows(limit=165):
    """61 recordings one after the other; resumes"""
    import time
    from scipy.signal import butter, iirnotch, resample_poly, sosfilt, tf2sos
    from vig.cao_data import ALL, FS, WIN_S, files, montage_data
    from vig.cao_raw import RAW_ROOT
    from vig.external_ds004902 import read_set
    sos = np.vstack([butter(4, [0.3, 75], btype='band', fs=FS, output='sos'), tf2sos(*iirnotch(50, 30, fs=FS)), tf2sos(*iirnotch(60, 30, fs=FS))])
    WINDOWS.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), WIN_S * FS
    for si, f in enumerate(files(RAW_ROOT)):
        p = WINDOWS / f's{si:02d}.npy'
        if p.exists():
            continue
        if time.time() - t0 > limit:
            return print('continue', si, flush=True)
        x, labels, fs = read_set(f)
        assert fs == FS
        up = [q.upper() for q in labels]
        x -= 0.5 * (x[:, [up.index('A1')]] + x[:, [up.index('A2')]])
        keep = [i for i, q in enumerate(up) if q not in ('A1', 'A2') and 'VEHICLE' not in q]
        x = montage_data(x[:, keep], [labels[i] for i in keep])[:, [ALL.index(c) for c in CH]]
        k = len(x) // n
        x = x[:k * n] - x[:1]
        y = np.stack([resample_poly(sosfilt(sos, x[:, c]), 2, 5) for c in range(len(CH))]) / 100.0           # units of 100 uV
        np.save(WINDOWS / 'tmp.npy', y.reshape(len(CH), k, WIN_S * 200).transpose(1, 0, 2).astype(np.float16))
        (WINDOWS / 'tmp.npy').replace(p)
        print(si, f.stem, k, 'SD (uV)', np.round(100 * y[:, 60000:].std(1), 1), round(time.time() - t0), flush=True)
    print('all windows done')


def embed():
    """frozen encoders on the raw recordings, one embedding per electrode as in frozen_probes.py; resumes"""
    from frozen_probes import SPATIAL8, encoders
    OUT.mkdir(parents=True, exist_ok=True)
    for name, chans in SETS.items():
        p = OUT / f'embedding_{name}.npz'
        if p.exists():
            continue
        f, i, out = encoders(list(chans), SPATIAL8 if name == 'ours' else list(chans)), [CH.index(c) for c in chans], {}
        for si in range(61):
            x = np.load(WINDOWS / f's{si:02d}.npy')[:, i].astype(np.float32)
            for k, g in f.items():
                out.setdefault(k, []).append(g(x))
            if si % 10 == 0:
                print(name, si, flush=True)
        np.savez(p, **{k: np.concatenate(v).astype(np.float32) for k, v in out.items()})


# ----------------------------------------------------------------------------- band-power networks (same settings, seeds and splits as the original runs)
NETS = {'VIGNet': ('vignet', 1), 'GRU': ('gru', 38)}
CONDITIONS = ('raw:ours', 'raw:factory', 'cleaned:factory')
QUEUE = [(c, n, 'ws') for c in CONDITIONS for n in NETS]             # with the squared error these two were run on the cleaned recordings at our positions only


def band(kind, electrodes):
    """real-time band power [N, 8, 4] of the cleaned or the raw recordings, z-scored with the first 5 min, and the meta data"""
    from vig.cao_bench import zscore
    from vig.cao_data import ALL, CACHE, load_meta
    m = load_meta()
    E = np.load((CACHE if kind == 'cleaned' else CACHE.with_name('cao_cache_raw')) / 'de_causal.npy')
    return zscore(E, m['session'], 'calib')[:, [ALL.index(c) for c in SETS[electrodes]]], m


def folder(cond, name, loss):
    return OUT / f"{cond.replace(':', '_')}_{name}_{loss}"


def _fit_net(job):
    """one training: j = 0..3 inner fold, 4 = all training participants.  Seed 1 of the original runs; outputs of all 20 epochs"""
    import time
    import torch
    from vig.constants import SEED
    from vig.models import eegnet_train
    from vig.splits import inner_splits
    cond, name, loss, s, j, end = job
    if time.time() > end:
        return
    torch.set_num_threads(1)
    if cond not in _D:
        _D.clear()
        X, m = band(*cond.split(':'))
        _D[cond] = torch.from_numpy(np.ascontiguousarray(X, np.float32)), m
    (X, m), (arch, c) = _D[cond], NETS[name]
    y, sub, sess = np.asarray(m['perclos'], float), m['subject'], m['session']
    valid, tr, te, ctx = np.isfinite(y), np.where(sub != s)[0], np.where(sub == s)[0], None
    if c > 1:                                                        # the c most recent windows of the same session, oldest first
        u, first = np.unique(sess, return_index=True)
        f = first[np.searchsorted(u, sess)]
        ctx = torch.from_numpy(np.stack([np.maximum(np.arange(len(y)) - k, f) for k in range(c - 1, -1, -1)], 1))
    lo, hi = np.percentile(y[tr[valid[tr]]], [1, 99])
    t = torch.from_numpy(np.clip((np.where(valid, y, lo) - lo) / (hi - lo), 0, 1).astype(np.float32))
    rows, ev = (tr, te) if j == 4 else inner_splits(sub, tr)[j]
    g = torch.from_numpy(np.unique(sess, return_inverse=True)[1].astype(np.int64)) if loss == 'ws' else None
    q = eegnet_train(X, t, torch.from_numpy(rows[valid[rows]]), 'reg', 20, SEED + 100 * int(s) + (0 if j == 4 else j + 1), eval_idx=[torch.from_numpy(ev)], arch=arch, ctx=ctx, groups=g)[1]
    d = folder(cond, name, loss)
    np.savez(d / f'tmp_{s}_{j}.npz', out=np.stack([v[0] for v in q]).astype(np.float32), ev=ev, lo=lo, hi=hi)
    (d / f'tmp_{s}_{j}.npz').replace(d / f'fit_{s}_{j}.npz')
    return job[:5]


_D = {}


def nets(limit=145, workers=4):
    """resumes after every training; stops starting new ones after `limit` seconds (0: no limit)"""
    import multiprocessing as mp
    import time
    from vig.cao_data import load_meta
    S, end, J = np.unique(load_meta()['subject']), time.time() + (limit or 1e9), []
    for cond, name, loss in QUEUE:
        folder(cond, name, loss).mkdir(parents=True, exist_ok=True)
        J += [(cond, name, loss, int(s), j, end) for s in S for j in range(5) if not (folder(cond, name, loss) / f'fit_{s}_{j}.npz').exists()]
    with mp.get_context('fork').Pool(workers) as P:
        n = sum(r is not None for r in P.imap_unordered(_fit_net, J, chunksize=1))
    print(f'{n} trainings done, {len(J) - n} left;', {'/'.join(q): len(list(folder(*q).glob('fit_*.npz'))) for q in QUEUE}, flush=True)


# ----------------------------------------------------------------------------- frozen encoders and MLP
ENC = {'CBraMod frozen': 'cbramod_spatial', 'LaBraM frozen': 'labram'}


def fit():
    """ridge read-outs of the embeddings of the raw recordings, both losses, as in frozen_probes.py; resumes"""
    from frozen_probes import ridge
    from vig.cao_data import load_meta
    from vig.constants import CALIB_WINDOWS
    m = load_meta()
    for name in SETS:
        for e in ENC.values():
            for loss in ('se', 'ws'):
                p, x = OUT / f'raw_{name}_{e}_{loss}.npz', {}
                if p.exists():
                    continue
                E = np.load(OUT / f'embedding_{name}.npz')[e]
                for s in np.unique(m['session']):                    # first 5 min of the session, as frozen_probes.features
                    i = np.where(m['session'] == s)[0]
                    r = E[i[:CALIB_WINDOWS]]
                    E[i] = (E[i] - r.mean(0)) / (r.std(0) + 1e-6)
                o, info = ridge(E.reshape(len(E), -1), m, x, loss == 'ws')
                q = np.array(x['oof'])
                np.savez_compressed(p, out=o.astype(np.float32), out_session=x['out_session'].astype(np.float32), subjects=q[:, 0].astype(int), oof_mean=q[:, 1], oof_sd=q[:, 2], info=json.dumps(info))
                print(p.stem, 'done', flush=True)


def _fit_mlp(job):
    import time
    import domain_generalization as dgn
    from jne_checks import _bank, _col_r, _lib_cached
    from vig.constants import SEED
    from vig.metrics import ALPHAS, causal_ema
    from vig.splits import inner_splits
    cond, loss, s, k, end = job
    if time.time() > end:
        return
    if cond not in _D:
        _D.clear()
        X, m = band(*cond.split(':'))
        _D[cond] = np.clip(X.reshape(len(X), -1), -dgn.CLIP, dgn.CLIP).astype(np.float32), m
    X, m = _D[cond]
    y, sub, sess = np.asarray(m['perclos'], float), m['subject'], m['session']
    valid, tr, te = np.isfinite(y), np.where(sub != s)[0], np.where(sub == s)[0]
    mask, fit_, lib = valid & (m['t'] >= 38), tr[valid[tr]], _lib_cached()
    lo, hi = np.percentile(y[fit_], [1, 99])
    yy, pos, seed, c = np.clip((np.where(valid, y, lo) - lo) / (hi - lo), 0, 1), np.full(len(y), -1), SEED + 100 * int(s) + 1000 * k, loss == 'ws'
    pos[tr] = np.arange(len(tr))
    oof = np.full((dgn.EPOCHS, len(dgn.LRS), len(tr)), np.nan, np.float32)
    for j, (itr, iva) in enumerate(inner_splits(sub, tr)):
        oof[..., pos[iva]] = _bank(lib, X, yy, sess, itr[valid[itr]], iva, seed + j + 1, c)
    ph, flat = _bank(lib, X, yy, sess, fit_, te, seed, c), oof.reshape(-1, len(tr)).T.astype(np.float64)
    V = [dgn.ema_cols(flat, a, sess[tr]) for a in ALPHAS]
    g = [[np.where(mask[tr] & (sess[tr] == u))[0] for u in np.unique(sess[sub == q])] for q in np.unique(sub[tr])]
    pooled = np.stack([dgn.mean_r(v, y[tr], sub[tr], mask[tr]) for v in V], -1)
    within = np.stack([np.mean([np.mean([_col_r(v[i], y[tr][i]) for i in x], 0) for x in g], 0) for v in V], -1)
    o = []
    for sc in (pooled, within):
        e, r, a = np.unravel_index(np.argmax(sc.reshape(dgn.EPOCHS, len(dgn.LRS), len(ALPHAS))), (dgn.EPOCHS, len(dgn.LRS), len(ALPHAS)))
        o.append(causal_ema((ph[e, r] * (hi - lo) + lo).astype(np.float64), ALPHAS[a], sess[te]))
    np.savez_compressed(folder(cond, 'MLP', loss) / f'{s}_{k}.npz', te=te, o=o[0], o2=o[1])
    return job


def mlp(limit=150):
    """three seeds, both losses; resumes"""
    import time
    from jne_alarm import pool
    from jne_checks import _lib
    from vig.cao_data import load_meta
    _lib()
    J, end = [], time.time() + limit
    for cond in CONDITIONS:
        for loss in ('ws', 'se'):
            folder(cond, 'MLP', loss).mkdir(parents=True, exist_ok=True)
            J += [(cond, loss, int(s), k, end) for s in np.unique(load_meta()['subject']) for k in range(3) if not (folder(cond, 'MLP', loss) / f'{s}_{k}.npz').exists()]
    n = sum(r is not None for r in pool(_fit_mlp, J))
    print(f'{n} done, {len(J) - n} left', flush=True)


# ----------------------------------------------------------------------------- every network against the ridge of its condition
def from_fits(D, d):
    """output of a band-power network, selected with pooled and with within-session inner scores; share of the outputs at a limit of the sigmoid"""
    from vig.metrics import ALPHAS, causal_ema, pearson, select_score
    out, edge = np.full((2, len(D.y)), np.nan), []
    for s in D.S:
        F = [dict(np.load(d / f'fit_{s}_{j}.npz')) for j in range(5)]
        tr, te, k = np.where(D.sub != s)[0], F[4]['ev'], float(F[4]['hi'] - F[4]['lo'])
        oof = np.full((20, len(D.y)), np.nan)
        for q in F[:4]:
            oof[:, q['ev']] = q['out']
        assert np.isfinite(oof[:, tr]).all()
        g, best = [[np.where(D.mask[tr] & (D.sess[tr] == u))[0] for u in np.unique(D.sess[D.sub == b])] for b in np.unique(D.sub[tr])], [(-np.inf,), (-np.inf,)]
        for e in range(20):
            for a in ALPHAS:
                v = causal_ema(oof[e, tr], a, D.sess[tr])
                sc = (select_score(v, 'reg', None, D.y[tr], D.sub[tr], D.mask[tr], 'r'), np.mean([np.mean([pearson(v[w], D.y[tr][w]) for w in x]) for x in g]))
                best = [max(b, (c, e, a), key=lambda q: q[0]) for b, c in zip(best, sc)]
        for i, (_, e, a) in enumerate(best):
            out[i, te] = causal_ema(float(F[4]['lo']) + k * F[4]['out'][e].astype(float), a, D.sess[te])
        edge.append(((F[4]['out'][-1] < .01) | (F[4]['out'][-1] > .99)).mean())
    return out, float(np.mean(edge))


def _from_fits(job):
    from jne_core import Data
    p = folder(*job) / 'selected.npz'
    if not p.exists():
        o, e = from_fits(Data('drv'), folder(*job))
        np.savez(p, out=o, at_limit=e)


def given(D):
    """raw recordings, within-session loss: is the lead of the encoders ocular or muscular?  Partial correlation with the label given the smoothed log power at the
    frontopolar sites (1-4 Hz: blinks, eye movements) or at the temporal sites (40-50 Hz: muscles), within sessions"""
    from jne_core import add_holm, compare
    from vig.cao_data import ALL, CACHE
    from vig.metrics import causal_ema
    P, T = np.load(CACHE.with_name('cao_cache_raw') / 'pow.npy').astype(float), [c for c in ('T7', 'T8', 'T3', 'T4') if c in ALL]
    Z, R = {'eye': P[:, [ALL.index('FP1'), ALL.index('FP2')], 0].mean(1), 'muscle': P[:, [ALL.index(c) for c in T], 3].mean(1)}, {}
    W = {s: [np.where(D.mask & (D.sess == u))[0] for u in np.unique(D.sess[D.sub == s])] for s in D.S}

    def part(o, z):
        v = []
        for s in D.S:
            q = []
            for i in W[s]:
                c = np.corrcoef([o[i], D.y[i], z[i]])
                q.append((c[0, 1] - c[0, 2] * c[1, 2]) / np.sqrt((1 - c[0, 2] ** 2) * (1 - c[1, 2] ** 2)))
            v.append(np.mean(q))
        return np.array(v)
    for name in SETS:
        O = {n: np.load(OUT / f'raw_{name}_{e}_ws.npz')['out'].astype(float) for n, e in (('ridge', 'ridge'), *ENC.items())}
        for k, z in Z.items():
            z = causal_ema(z, .8, D.sess)
            A = {n: part(o, z) for n, o in O.items()}
            R[f'{name}|{k}'] = Q = {n: compare(A[n], A['ridge']) for n in ENC}
            add_holm(Q, list(Q))
            print('raw', name, 'given', k, {n: (round(q['a'], 3), round(q['b'], 3), round(q['diff'], 3), round(q['p'], 3)) for n, q in Q.items()}, flush=True)
    return R


def summary():
    from jne_alarm import pool
    from jne_checks import LINEAR, NEWRUNS, WS, from_folds, ridge_nesting, within_gram
    from jne_core import Data, Gram, add_holm, compare, nested_ridge, save
    from vig.metrics import pearson
    D, R, V = Data('drv'), {}, {}
    r = lambda o: D.score(pearson, np.asarray(o, float))
    complete = [q for q in QUEUE if len(list(folder(*q).glob('fit_*.npz'))) == 5 * len(D.S)]
    pool(_from_fits, complete)
    for cond in ('cleaned:ours', *reversed(CONDITIONS)):
        X, _ = band(*cond.split(':'))
        for loss in ('se', 'ws'):
            p, A = OUT / f"{cond.replace(':', '_')}_ridge_{loss}.npz", {}
            if not p.exists():
                G = Gram(X.astype(float), D) if loss == 'se' else within_gram(D, X.astype(float))
                np.savez(p, out=nested_ridge(G, D)[0]['out'], out_session=ridge_nesting(D, G)[1])
            q = np.load(p)
            ref = r(q['out']), r(q['out_session'])
            if cond == 'cleaned:ours':
                for n, runs in WS['drv'].items():
                    q = [dict(np.load(NEWRUNS / f"drv__{v}__{'se' if loss == 'se' else 'wl' if n in LINEAR else 'ws'}" / 'stored.npz')) for v in runs]
                    A[n] = np.mean([x['r'] for x in q], 0), np.mean([x['r_session'] for x in q], 0)
            for q in complete:
                if q[0] == cond and q[2] == loss:
                    A[q[1]] = tuple(map(r, np.load(folder(*q) / 'selected.npz')['out']))
            if cond == 'cleaned:factory':
                for n, v in (('EEGNet', 'EEGNet-factory8-reg-incEA'), ('EEG-Conformer', 'Conformer-factory8-reg')):
                    d = NEWRUNS / f"drv__{v}__{'se' if loss == 'se' else 'wl' if n in LINEAR else 'ws'}"
                    A[n] = r(from_folds(D, d)[0]), r(from_folds(D, d, True)[0])
            F = OUT.parent / 'mlp_stored' if cond == 'cleaned:ours' else folder(cond, 'MLP', loss)
            M = []
            for k in range(3):
                o = np.full((2, len(D.y)), np.nan)
                for s in D.S:
                    q = np.load(F / (f"driving_{s}_{k}_{int(loss == 'ws')}.npz" if cond == 'cleaned:ours' else f'{s}_{k}.npz'))
                    o[0, q['te']], o[1, q['te']] = q['o'], q['o2']
                M.append((r(o[0]), r(o[1])))
            A['MLP'] = tuple(np.mean(M, 0))
            for n, e in ENC.items():
                q = np.load(OUT / f"{cond.replace(':', '_')}_{e}_{loss}.npz") if cond.startswith('raw') else np.load(
                    OUT.parent / f"check_probe_drv_{e}{'_factory' if 'factory' in cond else ''}{'_within' if loss == 'ws' else ''}.npz")
                A[n] = r(q['out']), r(q['out_session'])
            for i, inner in enumerate(('pooled', 'within')):
                Q = {n: compare(a[i], ref[i]) for n, a in A.items()}
                V |= {(cond, loss, inner, n): a[i] - ref[i] for n, a in A.items()}
                add_holm(Q, list(Q))
                R[f'{cond}|{loss}|{inner}'] = dict(ridge=float(ref[i].mean()), nets=Q)
                print(cond, loss, inner, 'ridge', round(ref[i].mean(), 3), {n: (round(q['diff'], 3), round(q['p'], 3), round(q['p_holm'], 3)) for n, q in Q.items()}, flush=True)
    for loss in ('se', 'ws'):                                        # the lead averaged over recordings x electrodes: one test per network
        for inner in ('pooled', 'within'):
            Q = {}
            for n in ('MLP', 'VIGNet', 'GRU', *ENC):
                v = [V[c, loss, inner, n] for c in ('cleaned:ours', *CONDITIONS) if (c, loss, inner, n) in V]
                if len(v) == 4:
                    Q[n] = compare(np.mean(v, 0), np.zeros(len(D.S)))
            add_holm(Q, list(Q))
            R[f'average|{loss}|{inner}'] = Q
            print('average', loss, inner, {n: (round(q['diff'], 3), [round(x, 3) for x in q['ci']], round(q['p'], 4), round(q['p_holm'], 4), q['higher']) for n, q in Q.items()}, flush=True)
    R['given'] = given(D)
    R['at_limit'] = {'/'.join(q): float(np.load(folder(*q) / 'selected.npz')['at_limit']) for q in complete}
    save('check_conditions', R)


if __name__ == '__main__':
    for part in sys.argv[1:]:
        globals()[part]()
