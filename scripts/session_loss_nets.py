"""Networks trained with the within-session loss (squared error after the mean error of each session in the batch is removed), and the driving dataset at the
factory electrodes of the headset.  GPU; safe to stop and start again (finished folds are kept).

  python scripts/session_loss_nets.py --check     # 2-4 min: every configuration runs for a moment, and one saved run is reproduced
  python scripts/session_loss_nets.py             # everything, in order of importance
  python scripts/session_loss_nets.py --list      # what is left

Settings, seeds, epoch grid and splits are read from the exp.json of the original runs (runs/2026-11-23), only the loss or the electrodes change.
For every outer fold the outputs of every epoch are stored, for the inner validation subjects and for the test subject, so that the selection rule and the
nesting of the common-scale scores can be changed later without training again.   -> runs/2026-12-29/nets/<run>/fold_<subject>.npz
Loss 'ws': within-session; 'se': the original squared error; 'wl': within-session with a linear instead of a sigmoid output.  The within-session loss leaves
the level of the output free, and a sigmoid output can then drift to its limit, where it no longer learns: ShallowConvNet collapsed in the first epoch, and 9 to
24% of the outputs of EEG-Conformer reached a limit.  These two were repeated with 'wl' (rule: more than 5% of the outputs within 0.01 of a limit).
"""
import argparse
import datetime as dt
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OLD, OUT = ROOT / 'runs' / '2026-11-23', ROOT / 'runs' / '2026-12-29' / 'nets'
FACTORY = ['FZ', 'C3', 'CZ', 'C4', 'PZ', 'PO7', 'OZ', 'PO8']
S3 = lambda n: [n, n + '-s2', n + '-s3']
DRV = ['VIGNet-ours8-reg', *S3('GRU-ours8-reg'), 'ICNN-ours8-reg', 'EEGNet-ours8-reg-incEA', 'Conformer-ours8-reg']
SEED = [*S3('VIGNet-8-reg'), *S3('GRU-8-reg'), *S3('ICNN-8-reg'), 'Conformer-8-reg-noEA', 'EEGNet-8-reg-incEA-E40', *S3('Shallow-8-reg')]
FAC = ['Conformer-ours8-reg', 'EEGNet-ours8-reg-incEA']


def log(s):
    line = f'[{dt.datetime.now():%m-%d %H:%M}] {s}'
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def jobs():
    """(dataset, original run, loss, factory electrodes, needed)"""
    J = [('drv', n, 'ws', False, True) for n in DRV]
    J += [('seed', n, 'ws', False, True) for n in SEED]
    J += [('drv', n, l, True, True) for n in FAC for l in ('ws', 'se')]
    J += [('seed', n, 'wl', False, True) for n in S3('Shallow-8-reg') + ['Conformer-8-reg-noEA']]                     # sigmoid output at its limits
    J += [('drv', 'Conformer-ours8-reg', 'wl', f, True) for f in (False, True)]
    J += [('drv', n, 'wl', False, False) for n in DRV if 'Conformer' not in n] + [('seed', n, 'wl', False, False) for n in SEED if 'Conformer' not in n and 'Shallow' not in n]
    J += [('drv', 'EEGNet-ours8-reg-incEA', 'wl', True, False)]
    J += [('drv', n, 'se', False, False) for n in DRV] + [('seed', n, 'se', False, False) for n in SEED]
    return J


def folder(j):
    return OUT / f'{j[0]}__{j[1].replace("ours8", "factory8") if j[3] else j[1]}__{j[2]}'


def config(ds, name):
    return json.loads((OLD / ('cao' if ds == 'drv' else '') / f'realtime__{name}' / 'exp.json').read_text())['exp']


class Task:
    """data of one run on the GPU"""

    def __init__(self, ds, name, loss, factory):
        import torch
        from vig.models import EEGNET_HP, device
        self.torch, self.dev, self.ds, self.loss, e = torch, device(), ds, loss, config(ds, name)
        x = e['extra']
        self.arch, self.epochs, self.offset = e['model'], int(x.get('max_epochs', EEGNET_HP['max_epochs'])), int(x.get('seed_offset', 0))
        if ds == 'drv':
            from vig import cao_bench as cb
            m = cb.load_meta()
            band = self.arch in ('vignet', 'gru')
            if band:
                assert not factory
                X = torch.from_numpy(np.ascontiguousarray(cb.de_features('realtime', m)[:, [cb.ALL.index(c) for c in cb.MONTAGES['ours8']]], dtype=np.float32)).to(self.dev)
            elif factory:
                X = self.factory_raw(cb, m, x.get('raw_norm', 'ea'))
            else:
                X = cb.raw_to_gpu('realtime', m, cb.MONTAGES['ours8'], self.dev, x.get('raw_norm', 'ea'))
        else:
            from vig.data import load_meta
            from vig.experiment import Exp, raw_features
            from vig.constants import GREEDY8
            m = load_meta()
            X = torch.from_numpy(raw_features(Exp(**e), list(GREEDY8))).to(self.dev)
        self.X, self.m, self.y = X, m, np.asarray(m['perclos'], np.float64)
        self.sub, self.sess = np.asarray(m['subject']), np.asarray(m['session'])
        self.valid = np.isfinite(self.y)
        self.groups = torch.from_numpy(np.unique(self.sess, return_inverse=True)[1].astype(np.int64)).to(self.dev) if loss in ('ws', 'wl') else None
        c, self.ctx = int(x.get('context', 1)), None
        if c > 1:                                                    # the c most recent windows of the same session, oldest first
            u, first = np.unique(self.sess, return_index=True)
            f = first[np.searchsorted(u, self.sess)]
            self.ctx = torch.from_numpy(np.stack([np.maximum(np.arange(len(self.y)) - k, f) for k in range(c - 1, -1, -1)], 1)).to(self.dev)

    def factory_raw(self, cb, m, norm):
        """PO7 and PO8 are averages of recorded neighbours, taken from the filtered recordings (the filter is linear)"""
        from vig.cao_data import CACHE, CALIB, DERIVED, RAW
        from vig.data import normalize_raw_session
        torch, R = self.torch, np.load(CACHE / 'raw128_causal.npy', mmap_mode='r')
        out = torch.empty((R.shape[0], 8, R.shape[2]), dtype=torch.float32, device=self.dev)
        for s in np.unique(m['session']):
            i = np.where(m['session'] == s)[0]
            r = np.asarray(R[i[0]:i[-1] + 1], dtype=np.float32)
            x = np.stack([r[:, RAW.index(c)] if c in RAW else 0.5 * (r[:, RAW.index(DERIVED[c][0])] + r[:, RAW.index(DERIVED[c][1])]) for c in FACTORY], 1)
            out[i[0]:i[-1] + 1] = torch.from_numpy(normalize_raw_session(x, norm, CALIB)).to(self.dev)
        return out

    def target(self, fit):
        """-> target in [0, 1] on the GPU and the map back (driving dataset: 1st and 99th percentile of the training labels)"""
        lo, hi = np.percentile(self.y[fit], [1, 99]) if self.ds == 'drv' else (0.0, 1.0)
        y = np.clip((np.where(self.valid, self.y, lo) - lo) / (hi - lo), 0, 1) if self.ds == 'drv' else self.y
        return self.torch.from_numpy(y.astype(np.float32)).to(self.dev), float(lo), float(hi)

    def train(self, t, rows, ev, epochs, seed):
        from vig.models import eegnet_train
        T = lambda i: self.torch.from_numpy(np.asarray(i)).to(self.dev)
        c = eegnet_train(self.X, t, T(rows[self.valid[rows]]), 'reg', epochs, seed, eval_idx=[T(ev)], arch=self.arch, ctx=self.ctx, groups=self.groups, linear=self.loss == 'wl')[1]
        return np.stack([q[0] for q in c]).astype(np.float32)

    def fold(self, s, tr, te, epochs=None):
        from vig.constants import SEED as S0
        from vig.splits import inner_splits
        E, seed = epochs or self.epochs, S0 + 100 * int(s) + 1000 * self.offset
        t, lo, hi = self.target(tr[self.valid[tr]])
        pos, oof = np.full(len(self.y), -1), np.full((E, len(tr)), np.nan, np.float32)
        pos[tr] = np.arange(len(tr))
        for j, (itr, iva) in enumerate(inner_splits(self.sub, tr)):
            oof[:, pos[iva]] = self.train(t, itr, iva, E, seed + j + 1)
        return dict(oof=oof, out=self.train(t, tr, te, E, seed), tr=tr, te=te, lo=lo, hi=hi)


def select(T, q, within=False):
    """epoch and smoothing by the mean r of the inner validation subjects (as in the original runs).  -> smoothed output of the test subject, (epoch, alpha)"""
    from vig.metrics import ALPHAS, causal_ema, select_score
    tr, te = q['tr'], q['te']
    mask = T.valid[tr] & (T.m['t'][tr] >= 38)
    g = T.sess[tr] if within else T.sub[tr]
    best = (0, 0.0, -np.inf)
    for e in range(len(q['oof'])):
        for a in ALPHAS:
            r = select_score(causal_ema(q['oof'][e], a, T.sess[tr]), 'reg', None, T.y[tr], g, mask, 'r')
            if r > best[2]:
                best = (e, a, r)
    o = q['lo'] + q['out'][best[0]].astype(np.float64) * (q['hi'] - q['lo'])
    return causal_ema(o, best[1], T.sess[te]), best


def score(T, o):
    """mean over subjects of the mean r over their sessions, windows after the calibration"""
    from vig.metrics import pearson
    ok, R = T.valid & (T.m['t'] >= 38), []
    for s in np.unique(T.sub[np.isfinite(o)]):
        R.append(np.mean([pearson(o[i], T.y[i]) for u in np.unique(T.sess[T.sub == s]) for i in [np.where(ok & (T.sess == u))[0]]]))
    return float(np.mean(R))


def run(j):
    from vig.splits import outer_splits
    d = folder(j)
    d.mkdir(parents=True, exist_ok=True)
    T = Task(*j[:4])
    F, o, t0, edge = outer_splits(T.sub), np.full(len(T.y), np.nan), time.time(), []
    for k, (s, tr, te) in enumerate(F):
        p = d / f'fold_{s}.npz'
        if not p.exists():
            q, t1 = T.fold(s, tr, te), time.time()
            assert np.isfinite(q['out']).all() and np.isfinite(q['oof']).all(), f'non-finite output, subject {s}'
            if q['out'][-1].std() < 1e-5:
                raise FloatingPointError(f'flat output for subject {s}: the network has stopped learning')
            np.savez_compressed(d / 'tmp.npz', **q)
            (d / 'tmp.npz').replace(p)
            if k in (0, len(F) // 2):
                log(f'    fold {k + 1}/{len(F)}, {(time.time() - t0) / 60:.1f} min so far')
        with np.load(p) as z:
            q = {k2: z[k2] for k2 in z.files}
        o[te] = select(T, q)[0]
        edge.append(0.0 if j[2] == 'wl' else float(((q['out'][-1] < .01) | (q['out'][-1] > .99)).mean()))
    np.savez(d / 'out.npz', out=o)
    (d / 'done.json').write_text(json.dumps(dict(r=score(T, o), minutes=(time.time() - t0) / 60, arch=T.arch, epochs=T.epochs, loss=j[2], factory=j[3], original=j[1], at_limit=float(np.mean(edge)))))
    log(f'    mean r {score(T, o):.3f}   ({(time.time() - t0) / 60:.0f} min)' + (f'   WARNING: {np.mean(edge):.0%} of the outputs at a limit' if np.mean(edge) > .05 else ''))
    del T
    clean()


def clean():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check():
    """every configuration: load, two epochs on one inner split, finite output, loss of the right kind; and one fold of a saved run reproduced"""
    import torch
    from vig.models import eegnet_train
    from vig.splits import outer_splits
    # 1. the loss itself, against numpy
    rng, y = np.random.default_rng(0), None
    g, y = rng.integers(0, 5, 600), rng.random(600).astype(np.float32)
    X = torch.from_numpy(rng.normal(size=(600, 8, 4)).astype(np.float32))
    for grp in (None, torch.from_numpy(g)):
        eegnet_train(X, torch.from_numpy(y), torch.arange(600), 'reg', 1, 1, eval_idx=[torch.arange(10)], arch='vignet', groups=grp)
    from vig.models import session_mse
    o, idx = rng.random(256).astype(np.float32), rng.integers(0, 600, 256)
    e = o - y[idx]
    want = np.mean((e - np.array([e[g[idx] == k].mean() for k in g[idx]])) ** 2)
    got = float(session_mse(torch.from_numpy(o), torch.from_numpy(y[idx]), torch.from_numpy(g[idx]), 5))
    assert abs(want - got) < 1e-6, (want, got)
    log('check: within-session loss is computed correctly')
    # 2. every configuration
    seen = set()
    for j in jobs():
        k = (j[0], config(j[0], j[1])['model'], j[2], j[3])
        if k in seen:
            continue
        seen.add(k)
        t0 = time.time()
        T = Task(*j[:4])
        s, tr, te = outer_splits(T.sub)[0]
        t, lo, hi = T.target(tr[T.valid[tr]])
        q = T.train(t, tr[::20], te, 2, 1)
        assert np.isfinite(q).all() and q.std() > 0
        log(f'check: {folder(j).name}: ok ({time.time() - t0:.0f} s; {T.X.shape[1]} electrodes)')
        del T, q
        clean()
    # 3. a saved run, one complete fold with the original loss
    for ds, n in (('drv', 'VIGNet-ours8-reg'), ('seed', 'VIGNet-8-reg')):
        T = Task(ds, n, 'se', False)
        t0 = time.time()
        s, tr, te = outer_splits(T.sub)[0]
        o = select(T, T.fold(s, tr, te))[0]
        old = np.load(OLD / ('cao' if ds == 'drv' else '') / f'realtime__{n}' / 'predictions.npz')['out'][te].astype(float)
        i = T.valid[te] & (T.m['t'][te] >= 38)
        c, d = np.corrcoef(o[i], old[i])[0, 1], np.abs(o - old).max()
        log(f'check: {n}, subject {s}, original loss: correlation with the saved output {c:.4f}, largest difference {d:.4f} ({time.time() - t0:.0f} s per fold)')
        assert c > .95, 'the saved run is not reproduced'
        del T
        clean()
    log('CHECK PASSED')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--cpu', action='store_true', help='allow a run without a GPU (tests)')
    a = ap.parse_args()
    from vig.models import device
    if str(device()) == 'cpu' and not (a.cpu or a.list):
        sys.exit('No GPU found: start it with RUN_SESSION_LOSS.bat (it uses .venv, the CUDA build of PyTorch).')
    if sys.platform == 'win32':                                      # keep Windows awake while this process runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    if a.check:
        return check()
    J = jobs()
    todo = [j for j in J if not (folder(j) / 'done.json').exists()]
    log(f'{len(J) - len(todo)} of {len(J)} runs finished; left: {sum(j[4] for j in todo)} needed, {sum(not j[4] for j in todo)} optional')
    if a.list:
        for j in todo:
            print('  ', 'needed  ' if j[4] else 'optional', folder(j).name)
        return
    told = False
    for n, j in enumerate(todo):
        if not j[4] and not told:
            told = True
            bad = [folder(q).name for q in J if q[4] and not (folder(q) / 'done.json').exists()]
            log('=' * 90)
            log('ALL NEEDED RUNS ARE FINISHED. The rest is optional: you may close this window at any time.' if not bad else f'needed runs that failed: {bad}')
            log('=' * 90)
        log(f'=== {n + 1}/{len(todo)} {folder(j).name}')
        for attempt in (1, 2):                                       # one broken run must not stop the queue; finished folds are kept
            try:
                run(j)
                break
            except Exception as err:                                 # noqa: BLE001
                log(f'!!! attempt {attempt} failed: {err!r}')
                with open(OUT / 'errors.txt', 'a', encoding='utf-8') as f:
                    f.write(f'{folder(j).name}\n{traceback.format_exc()}\n')
                clean()
    left = [folder(j).name for j in J if not (folder(j) / 'done.json').exists()]
    log('FINISHED: all runs complete' if not left else f'FINISHED, not complete: {left}')


if __name__ == '__main__':
    main()
