"""Shared by jne_analysis.py: the two datasets, scoring within sessions, and the nested ridge with everything learnt from its inner folds.

Every score is computed within a session and averaged over the sessions of a subject; subjects are the unit of every mean, interval and test."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vig.constants import CALIB_WINDOWS as CAL, GREEDY8                                                     # noqa: E402
from vig.data import to_class                                                                              # noqa: E402
from vig.metrics import ALPHAS, bal_acc, bootstrap_ci, causal_ema, ccc, holm, macro_f1, paired_wilcoxon, pearson, select_score   # noqa: E402
from vig.splits import inner_splits, outer_splits                                                          # noqa: E402

RUNS, OUT = ROOT / 'runs' / '2026-11-23', ROOT / 'runs' / '2026-12-28' / 'jne'
LAMS = 10.0 ** np.arange(0, 8)
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))


class Data:
    """name: 'seed' (SEED-VIG, PERCLOS) or 'drv' (driving dataset, log reaction time)"""

    def __init__(self, name):
        self.name = name
        if name == 'seed':
            from vig.data import load_meta
            m = load_meta()
            self.runs = lambda n, mode='realtime': RUNS / f'{mode}__{n}'
        else:
            from vig.cao_data import load_meta
            m = load_meta()
            self.runs = lambda n, mode='realtime': RUNS / 'cao' / f'{mode}__{n}'
        self.m, self.y, self.lab = m, m['perclos'].astype(float), m['label']
        self.sub, self.sess, self.t = m['subject'], m['session'], m['t']
        self.valid = np.isfinite(self.y)
        self.mask = self.valid & (self.t >= CAL)
        self.cmask = (self.lab >= 0) & (self.t >= CAL)
        self.S = np.unique(self.sub)
        self.groups = {k: [[np.where(mk & (self.sess == u))[0] for u in np.unique(self.sess[self.sub == s])] for s in self.S] for k, mk in (('reg', self.mask), ('cls', self.cmask))}

    def de(self, mode='realtime', channels=GREEDY8, norm=None):
        if self.name == 'seed':
            from vig.data import channel_idx, load_de
            return load_de('lds' if mode == 'offline' else 'causal', norm or ('full' if mode == 'offline' else 'calib'))[:, channel_idx(channels)]
        from vig.cao_bench import ALL, de_features
        return np.asarray(de_features(mode, self.m))[:, [ALL.index(c) for c in channels]].astype(np.float64)

    def feat(self, name, clip=10.0):
        """eye-signal features of vig/p8.py, z-scored with the calibration and limited to +-clip"""
        from vig.constants import DATA
        from vig.data import zscore_sessions
        F = np.load(DATA / f'{name}.npy').astype(np.float64)
        F = zscore_sessions(F.reshape(len(F), -1, 1), self.sess, 'calib')[:, :, 0]
        return np.clip(F, -clip, clip) if clip else F

    def pred(self, n, mode='realtime'):
        o = np.load(self.runs(n, mode) / 'predictions.npz')['out'].astype(float)
        return o if o.ndim == 2 else o.ravel()

    def score(self, f, o, t=None, kind='reg'):
        """per subject: mean over sessions of f(output, target)"""
        t = (self.y if kind == 'reg' else self.lab) if t is None else t
        return np.array([np.mean([f(o[i], t[i]) for i in g]) for g in self.groups[kind]])

    def common(self, o, t=None):
        """the same affine map for every model: mean and SD of the other subjects' outputs -> those of their labels (common-scale scores)"""
        t = self.y if t is None else t
        z = o.copy()
        for s in self.S:
            j = self.mask & (self.sub != s)
            z[self.sub == s] = t[j].mean() + t[j].std() / o[j].std() * (o[self.sub == s] - o[j].mean())
        return z

    def reg(self, o, t=None):
        t = self.y if t is None else t
        z = self.common(o, t)
        return dict(r=self.score(pearson, o, t), ccc=self.score(ccc, o, t), rmse=self.score(rmse, o, t), sd=self.score(lambda a, b: a.std() / b.std(), o, t),
                    ccc_cs=self.score(ccc, z, t), rmse_cs=self.score(rmse, z, t))

    def cls(self, o):
        c = np.argmax(o, 1) if o.ndim == 2 else to_class(o)
        return dict(f1=self.score(macro_f1, c, kind='cls'), bacc=self.score(bal_acc, c, kind='cls'))


def compare(a, b):
    """a minus b, paired over subjects"""
    return dict(a=float(np.mean(a)), b=float(np.mean(b)), diff=float(np.mean(a - b)), ci=[float(v) for v in bootstrap_ci(a - b, 10000)], p=float(paired_wilcoxon(a, b)),
                higher=int((a > b).sum()), n=len(a))


def add_holm(R, keys, field=None):
    q = [R[k] if field is None else R[k][field] for k in keys]
    for x, p in zip(q, holm([x['p'] for x in q])):
        x['p_holm'] = float(p)


def mean_ci(v):
    return dict(mean=float(np.mean(v)), ci=[float(x) for x in bootstrap_ci(v, 10000)], median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)))


class Gram:
    """ridge for the whole grid of penalties from sums over the training subjects (identical to scikit-learn's Ridge)"""

    def __init__(self, X, D, y=None):
        self.X, self.D = X.reshape(len(X), -1).astype(np.float64), D
        y = D.y if y is None else y
        self.G = {s: (self.X[i].T @ self.X[i], self.X[i].sum(0), self.X[i].T @ y[i], y[i].sum(), len(i)) for s in D.S for i in [np.where((D.sub == s) & D.valid)[0]]}

    def fit(self, subs, te, lams=LAMS, coef=False):
        a, b, c, d, n = [sum(self.G[s][k] for s in subs) for k in range(5)]
        mu, ym = b / n, d / n
        w, V = np.linalg.eigh(a - n * np.outer(mu, mu))
        W = V @ ((V.T @ (c - n * mu * ym))[:, None] / (np.maximum(w, 0)[:, None] + np.asarray(lams, float)))
        o = (self.X[te] - mu) @ W + ym
        return (o, W, n) if coef else o

    def count(self, subs):
        return sum(self.G[s][4] for s in subs)


def nested_ridge(X, D, crit='r', y=None, exclude=(), only=None):
    """outer leave-one-subject-out with inner group 4-fold, as vig/experiment.py.  -> smoothed and raw output, chosen settings, and the outputs after
    variance matching ('vm', 'vm_n' with the penalty scaled to the size of the inner training sets) and least-squares rescaling ('ls')"""
    y = D.y if y is None else y
    G = X if isinstance(X, Gram) else Gram(X, D, y)
    out = {k: np.full(len(y), np.nan) for k in ('out', 'raw', 'vm', 'vm_n', 'ls')}
    info = {}
    for s, tr, te in outer_splits(D.sub):
        if only is not None and s not in only:
            continue
        i, a, oof, n_in = inner_choice(G, D, tr, crit, y)
        subs = np.unique(D.sub[tr])
        raw = G.fit(subs, te)[:, i]
        rawn = G.fit(subs, te, [LAMS[i] * G.count(subs) / n_in])[:, 0]
        sm = causal_ema(oof[tr, i], a, D.sess[tr])
        u, v = sm[D.mask[tr]], y[tr][D.mask[tr]]
        k_vm, k_ls = v.std() / u.std(), np.mean((u - u.mean()) * (v - v.mean())) / u.var()
        o, on = causal_ema(raw, a, D.sess[te]), causal_ema(rawn, a, D.sess[te])
        out['raw'][te], out['out'][te] = raw, o
        out['vm'][te], out['vm_n'][te], out['ls'][te] = (v.mean() + k * (q - u.mean()) for k, q in ((k_vm, o), (k_vm, on), (k_ls, o)))
        info[int(s)] = dict(lam=float(LAMS[i]), ema=float(a), slope_vm=float(k_vm), slope_ls=float(k_ls))
    return out, info


def inner_choice(G, D, tr, crit='r', y=None):
    """-> index of the penalty, smoothing factor, out-of-fold outputs [N, 8], mean size of the inner training sets.  The selection score is the one of the
    original runs (windows of a subject pooled over sessions), so that the saved outputs are reproduced."""
    y = D.y if y is None else y
    oof, n_in = np.full((len(y), len(LAMS)), np.nan), []
    for itr, iva in inner_splits(D.sub, tr):
        q = np.unique(D.sub[itr])
        oof[iva] = G.fit(q, iva)
        n_in.append(G.count(q))
    best = (0, 0.0, -np.inf)
    for i in range(len(LAMS)):
        for a in ALPHAS:
            sc = select_score(causal_ema(oof[tr, i], a, D.sess[tr]), 'reg', None, y[tr], D.sub[tr], D.mask[tr], crit)
            if sc > best[2]:
                best = (i, a, sc)
    return best[0], best[1], oof, float(np.mean(n_in))


def save(name, R):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.json').write_text(json.dumps(R, indent=1, default=float))


def load(name):
    return json.loads((OUT / f'{name}.json').read_text())
