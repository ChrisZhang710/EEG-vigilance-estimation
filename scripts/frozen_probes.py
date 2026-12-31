"""Frozen encoders (CBraMod, LaBraM) with a linear read-out on eight electrodes in real time, both datasets (no training of the encoders).

8-s windows at 200 Hz (causal filters), one embedding per electrode averaged over the eight 1-s patches (CBraMod: electrodes in spatial order), z-scored
with the first 38 windows of the session, ridge (chosen by r) or balanced logistic regression (macro-F1), regularisation and smoothing by the inner
group 4-fold cross-validation.  Only the eight electrodes enter the encoders.

  python scripts/frozen_probes.py embed           # needs torch and the weights of scripts/download_pretrained.py; CPU: 15 min
  python scripts/frozen_probes.py fit             # ridge 10 min, logistic regression 1-2 h on two CPU cores -> runs/2026-12-28/r7_probe_*.npz
  python scripts/frozen_probes.py curve nested    # frozen CBraMod in the driving dataset: fewer training participants; outputs for a fully nested alarm (30 min)
  python scripts/frozen_probes.py embed_checks fit_checks   # driving dataset: factory electrodes of the headset, input above 4 Hz; inner outputs for jne_checks.py

The logistic regressions are solved together by scripts/batched_logreg.py.  Scores: scripts/jne_analysis.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from vig.constants import CALIB_WINDOWS, GREEDY8                                                               # noqa: E402
from vig.metrics import ALPHAS, causal_ema, select_score                                                       # noqa: E402
from vig.splits import inner_splits, outer_splits                                                              # noqa: E402

OUT, CACHE = ROOT / 'runs' / '2026-12-28', ROOT / 'data' / 'raw_cache'
SPATIAL8 = ['T7', 'TP7', 'TP8', 'P2', 'POZ', 'PO4', 'OZ', 'O2']
JOBS = {'seed_labram': 'seed', 'seed_cbramod_spatial': 'seed', 'drv_labram': 'drv', 'drv_cbramod_spatial': 'drv'}
CS = (1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0)


def windows(ds, chans=GREEDY8, above=None):
    """-> blocks of [n, 8, 1600], units of 100 uV; above: causal high-pass at this frequency (Hz) on the continuous session (driving dataset)"""
    if ds == 'seed':
        from vig.data import channel_idx
        X, ci = np.load(CACHE / 'raw200_causal.npy', mmap_mode='r'), channel_idx(chans)
        for i in range(0, len(X), 512):
            yield np.asarray(X[i:i + 512])[:, ci]
    else:
        from scipy.signal import butter, sosfilt
        from vig.cao_data import ALL, files, load_meta, montage_data, raw200_windows
        from vig.external_ds004902 import read_set
        m, ci = load_meta(), [ALL.index(c) for c in chans]
        for si, f in enumerate(files()):
            data, labels, _ = read_set(f)
            x = raw200_windows(montage_data(data, labels)[:, ci], int((m['session'] == si).sum()), True)
            if above:
                n, c, t = x.shape
                y = sosfilt(butter(4, above, 'high', fs=200, output='sos'), x.astype(np.float64).transpose(1, 0, 2).reshape(c, -1), axis=1)
                x = y.reshape(c, n, t).transpose(1, 0, 2).astype(np.float32)
            yield x


def encoders(chans, order):
    """-> {name: function [b, 8, 1600] -> [b, 8, 200]}; CBraMod reads the electrodes in the order given"""
    import torch
    from vig.cbramod import CBraModNet
    from vig.labram import LaBraMNet
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cb, lb = CBraModNet(1).to(dev).eval(), LaBraMNet(chans, 1).to(dev).eval()
    go, back = [chans.index(c) for c in order], [order.index(c) for c in chans]

    def cbramod(x):
        b, c, t = x.shape
        return cb.backbone(x[:, go].view(b, c, t // 200, 200)).mean(2)[:, back]

    def labram(x):                                                   # LaBraMNet.forward up to the tokens, then the pre-training norm
        b, c, t = x.shape
        a = t // 200
        h, pe = lb.patch_embed(x.view(b, c, a, 200)), lb.pos_embed[:, lb.input_chans]
        pos = pe[:, 1:, :].unsqueeze(2).expand(b, -1, a, -1).flatten(1, 2)
        tim = lb.time_embed[:, :a, :].unsqueeze(1).expand(b, c, -1, -1).flatten(1, 2)
        h = torch.cat((lb.cls_token.expand(b, -1, -1) + pe[:, :1], h + pos + tim), 1)
        for blk in lb.blocks:
            h = blk(h)
        return lb.fc_norm(h[:, 1:]).view(b, c, a, 200).mean(2)

    def run(f):
        def g(X):
            with torch.no_grad():
                return np.concatenate([f(torch.from_numpy(np.asarray(X[i:i + 64], np.float32)).to(dev)).float().cpu().numpy() for i in range(0, len(X), 64)])
        return g
    return {'cbramod_spatial': run(cbramod), 'labram': run(labram)}


def write(ds, suffix='', chans=GREEDY8, order=SPATIAL8, above=None):
    f = encoders(list(chans), list(order))
    out = {k: [] for k in f}
    for X in windows(ds, chans, above):
        for k in f:
            out[k].append(f[k](X))
    for k, v in out.items():
        np.save(CACHE / f'r7_{ds}_{k}{suffix}.npy', np.concatenate(v))
        print(ds, k + suffix, 'embedded', flush=True)


def embed():
    write('seed')
    write('drv')


def embed_checks():
    from vig.constants import UNICORN_DEFAULT
    write('drv', '_factory', UNICORN_DEFAULT, UNICORN_DEFAULT)
    write('drv', '_hp4', above=4)


def load(ds):
    if ds == 'seed':
        from vig.data import load_meta
    else:
        from vig.cao_data import load_meta
    return load_meta()


def features(name, m):
    E = np.load(CACHE / f'r7_{name}.npy').astype(np.float64 if name.startswith('seed') else np.float32)
    for s in np.unique(m['session']):
        i = np.where(m['session'] == s)[0]
        r = E[i[:CALIB_WINDOWS]]
        E[i] = (E[i] - r.mean(0)) / (r.std(0) + 1e-6)
    return E.reshape(len(E), -1)


def ridge(X, m, extra=None, within=False):
    """linear_fit_predict(..., 'reg') for the whole grid at once, from the sums of every subject.  extra: filled with the mean and SD of the smoothed inner
    outputs ('oof') and with the output when the inner selection scores within sessions instead of within subjects ('out_session').  within: fitted on features and labels without the mean of their session"""
    X, y, sub, sess = X.astype(np.float64), m['perclos'].astype(float), m['subject'], m['session']
    v = np.isfinite(y)
    mask, lams = v & (m['t'] >= CALIB_WINDOWS), 10.0 ** np.arange(0, 8)
    G = {}
    for s in np.unique(sub):
        i = np.where((sub == s) & v)[0]
        A, b = X[i], y[i].copy()
        if within:
            for u in np.unique(sess[i]):
                q = sess[i] == u
                A[q], b[q] = A[q] - A[q].mean(0), b[q] - b[q].mean()
        G[s] = (A.T @ A, A.sum(0), A.T @ b, b.sum(), len(i))

    def fit(subs, te):
        a, b, c, d, n = [sum(G[s][k] for s in subs) for k in range(5)]
        mu, ym = b / n, d / n
        w, V = np.linalg.eigh(a - n * np.outer(mu, mu))
        return ((X[te] - mu) @ V) @ ((V.T @ (c - n * mu * ym))[:, None] / (np.maximum(w, 0)[:, None] + lams)) + ym
    out, info = np.full(len(y), np.nan), {}
    for s, tr, te in outer_splits(sub):
        oof = np.full((len(y), len(lams)), np.nan)
        for itr, iva in inner_splits(sub, tr):
            oof[iva] = fit(np.unique(sub[itr]), iva)
        sc = [[select_score(causal_ema(oof[tr, i], a, sess[tr]), 'reg', None, y[tr], sub[tr], mask[tr], 'r') for a in ALPHAS] for i in range(len(lams))]
        i, a = np.unravel_index(np.argmax(sc), (len(lams), len(ALPHAS)))
        P = fit(np.unique(sub[tr]), te)
        out[te], info[int(s)] = causal_ema(P[:, i], ALPHAS[a], sess[te]), (float(lams[i]), ALPHAS[a])
        if extra is not None:
            u = causal_ema(oof[tr, i], ALPHAS[a], sess[tr])[mask[tr]]
            extra.setdefault('oof', []).append((s, u.mean(), u.std()))
            g = [[np.where(mask[tr] & (sess[tr] == q))[0] for q in np.unique(sess[sub == k])] for k in np.unique(sub[tr])]
            sc = [[np.mean([np.mean([np.corrcoef(v[w], y[tr][w])[0, 1] for w in x]) for x in g]) for v in (causal_ema(oof[tr, i], a, sess[tr]) for a in ALPHAS)] for i in range(len(lams))]
            i, a = np.unravel_index(np.argmax(sc), (len(lams), len(ALPHAS)))
            extra.setdefault('out_session', np.full(len(y), np.nan))[te] = causal_ema(P[:, i], ALPHAS[a], sess[te])
    return out, info


def logistic(X, m, group=3):
    """scikit-learn's balanced logistic regression, solved for `group` outer folds, all inner folds and all C at once"""
    import torch
    from batched_logreg import fit_many
    y, sub, sess = m['label'], m['subject'], m['session']
    v, n, F = y >= 0, len(y), outer_splits(m['subject'])
    mask, X, yt = v & (m['t'] >= CALIB_WINDOWS), torch.from_numpy(X.astype(np.float32)), torch.from_numpy(np.where(v, y, 0).astype(np.int64))

    def rows(i):
        q = np.zeros(n, bool)
        q[i[v[i]]] = True
        return torch.from_numpy(q)

    def proba(th):
        return torch.softmax((X @ th[:, :, :-1].reshape(-1, X.shape[1]).T).view(n, len(th), 3) + th[:, :, -1], 2).numpy()
    info, out = {}, np.full((n, 3), np.nan)
    for g in range(0, len(F), group):
        J = [(s, C, iva, rows(itr)) for s, tr, te in F[g:g + group] for C in CS for itr, iva in inner_splits(sub, tr)]
        P = proba(fit_many(X, yt, [j[3] for j in J], [j[1] for j in J])[0])
        for s, tr, te in F[g:g + group]:
            best = (None, None, -np.inf)
            for C in CS:
                oof = np.full((n, 3), np.nan)
                for q, j in enumerate(J):
                    if j[0] == s and j[1] == C:
                        oof[j[2]] = P[j[2], q]
                for a in ALPHAS:
                    sc = select_score(causal_ema(oof[tr], a, sess[tr]), 'cls', y[tr], None, sub[tr], mask[tr])
                    if sc > best[2]:
                        best = (C, a, sc)
            info[int(s)] = best[:2]
        print('  outer folds', g + 1, 'to', min(g + group, len(F)), flush=True)
    for g in range(0, len(F), 9):
        B = F[g:g + 9]
        P = proba(fit_many(X, yt, [rows(tr) for _, tr, _ in B], [info[int(s)][0] for s, _, _ in B])[0])
        for q, (s, tr, te) in enumerate(B):
            out[te] = causal_ema(P[te, q], info[int(s)][1], sess[te])
    return out, info


def fit():
    for name, ds in JOBS.items():
        m = load(ds)
        X = features(name, m)
        for task, f in (('reg', ridge), ('cls', logistic)):
            p = OUT / f'r7_probe_{name}_{task}.npz'
            if not p.exists():
                o, info = f(X, m)
                np.savez_compressed(p, out=o.astype(np.float32), info=json.dumps(info))
                print(name, task, 'done', flush=True)


def fit_checks(only=None):
    """ridge read-outs for scripts/jne_checks.py -> runs/2026-12-28/jne/check_probe_*.npz"""
    names = list(JOBS) + [f'drv_{e}_{k}' for e in ('cbramod_spatial', 'labram') for k in ('factory', 'hp4')]
    for name in [only] if only else names + [f'{n}_within' for n in names if not n.endswith('hp4')]:      # _within: no level of the session in the loss
        p, x = OUT / 'jne' / f'check_probe_{name}.npz', {}
        if not p.exists():
            m = load(name[:4].strip('_'))
            o, info = ridge(features(name.removesuffix('_within'), m), m, x, name.endswith('_within'))
            q = np.array(x['oof'])
            np.savez_compressed(p, out=o.astype(np.float32), out_session=x['out_session'].astype(np.float32), subjects=q[:, 0].astype(int), oof_mean=q[:, 1], oof_sd=q[:, 2], info=json.dumps(info))
            print(name, 'done', flush=True)


class ReadOut:
    """ridge read-out for subsets of the training participants (Cholesky factorisation per penalty); used by curve() and nested()"""

    def __init__(self, name):
        self.m = load(JOBS[name])
        self.X, self.y, self.sub, self.sess = features(name, self.m).astype(np.float32), self.m['perclos'].astype(float), self.m['subject'], self.m['session']
        v = np.isfinite(self.y)
        self.mask, self.lams, self.G = v & (self.m['t'] >= CALIB_WINDOWS), 10.0 ** np.arange(0, 8), {}
        for s in np.unique(self.sub):
            i = np.where((self.sub == s) & v)[0]
            A = self.X[i].astype(np.float64)
            self.G[s] = (A.T @ A, A.sum(0), A.T @ self.y[i], self.y[i].sum(), len(i))

    def fit(self, rows, te, lams):
        from scipy.linalg import cho_factor, cho_solve
        a, b, c, d, n = [sum(self.G[s][k] for s in np.unique(self.sub[rows])) for k in range(5)]
        mu, ym, W = b / n, d / n, []
        S, q = a - n * np.outer(mu, mu), c - n * mu * (d / n)
        for lam in lams:
            T = S.copy()
            T.flat[::len(S) + 1] += lam
            W.append(cho_solve(cho_factor(T, overwrite_a=True, check_finite=False), q))
        W = np.array(W).T
        return (self.X[te] @ W.astype(np.float32)).astype(float) - mu @ W + ym

    def choose(self, tr):
        oof = np.full((len(self.y), len(self.lams)), np.nan)
        for itr, iva in inner_splits(self.sub, tr, k=min(4, len(np.unique(self.sub[tr])))):
            oof[iva] = self.fit(itr, iva, self.lams)
        sc = [[select_score(causal_ema(oof[tr, i], a, self.sess[tr]), 'reg', None, self.y[tr], self.sub[tr], self.mask[tr], 'r') for a in ALPHAS] for i in range(len(self.lams))]
        i, a = np.unravel_index(np.argmax(sc), (len(self.lams), len(ALPHAS)))
        return self.lams[i], ALPHAS[a]


def curve(name='drv_cbramod_spatial', sizes=(5, 10, 15, 20), draws=3):
    """training on n participants, the same subsets as vig/lcurve.py -> runs/2026-12-28/jne/curve_*.npz"""
    from vig.splits import subsample_train
    F, R = ReadOut(name), {}
    for n in sizes:
        R[f'n{n}'] = np.full((draws, len(F.y)), np.nan, np.float32)
        for d in range(draws):
            for s, tr, te in outer_splits(F.sub):
                q = subsample_train(F.sub, tr, s, n, d)[0]
                lam, a = F.choose(q)
                R[f'n{n}'][d, te] = causal_ema(F.fit(q, te, [lam])[:, 0], a, F.sess[te])
        print('  ', n, 'participants', flush=True)
    np.savez_compressed(OUT / 'jne' / f'curve_{name}.npz', **R)


def nested(name='drv_cbramod_spatial'):
    """raw outputs for a fully nested alarm: participant j from the model trained without j and without the test participant k"""
    from itertools import combinations
    F = ReadOut(name)
    S = np.unique(F.sub)
    outer = np.full(len(F.y), np.nan, np.float32)
    inner = np.full((len(S), len(F.y)), np.nan, np.float32)
    for s in S:
        tr, te = np.where(F.sub != s)[0], np.where(F.sub == s)[0]
        outer[te] = F.fit(tr, te, [F.choose(tr)[0]])[:, 0]
    for (p, k), (q, j) in combinations(enumerate(S), 2):
        tr = np.where((F.sub != k) & (F.sub != j))[0]
        lam = F.choose(tr)[0]
        for r, u in ((p, j), (q, k)):
            te = np.where(F.sub == u)[0]
            inner[r, te] = F.fit(tr, te, [lam])[:, 0]
    np.savez_compressed(OUT / 'jne' / f'nested_{name}.npz', outer=outer, subjects=S, inner=inner)


if __name__ == '__main__':
    for part in sys.argv[1:]:
        globals()[part]()
