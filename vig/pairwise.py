"""
P1-6 (optional): pairwise / relative-change learning.  (python run_all.py pairwise)

Question: "is the user more tired now than D minutes ago?"  Does a model trained directly on such pairs
predict the cross-subject TREND better than the difference of the direct regressor's outputs?

Pre-declared protocol (real-time features only)
  * Features: real-time per-window DE of the 8 electrodes, z-scored with the 5-min calibration, then a
    causal EMA (alpha 0.9) per session.
  * Pairs (t, t - D) inside one session, both after the calibration, D = 5, 10, 20 min (38, 75, 150 windows),
    kept only if |PERCLOS_t - PERCLOS_{t-D}| >= 0.10; label = sign of the change.
  * Pairwise model: logistic regression without intercept on x_t - x_{t-D} (antisymmetric by design), all D
    pooled, C chosen by inner group 4-fold CV on the 20 training subjects (balanced accuracy over pairs).
  * Direct model: sign(y_hat_t - y_hat_{t-D}) of the real-time Ridge-8 output of the main protocol.
  * Leave-one-subject-out; per subject and D, balanced accuracy over the two directions.
    Paired Wilcoxon over subjects, Holm across the three D.
"""
import numpy as np
import pandas as pd

from .constants import CALIB_WINDOWS, GREEDY8
from .data import channel_idx, load_de, load_meta
from .metrics import causal_ema, holm, paired_wilcoxon
from .splits import inner_splits, outer_splits

DELTAS = {5: 38, 10: 75, 20: 150}
MIN_CHANGE = 0.10
CS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0)


def make_pairs(meta, subjects=None):
    """-> arrays (i_now, i_before, label, delta_min, subject)."""
    rows = []
    for sess in np.unique(meta['session']):
        m = np.where(meta['session'] == sess)[0]
        m = m[np.argsort(meta['t'][m])]
        subj = int(meta['subject'][m[0]])
        if subjects is not None and subj not in subjects:
            continue
        y = meta['perclos'][m]
        for dmin, d in DELTAS.items():
            k = np.arange(CALIB_WINDOWS + d, len(m))
            diff = y[k] - y[k - d]
            keep = np.abs(diff) >= MIN_CHANGE
            rows.append(np.stack([m[k][keep], m[k - d][keep], np.sign(diff[keep]), np.full(keep.sum(), dmin),
                                  np.full(keep.sum(), subj)], 1))
    P = np.concatenate(rows)
    return P[:, 0].astype(int), P[:, 1].astype(int), P[:, 2].astype(int), P[:, 3].astype(int), P[:, 4].astype(int)


def _balacc(pred, lab):
    return float(np.mean([np.mean(pred[lab == c] == c) for c in (-1, 1) if np.any(lab == c)]))


def run_pairwise(runs, meta=None):
    from sklearn.linear_model import LogisticRegression
    meta = meta if meta is not None else load_meta()
    X = load_de('causal', 'calib')[:, channel_idx(GREEDY8), :].reshape(len(meta['t']), -1)
    X = causal_ema(X, 0.9, meta['session'])
    i1, i0, lab, dmin, subj = make_pairs(meta)
    D = X[i1] - X[i0]
    yhat = runs[('realtime', 'Ridge-8')]
    direct = np.sign(yhat[i1] - yhat[i0]).astype(int)
    pred = np.zeros(len(lab), int)
    chosen = {}
    for s, tr_w, te_w in outer_splits(meta['subject']):
        tr = ~np.isin(subj, [s]) & np.isin(subj, np.unique(meta['subject'][tr_w]))
        te = subj == s
        idx_tr = np.where(tr)[0]
        inner = inner_splits(subj, idx_tr)
        best = (None, -1)
        for C in CS:
            sc = []
            for a, b in inner:
                mdl = LogisticRegression(C=C, fit_intercept=False, max_iter=1000).fit(D[a], lab[a])
                sc.append(_balacc(mdl.predict(D[b]), lab[b]))
            if np.mean(sc) > best[1]:
                best = (C, np.mean(sc))
        mdl = LogisticRegression(C=best[0], fit_intercept=False, max_iter=1000).fit(D[tr], lab[tr])
        pred[te] = mdl.predict(D[te])
        chosen[int(s)] = best[0]
    rows = []
    for s in np.unique(subj):
        for dm in DELTAS:
            k = (subj == s) & (dmin == dm)
            if k.sum() < 10 or len(np.unique(lab[k])) < 2:
                continue
            rows.append(dict(subject=int(s), delta_min=dm, n_pairs=int(k.sum()),
                             pairwise=_balacc(pred[k], lab[k]), direct=_balacc(direct[k], lab[k])))
    return pd.DataFrame(rows), chosen


def pairwise_report(runs, meta, out_dir):
    df, chosen = run_pairwise(runs, meta)
    df.to_csv(out_dir / 'pairwise.csv', index=False)
    T = []
    for dm in DELTAS:
        q = df[df.delta_min == dm]
        T.append(dict(delta_min=dm, n_subjects=len(q), pairwise=q.pairwise.mean(), direct=q.direct.mean(),
                      pairwise_better=int((q.pairwise > q.direct).sum()), p=paired_wilcoxon(q.pairwise, q.direct)))
    for r, ph in zip(T, holm([r['p'] for r in T])):
        r['p_holm'] = ph
    T = pd.DataFrame(T)
    T.to_csv(out_dir / 'pairwise_tests.csv', index=False)
    L = [f'# Pairwise "more tired than D minutes ago?" (P1-6), {out_dir.name}', '',
         f'Pairs with |change in PERCLOS| >= {MIN_CHANGE}; balanced accuracy over the two directions (0.5 = chance), '
         'mean over subjects. Pairwise: logistic regression on feature differences (no intercept), leave-one-subject-out. '
         'Direct: sign of the change of the real-time Ridge-8 output.', '',
         '| D (min) | subjects | pairwise | direct (Ridge-8) | subjects pairwise better | p | p (Holm) |',
         '|---|---|---|---|---|---|---|']
    L += [f'| {int(r.delta_min)} | {int(r.n_subjects)} | {r.pairwise:.3f} | {r.direct:.3f} | {int(r.pairwise_better)}/{int(r.n_subjects)} | '
          f'{r.p:.2g} | {r.p_holm:.2g} |' for _, r in T.iterrows()]
    L += ['', 'C chosen per fold: ' + ', '.join(f'{k}: {v:g}' for k, v in pd.Series(chosen).value_counts().items())]
    (out_dir / 'pairwise.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'pairwise -> {out_dir / "pairwise.md"}')
    return df, T
