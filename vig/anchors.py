"""
P1-5 anchor calibration: how accurate does the real-time system get when a new user gives a few
labelled points?  (python run_all.py anchors)

Pre-declared protocol (nothing here is tuned on the test subjects)
  * Bases: real-time outputs already produced by the main protocol (leave-one-subject-out, causal EMA):
      Ridge-8 (lambda by r), Ridge-8-VM (label-free variance matching), EEGNet-8-reg.
    Anchors are post-processing, so no model is retrained.
  * Each session is split in time:
      calibration      t <  38       (5 min, unlabeled; already used by the real-time features)
      anchor zone      38 <= t < 442 (5-59 min): anchors may only come from here
      evaluation       t >= 442      (59-118 min): every condition is scored on exactly these windows
    So anchors are never scored, and the calibration is causal (all anchors precede the scored windows).
  * Anchor schemes (per session):
      k = 0               : base output unchanged
      k = 1, 2, 5         : evenly spaced in the anchor zone, label = PERCLOS of that window
      pair                : the windows with the lowest and highest PERCLOS in the anchor zone
                            ("the user marks their most alert and most tired moment of the first hour")
  * Calibration from anchors (x = base output, y = anchor label):
      offset : y_hat = x + mean(y - x)                     (location only; any k >= 1)
      affine : y_hat = a + b x, b shrunk towards b0 = 1:  (k >= 2)
               b = (Sxy + tau s^2 b0) / (Sxx + tau s^2),  a = mean(y) - b mean(x)
               Sxx, Sxy centred sums over the anchors; s^2 = variance of the user's own (unlabeled)
               output in the anchor zone; tau = 1 (the prior counts as one anchor one SD away). b >= 0.
    Because the output is in PERCLOS units, the affine map is equivalent to per-user class thresholds
    (0.35 - a) / b and (0.70 - a) / b on the base output.
  * Noise robustness: anchor labels + N(0, sigma^2), sigma in {0.05, 0.10, 0.20}, clipped to [0, 1],
    20 random draws, scores averaged over draws.
  * References on the same evaluation windows: offline Ridge-8 / Ridge-8-VM (no anchors), and an
    oracle affine map fitted on the evaluation windows themselves (best possible linear recalibration).
"""
import zlib

import numpy as np
import pandas as pd

from .constants import CALIB_WINDOWS, N_WIN
from .data import load_meta, to_class
from .metrics import per_subject

ZONE = (CALIB_WINDOWS, N_WIN // 2)          # anchors come from 38 <= t < 442
EVAL_START = N_WIN // 2                      # score t >= 442 (second half of every session)
SCHEMES = ['0', '1', '2', '5', 'pair']
NOISE = (0.0, 0.05, 0.10, 0.20)
N_DRAWS = 20
TAU, B0 = 1.0, 1.0
BASES = [('realtime', 'Ridge-8'), ('realtime', 'Ridge-8-VM'), ('realtime', 'EEGNet-8-reg')]
REFS = [('offline', 'Ridge-8'), ('offline', 'Ridge-8-VM')]


def anchor_windows(scheme, t_zone, y_zone):
    """Indices into the zone arrays."""
    if scheme == 'pair':
        return np.array([np.argmin(y_zone), np.argmax(y_zone)])
    k = int(scheme)
    if k == 0:
        return np.array([], int)
    n = len(t_zone)
    return np.array([int((i + 0.5) * n / k) for i in range(k)])


def fit_map(x, y, s2, method):
    """Return (a, b) so that y_hat = a + b * x."""
    if method == 'offset' or len(x) < 2:
        return float(np.mean(y - x)), 1.0
    xc, yc = x - x.mean(), y - y.mean()
    b = (np.sum(xc * yc) + TAU * s2 * B0) / (np.sum(xc * xc) + TAU * s2)
    b = max(b, 0.0)
    return float(y.mean() - b * x.mean()), float(b)


def calibrate(out, meta, scheme, method, noise=0.0, rng=None):
    """Calibrated copy of a regression output (only evaluation windows are meaningful)."""
    res = np.array(out, float, copy=True)
    t, y = meta['t'], meta['perclos'].astype(float)
    for sess in np.unique(meta['session']):
        m = np.where(meta['session'] == sess)[0]
        z = m[(t[m] >= ZONE[0]) & (t[m] < ZONE[1])]
        idx = z[anchor_windows(scheme, t[z], y[z])]
        if len(idx) == 0:
            continue
        ya = y[idx]
        if noise:
            ya = np.clip(ya + rng.normal(0, noise, len(ya)), 0, 1)
        a, b = fit_map(out[idx], ya, float(np.var(out[z])), method)
        res[m] = a + b * out[m]
    return res


def oracle(out, meta, mask):
    """Per-session least-squares affine map fitted on the evaluation windows (upper bound)."""
    res = np.array(out, float, copy=True)
    for sess in np.unique(meta['session']):
        m = np.where((meta['session'] == sess) & mask)[0]
        b, a = np.polyfit(out[m], meta['perclos'][m], 1)
        res[meta['session'] == sess] = a + b * out[meta['session'] == sess]
    return res


def _score(yhat, meta, mask):
    sc = per_subject(to_class(yhat), meta['label'], meta['subject'], mask, yhat, meta['perclos'])
    return sc


def run_anchors(runs, meta=None):
    """runs[(mode, model)] = raw output array. Returns long DataFrame:
    base, scheme, method, noise, subject, metrics..."""
    meta = meta if meta is not None else load_meta()
    mask = meta['t'] >= EVAL_START
    y = meta['perclos']
    rows = []

    def add(base, scheme, method, noise, sc):
        for s, v in sc.items():
            # skill relative to predicting the training mean (leave-one-subject-out) on the same windows
            rows.append(dict(base=base, scheme=scheme, method=method, noise=noise, subject=s, **v))

    for mode, n in BASES + REFS:
        if (mode, n) not in runs:
            continue
        out = runs[(mode, n)]
        base = n if mode == 'realtime' else f'{n} (offline)'
        add(base, '0', 'none', 0.0, _score(out, meta, mask))
        if mode == 'offline':
            continue
        add(base, 'oracle', 'affine', 0.0, _score(oracle(out, meta, mask), meta, mask))
        for scheme in SCHEMES[1:]:
            for method in (['offset'] if scheme == '1' else ['offset', 'affine']):
                for noise in NOISE:
                    if noise == 0:
                        add(base, scheme, method, 0.0, _score(calibrate(out, meta, scheme, method), meta, mask))
                        continue
                    rng = np.random.default_rng(zlib.crc32(f"{base}|{scheme}|{method}|{noise}".encode()))
                    draws = [_score(calibrate(out, meta, scheme, method, noise, rng), meta, mask)
                             for _ in range(N_DRAWS)]
                    avg = {s: {k: float(np.mean([d[s][k] for d in draws])) for k in draws[0][s]}
                           for s in draws[0]}
                    add(base, scheme, method, noise, avg)
    df = pd.DataFrame(rows)
    # RMSE skill vs. predicting the training mean on the evaluation windows
    from .splits import outer_splits
    base_rmse = {}
    for s, tr, te in outer_splits(meta['subject']):
        te = te[mask[te]]
        base_rmse[s] = float(np.sqrt(np.mean((y[te] - y[tr].mean()) ** 2)))
    df['mean_rmse'] = df.subject.map(base_rmse)
    df['skill'] = 1 - df.rmse / df.mean_rmse
    return df


PRIMARY = {'1': 'offset', '2': 'affine', '5': 'affine', 'pair': 'affine', 'oracle': 'affine', '0': 'none'}
TEST_METRICS = ['ccc', 'rmse', 'macroF1', 'balAcc']


def primary(df):
    """Rows of the primary method per scheme (offset for 1 anchor, affine for >= 2)."""
    return df[df.method == df.scheme.map(PRIMARY)]


def anchor_tests(df):
    """Per base: each anchor scheme (noise-free, primary method) vs. 0 anchors.
    Wilcoxon over subjects, Holm across the schemes within base x metric."""
    from .metrics import holm, paired_wilcoxon
    d = primary(df[df.noise == 0])
    rows = []
    # (anchored base, reference base at 0 anchors): own 0 anchors, and Ridge-8 vs. label-free variance matching
    pairs = [(b, b) for b in d.base.unique() if '(offline)' not in b] + [('Ridge-8', 'Ridge-8-VM')]
    for base, refb in pairs:
        ref = d[(d.base == refb) & (d.scheme == '0')].set_index('subject')
        for m in TEST_METRICS:
            block = []
            for sch in ['1', '2', '5', 'pair']:
                b = d[(d.base == base) & (d.scheme == sch)].set_index('subject')
                if b.empty:
                    continue
                k = ref.index.intersection(b.index)
                xa, xb = ref.loc[k, m].values, b.loc[k, m].values
                diff = xb - xa
                better = (diff < 0) if m == 'rmse' else (diff > 0)
                block.append(dict(base=base, ref=refb, scheme=sch, metric=m, mean_0=xa.mean(), mean_k=xb.mean(),
                                  k_better=int(better.sum()), zero_better=int(((~better) & (diff != 0)).sum()),
                                  p=paired_wilcoxon(xa, xb)))
            for r, ph in zip(block, holm([r['p'] for r in block])):
                r['p_holm'] = ph
            rows += block
    return pd.DataFrame(rows)


def anchor_report(runs, meta, out_dir):
    df = run_anchors(runs, meta)
    df.to_csv(out_dir / 'anchors.csv', index=False)
    T = anchor_tests(df)
    T.to_csv(out_dir / 'anchor_tests.csv', index=False)
    cols = ['r', 'ccc', 'rmse', 'sdratio', 'bias', 'macroF1', 'balAcc']
    g = df[df.noise == 0].groupby(['base', 'scheme', 'method'], sort=False)[cols].mean()
    lines = [f'# Anchor calibration (P1-5), {out_dir.name}', '',
             'Evaluation windows: second half of every session (t >= 442); anchors only from 38 <= t < 442. '
             f'Training-mean RMSE on these windows: {df.groupby("subject").mean_rmse.first().mean():.3f}. '
             'Mean over 21 subjects. offset = location only; affine = location + scale (slope shrunk to 1).', '',
             '| base | anchors | method | ' + ' | '.join(cols) + ' |', '|---|---|---|' + '---|' * len(cols)]
    for (b, s, m), v in g.iterrows():
        lines.append(f'| {b} | {s} | {m} | ' + ' | '.join(f'{v[c]:.3f}' for c in cols) + ' |')
    lines += ['', '## Noisy anchors (label + N(0, sigma^2), 20 draws; primary method)', '',
              '| base | anchors | metric | ' + ' | '.join(f'sigma={x:g}' for x in NOISE) + ' |',
              '|---|---|---|' + '---|' * len(NOISE)]
    p = primary(df)
    for b in p.base.unique():
        for s in ['1', '2', '5', 'pair']:
            for m in ['ccc', 'rmse', 'macroF1']:
                q = p[(p.base == b) & (p.scheme == s)]
                if q.empty:
                    continue
                vals = [q[q.noise == x][m].mean() for x in NOISE]
                lines.append(f'| {b} | {s} | {m} | ' + ' | '.join(f'{v:.3f}' for v in vals) + ' |')
    lines += ['', '## Tests vs. a 0-anchor reference (Wilcoxon, Holm across schemes within base x reference x metric)', '',
              '| base | reference (0 anchors) | anchors | metric | reference | with anchors | anchors better / worse | p | p (Holm) |',
              '|---|---|---|---|---|---|---|---|---|']
    for _, r in T.iterrows():
        lines.append(f'| {r.base} | {r.ref} | {r.scheme} | {r.metric} | {r.mean_0:.3f} | {r.mean_k:.3f} | '
                     f'{r.k_better} / {r.zero_better} | {r.p:.2g} | {r.p_holm:.2g} |')
    (out_dir / 'anchors.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'anchors -> {out_dir / "anchors.md"}')
    return df, T
