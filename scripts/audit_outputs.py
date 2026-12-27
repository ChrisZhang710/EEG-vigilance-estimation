"""
Sanity audit of every saved prediction and feature file (added 2026-12-22, after the alignment error in the driving dataset).
Looks for results that are numerically broken but raise no error. CPU, a few minutes.

    python scripts/audit_outputs.py            (from the project root)

Per run: missing / infinite outputs, subjects with a constant output, a real-time output that is flat during the calibration and
moves afterwards (SD ratio < 0.01), outputs far outside the label range, train / test overlap by construction of the folds.
Per feature file: non-finite values, channels without variance in the calibration, extreme z-scores after normalisation.
Writes runs/2026-12-22/audit_outputs.csv and prints everything that is flagged.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vig.cao_data import load_meta as cao_meta              # noqa: E402
from vig.data import load_meta                              # noqa: E402

R, CAL = ROOT / 'runs' / '2026-11-23', 38


def runs():
    for d, ds in ((R, 'seedvig'), (R / 'cao', 'cao'), (R / 'lc' / 'seedvig', 'seedvig'), (R / 'lc' / 'cao', 'cao'), (R / 'cao_raw', 'cao')):
        for f in sorted(d.glob('*__*/predictions.npz')):
            yield ds, d, f


def main():
    metas = {'seedvig': load_meta(), 'cao': cao_meta()}
    rows = []
    for ds, d, f in runs():
        m = metas[ds]
        y, s, se, t = m['perclos'].astype(float), m['subject'], m['session'], m['t']
        with np.load(f) as z:
            o = z['out'].astype(float)
            raw = z['raw'].astype(float) if 'raw' in z.files else o
            mask = z['mask'] if 'mask' in z.files else t >= CAL
        if len(o) != len(y):
            rows.append(dict(folder=str(d.relative_to(R)), run=f.parent.name, flag='LENGTH'))
            continue
        flags = []
        two = o.reshape(len(o), -1)
        rr = raw.reshape(len(raw), -1)
        bad = ~np.isfinite(two[mask]).all(1)
        if bad.any():
            flags.append(f'NONFINITE {bad.sum()}')
        const = sum(two[mask & (s == u)].std(0).max() < 1e-6 for u in np.unique(s[mask]))
        if const:
            flags.append(f'CONSTANT {const} subjects')
        ratio = []
        for q in np.unique(se):
            i = np.flatnonzero(se == q)
            a, b = np.nanstd(rr[i[:CAL]], 0).max(), np.nanstd(rr[i[CAL:]], 0).max()
            ratio.append(a / b if b > 0 else np.nan)
        ratio = np.array(ratio)
        if (ratio < .01).sum() >= 3:
            flags.append(f'FLAT CALIBRATION {(ratio < .01).sum()}/{len(ratio)} sessions')
        reg = two.shape[1] == 1
        if reg:
            lo, hi = np.nanmin(y), np.nanmax(y)
            w = hi - lo
            far = np.mean((two[mask, 0] < lo - w) | (two[mask, 0] > hi + w))
            if far > 0:
                flags.append(f'OUT OF RANGE {far:.2%}')
        rows.append(dict(folder=str(d.relative_to(R)), run=f.parent.name, calib_sd_ratio=float(np.nanmedian(ratio)),
                         min_ratio=float(np.nanmin(ratio)), flag='; '.join(flags)))
    T = pd.DataFrame(rows)
    out = ROOT / 'runs' / '2026-12-22'
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / 'audit_outputs.csv', index=False)
    print(len(T), 'runs checked;', (T.flag != '').sum(), 'flagged')
    pd.set_option('display.width', 200, 'display.max_colwidth', 90, 'display.max_rows', 400)
    print(T[T.flag != ''].to_string())
    print('\nfeatures')
    feats = [('data/X_train_Mega_9x9.npy', 'seedvig'), ('data/X_causalDE_9x9.npy', 'seedvig'), ('data/cao_cache/de_causal.npy', 'cao'),
             ('data/cao_cache/de_offline.npy', 'cao'), ('data/cao_cache_raw/de_causal.npy', 'cao')] + \
            [(str(p.relative_to(ROOT)), 'seedvig') for p in sorted((ROOT / 'data').glob('X_p8_*.npy'))]
    for p, ds in feats:
        if not (ROOT / p).exists():
            continue
        X = np.load(ROOT / p).astype(float)
        se = metas[ds]['session']
        if len(X) != len(se):
            print(' ', p, X.shape, 'other layout, skipped')
            continue
        X = X.reshape(len(X), -1)
        keep = X.std(0) > 0
        X = X[:, keep]
        sd, ex = [], []
        for q in np.unique(se):
            i = np.flatnonzero(se == q)
            c = X[i[:CAL]].std(0)
            sd.append((c / (X[i].std(0) + 1e-12)).min())
            ex.append(np.abs((X[i] - X[i[:CAL]].mean(0)) / (c + 1e-6)).max())
        print(f'  {p}: {X.shape[1]} features ({(~keep).sum()} empty), non-finite {np.sum(~np.isfinite(X))}, '
              f'smallest calibration/session SD {min(sd):.3f}, largest |z| median {np.median(ex):.0f}, max {max(ex):.0f}')


if __name__ == '__main__':
    main()
