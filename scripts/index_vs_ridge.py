"""
Fixed spectral index against the ridge model and its scale corrections, real time, both datasets (added 2026-12-22,
post hoc). Reads the saved predictions only; seconds on a CPU.

    python scripts/index_vs_ridge.py            (from the project root)

Writes runs/2026-12-22/index_vs_ridge.csv: per run the subject means of r, CCC, RMSE, SD ratio and (SEED-VIG) the
three-class scores of the output thresholded at 0.35 / 0.70, with the unadjusted paired Wilcoxon p of the index against
that run.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vig.data import load_meta                              # noqa: E402
from vig.metrics import ccc, macro_f1, pearson                      # noqa: E402

RUNS = ROOT / 'runs' / '2026-11-23'


def classes(true, pred):
    a, b = np.digitize(true, [.35, .70]), np.digitize(pred, [.35, .70])
    return macro_f1(b, a), float(np.mean([np.mean(b[a == c] == c) for c in np.unique(a)]))


def subjects(folder, meta, seed):
    z = np.load(folder / 'predictions.npz')
    o, y, s = z['out'].astype(float).ravel(), meta['perclos'].astype(float), meta['subject']
    mask = z['mask'] if 'mask' in z.files else meta['t'] >= 38
    rows = []
    for q in np.unique(s[mask]):
        m = mask & (s == q)
        r = dict(subject=int(q), r=pearson(o[m], y[m]), ccc=ccc(o[m], y[m]),
                 rmse=float(np.sqrt(np.mean((o[m] - y[m]) ** 2))), sdratio=float(o[m].std() / y[m].std()))
        if seed:
            r['macro_f1'], r['bal_acc'] = classes(y[m], o[m])
        rows.append(r)
    return pd.DataFrame(rows).set_index('subject')


def main():
    from vig.cao_data import load_meta as cao_meta
    sets = [('seedvig', load_meta(), RUNS, 'Index-8',
             ['Ridge-8', 'Ridge-8-VM', 'Ridge-8-VMn', 'Ridge-8-selRMSE', 'Ridge-8-selCCC']),
            ('cao2019', cao_meta(), RUNS / 'cao', 'Index-ours8', ['Ridge-ours8', 'Ridge-ours8-VM', 'Ridge-ours8-VMn'])]
    out = []
    for name, meta, d, idx, others in sets:
        I = subjects(d / f'realtime__{idx}', meta, name == 'seedvig')
        out.append(dict(dataset=name, run=idx, **I.mean()))
        for n in others:
            R = subjects(d / f'realtime__{n}', meta, name == 'seedvig')
            row = dict(dataset=name, run=n, **R.mean())
            for k in I.columns:
                row['p_index_' + k] = float(wilcoxon(I[k] - R[k]).pvalue)
            out.append(row)
    T = pd.DataFrame(out)
    dst = ROOT / 'runs' / '2026-12-22'
    dst.mkdir(parents=True, exist_ok=True)
    T.to_csv(dst / 'index_vs_ridge.csv', index=False)
    pd.set_option('display.width', 220, 'display.max_columns', 30)
    print(T.round(4).to_string())


if __name__ == '__main__':
    main()
