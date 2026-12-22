"""
Does 50-Hz mains interference enter the gamma band (31-50 Hz)? (added 2026-12-22, post hoc)

The per-window DE is computed without a notch filter and averages the power up to 49.9 Hz. Here the DE of the eight electrodes
is recomputed from the notch-filtered raw EEG (50 Hz, Q = 30, causal; data/raw_cache/raw200_causal.npy) with gamma up to 50
and up to 45 Hz, and Ridge-8 and the fixed index are run again under the full protocol.

    python scripts/line_noise_check.py            (from the project root; CPU, about 2 min)

Writes data/X_notch50.npy, data/X_notch45.npy and runs/2026-12-22/line_noise_check.csv.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vig.constants import ALL_CHANNELS, CALIB_WINDOWS, GREEDY8          # noqa: E402

DATA, OUT = ROOT / 'data', ROOT / 'runs' / '2026-12-22'
BANDS = [(4, 8), (8, 14), (14, 31), (31, 50), (31, 45)]


def make():
    Z = np.load(DATA / 'raw_cache' / 'raw200_causal.npy', mmap_mode='r')
    ix = [ALL_CHANNELS.index(c) for c in GREEDY8]
    f, w = np.fft.rfftfreq(Z.shape[-1], 1 / 200), np.hanning(Z.shape[-1])
    E = np.zeros((len(Z), len(ix), len(BANDS)))
    for i in range(0, len(Z), 295):
        x = np.asarray(Z[i:i + 295][:, ix], np.float64)
        p = np.abs(np.fft.rfft((x - x.mean(-1, keepdims=True)) * w)) ** 2
        for b, (lo, hi) in enumerate(BANDS):
            E[i:i + 295, :, b] = 0.5 * np.log(2 * np.pi * np.e * p[..., (f >= lo) & (f < hi)].mean(-1) + 1e-12)
    np.save(DATA / 'X_notch50.npy', E[..., :4].astype(np.float32))
    np.save(DATA / 'X_notch45.npy', E[..., [0, 1, 2, 4]].astype(np.float32))


def main():
    import pandas as pd
    from scipy import stats
    from vig.data import load_meta
    from vig.experiment import Exp, run
    m = load_meta()
    y, s, keep = m['perclos'], m['subject'], m['t'] >= CALIB_WINDOWS
    g = lambda o: np.array([np.corrcoef(o[(s == q) & keep], y[(s == q) & keep])[0, 1] for q in np.unique(s)])
    rows, base = [], {}
    for model, extra in (('linear', {}), ('index', {'weights': [1, 1, 0, -1]})):
        for feat in (None, 'X_notch50', 'X_notch45'):
            x = dict(extra, **({'feat': feat} if feat else {}))
            r = g(run(Exp(name=f'{model}__{feat or "original"}', model=model, task='reg', extra=x), OUT / 'line_noise',
                      log=lambda *a: None))
            base.setdefault(model, r)
            p = stats.wilcoxon(r - base[model]).pvalue if feat else np.nan
            rows.append(dict(model=model, features=feat or 'original', r=r.mean(), p_vs_original=p))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'line_noise_check.csv', index=False)


if __name__ == '__main__':
    if not (DATA / 'X_notch45.npy').exists():
        make()
    if '--features-only' not in sys.argv:
        main()
