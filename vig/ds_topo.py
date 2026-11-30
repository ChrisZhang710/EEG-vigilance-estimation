"""
P6-3: descriptive 61-electrode topography of sleep deprivation on OpenNeuro ds004902 (71 people, 5-min eyes-open rest
after normal sleep (NS, ses-1) and after 24-30 h awake (SD, ses-2)). No prediction model: only the direction of the
change at the frontal and posterior electrodes.

  python run_all.py dstopo --date 2026-11-23     -> runs/<date>/ds004902_topo.csv, report/figures/ds_topo.pdf

Decided before looking (implementation of TODO P6-3):
  * average reference over the EEG channels (FCz, the recording reference, is added back as a zero channel first);
    recordings at 5000 Hz resampled to 500 Hz; the first 37 windows of 8 s of each recording (as the external
    validation); recordings with < 19 windows exclude the person.
  * per window and electrode: DE of theta / alpha / beta / gamma (vig.deploy.window_de);
  * per person: delta = (mean SD - mean NS) / SD over the NS windows, per electrode and band;
  * summary over people: median delta, share of people with delta > 0, two-sided Wilcoxon p (uncorrected,
    descriptive; the number of electrodes significant after Holm is also given).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

from .constants import BANDS
from .deploy import WIN_S, window_de
from .external_ds004902 import DS, FS, MAX_WIN, MIN_WIN, read_set
from .metrics import holm

FRONTAL = ('FP1', 'FP2', 'AF3', 'AF4', 'AF7', 'AF8', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'FZ')
POSTERIOR = ('P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'PZ', 'PO3', 'PO4', 'PO7', 'PO8', 'POZ', 'O1', 'O2', 'OZ')


def session_de(path):
    data, labels, fs = read_set(path)
    if fs != FS:
        data = signal.resample_poly(data, int(FS), int(fs), axis=0)
        fs = FS
    up = [l.upper() for l in labels]
    if 'FCZ' not in up:                                   # the reference channel is not stored: add it back as zero
        data = np.c_[data, np.zeros(len(data))]
        labels = list(labels) + ['FCz']
        up.append('FCZ')
    keep = [i for i, l in enumerate(up) if l not in ('HEOG', 'VEOG', 'EOG', 'ECG')]
    x = data[:, keep]
    x = x - x.mean(1, keepdims=True)                     # average reference
    n = int(round(WIN_S * fs))
    k = min(len(x) // n, MAX_WIN)
    return np.stack([window_de(x[i * n:(i + 1) * n], fs) for i in range(k)]), [labels[i] for i in keep]


def run(out_dir, root=DS):
    out_dir = Path(out_dir)
    deltas, names = [], None
    for sub in sorted(p.name for p in Path(root).glob('sub-*')):
        pair = []
        for ses in ('ses-1', 'ses-2'):
            f = Path(root) / sub / ses / 'eeg' / f'{sub}_{ses}_task-eyesopen_eeg.set'
            pair.append(session_de(f) if f.exists() else None)
        if any(p is None or len(p[0]) < MIN_WIN for p in pair):
            continue
        (ns, ln), (sd, ls) = pair
        common = [c for c in ln if c in ls]
        ns = ns[:, [ln.index(c) for c in common]]; sd = sd[:, [ls.index(c) for c in common]]
        if names is None:
            names = common
        if common != names:
            ix = [common.index(c) for c in names if c in common]
            if len(ix) != len(names):
                continue
            ns, sd = ns[:, ix], sd[:, ix]
        deltas.append((sd.mean(0) - ns.mean(0)) / (ns.std(0) + 1e-6))            # [C, 4]
        print(f'{sub}: NS {len(ns)} / SD {len(sd)} windows', flush=True)
    D = np.stack(deltas)                                                           # [people, C, 4]
    rows = []
    for j, c in enumerate(names):
        for b, band in enumerate(BANDS):
            v = D[:, j, b]
            rows.append(dict(electrode=c, band=band, median_delta=float(np.median(v)), mean_delta=float(v.mean()),
                             frac_pos=float((v > 0).mean()), p=float(stats.wilcoxon(v).pvalue), n=len(v)))
    T = pd.DataFrame(rows)
    T['p_holm_band'] = np.nan
    for band, g in T.groupby('band'):
        T.loc[g.index, 'p_holm_band'] = holm(g.p.to_numpy())
    T.to_csv(out_dir / 'ds004902_topo.csv', index=False)
    np.save(out_dir / 'ds004902_topo_deltas.npy', D)
    return T


def summary(T):
    out = {}
    for band in BANDS:
        g = T[T.band == band]
        up = g.electrode.str.upper()
        for reg, ch in (('frontal', FRONTAL), ('posterior', POSTERIOR)):
            r = g[up.isin(ch)]
            out[f'{band}@{reg}@median'] = float(r.median_delta.median())
            out[f'{band}@{reg}@pos'] = float(r.frac_pos.mean())
        out[f'{band}@nsig'] = int((g.p_holm_band < 0.05).sum())
        out[f'{band}@n'] = int(len(g))
    return out


def fig_topo(plt, T, path):
    import mne
    names = list(dict.fromkeys(T.electrode))
    mont = mne.channels.make_standard_montage('standard_1005')
    lut = {n.upper(): n for n in mont.ch_names}
    use = [n for n in names if n.upper() in lut]
    info = mne.create_info([lut[n.upper()] for n in use], 500.0, 'eeg')
    info.set_montage(mont)
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.6))
    vmax = float(np.nanmax(np.abs(T.median_delta))) or 1.0
    for ax, band in zip(axes, BANDS):
        g = T[T.band == band].set_index('electrode')
        v = np.array([g.loc[n, 'median_delta'] for n in use])
        sig = np.array([g.loc[n, 'p_holm_band'] < 0.05 for n in use])
        im, _ = mne.viz.plot_topomap(v, info, axes=ax, show=False, cmap='RdBu_r', vlim=(-vmax, vmax), contours=0,
                                     mask=sig, mask_params=dict(markersize=3, markerfacecolor='k'))
        ax.set_title(band, fontsize=9)
    cb = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02)
    cb.set_label('median $\\Delta$ (SD - NS, NS SDs)', fontsize=7)
    fig.savefig(path, bbox_inches='tight'); plt.close(fig)
