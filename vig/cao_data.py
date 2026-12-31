"""
P6-2: Cao et al. 2019 as a second training / test set (the full protocol inside Cao, not the transfer of the deployed
model). This module builds the caches; vig/cao_bench.py runs the experiments.

  python run_all.py caoprep            # data/external/cao2019/data/*.set -> data/cao_cache/

Plan fixed 2026-11-26 before running (TODO P6-2); implementation details decided here, also before any result:
  * reference: as released (A1 / A2 mastoids), like the Unicorn; channels T3 / T4 / T5 / T6 renamed T7 / T8 / P7 / P8;
    derived: POZ = (PZ + OZ) / 2, PO4 = (P4 + O2) / 2, P2 = (PZ + P4) / 2 (as in the external validation),
    PO7 = (P7 + O1) / 2, PO8 = (P8 + O2) / 2 (Unicorn default positions).
  * labels per 8-s window (external-validation definitions): local RT = median RT of the trials with onset within
    +-45 s of the window centre; regression target log(local RT) (NaN without a completed trial); RT0 = median RT of
    the first 10 min; 3 classes: awake = local RT <= 1.5 RT0 and no miss, drowsy = local RT >= 2.5 RT0 or a miss,
    tired = otherwise; no trial in the window -> not scored; alarm events: drowsy (> 2.5 RT0 or a miss), merged as P1-7.
  * DE per window (Hann, FFT band power, theta / alpha / beta / gamma), exactly as the SEED-VIG real-time features;
    offline features = the same DE smoothed by a centred 5-window moving average (40 s) per session.
  * raw EEG for the networks: 1-40 Hz 4th-order Butterworth band-pass, zero-phase (offline) or causal (real time),
    resampled 500 -> 128 Hz, 8-s windows (float16 on disk); CBraMod probe: 0.3-75 Hz band-pass + 50 Hz notch,
    zero-phase / causal, 200 Hz, units of 100 uV, frozen-encoder embedding per channel (mean over patches).
  * band log powers per window for the eye / muscle checks: 1-4, 14-31, 31-40, 40-50 Hz (no normalisation).
The release was cleaned with whole-recording artefact removal (AAR) and a 1-50 Hz FIR filter, so the "real time"
condition is not fully causal here; this is a limitation of the pre-processed release.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import BANDS, DATA

ROOT_DATA = DATA / 'external' / 'cao2019' / 'data'
CACHE = Path(os.environ.get('VIG_CAO_CACHE') or DATA / 'cao_cache')   # P7-5: raw release -> data/cao_cache_raw
FS, WIN_S, CALIB = 500, 8, 38
ALIAS = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}
CH30 = ['FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'FT7', 'FC3', 'FCZ', 'FC4', 'FT8', 'T7', 'C3', 'CZ', 'C4', 'T8',
        'TP7', 'CP3', 'CPZ', 'CP4', 'TP8', 'P7', 'P3', 'PZ', 'P4', 'P8', 'O1', 'OZ', 'O2']
DERIVED = {'POZ': ('PZ', 'OZ'), 'PO4': ('P4', 'O2'), 'P2': ('PZ', 'P4'), 'PO7': ('P7', 'O1'), 'PO8': ('P8', 'O2')}
ALL = CH30 + list(DERIVED)                                     # 35 channels in the DE / power caches
RAW = CH30 + ['POZ', 'PO4', 'P2']                              # 33 channels in the raw / embedding caches (ours8 + all30)
POW_BANDS = {'d1_4': (1, 4), 'b14_31': (14, 31), 'g31_40': (31, 40), 'g40_50': (40, 50)}
HALF, BASE_MIN, AWAKE, DROWSY = 45.0, 10.0, 1.5, 2.5


DUPLICATE = 's04_051130m'                                      # the release has a copy of s05_051120m under this name (same samples and events; see its header)


def files(root=ROOT_DATA):
    return sorted(p for p in Path(root).rglob('*.set') if p.is_file() and p.stem != DUPLICATE)


def montage_data(data, labels):
    up = [ALIAS.get(l.upper(), l.upper()) for l in labels]
    X = np.stack([data[:, up.index(c)] for c in CH30], 1)
    D = np.stack([0.5 * (X[:, CH30.index(a)] + X[:, CH30.index(b)]) for a, b in DERIVED.values()], 1)
    return np.concatenate([X, D], 1)                           # [T, 35] in ALL order


def window_labels(T, n_win):
    from .external_cao2019 import labels
    lrt, miss = labels(T, n_win)
    base = T[(T.onset_s < BASE_MIN * 60) & T.rt_s.notna()].rt_s
    rt0 = float(base.median()) if len(base) else np.nan
    has = np.isfinite(lrt) | miss
    lab = np.full(n_win, -1, int)
    drowsy = (lrt >= DROWSY * rt0) | miss
    awake = (lrt <= AWAKE * rt0) & ~miss
    lab[has & awake] = 0
    lab[has & ~awake & ~drowsy] = 1
    lab[has & drowsy] = 2
    ev = ((lrt > DROWSY * rt0) | miss)
    return np.log(lrt), lab, ev, rt0, miss


def de_windows(x, fs=FS):
    n = WIN_S * fs
    k = len(x) // n
    W = x[:k * n].reshape(k, n, -1)
    W = (W - W.mean(1, keepdims=True)) * np.hanning(n)[None, :, None]
    psd = np.abs(np.fft.rfft(W, axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    de = np.stack([0.5 * np.log(2 * np.pi * np.e * psd[:, (f >= lo) & (f < hi)].mean(1) + 1e-12)
                   for lo, hi in BANDS.values()], -1)                       # [k, C, 4]
    pw = np.stack([np.log(psd[:, (f >= lo) & (f < hi)].mean(1) + 1e-12) for lo, hi in POW_BANDS.values()], -1)
    return de.astype(np.float32), pw.astype(np.float32)


def smooth(F, w=5):
    """Centred moving average over windows (offline features)."""
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(F, size=w, axis=0, mode='nearest')


def raw_windows(x, k, causal, fs=FS):
    from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt
    sos = butter(4, [1, 40], btype='band', fs=fs, output='sos')
    y = (sosfilt if causal else sosfiltfilt)(sos, x[:k * WIN_S * fs], axis=0)
    y = resample_poly(y, 32, 125, axis=0)                                    # 500 -> 128 Hz
    return y.reshape(k, WIN_S * 128, -1).transpose(0, 2, 1).astype(np.float16)


def raw200_windows(x, k, causal, fs=FS):
    from scipy.signal import butter, iirnotch, resample_poly, sosfilt, sosfiltfilt, tf2sos
    sos = np.vstack([butter(4, [0.3, 75], btype='band', fs=fs, output='sos'), tf2sos(*iirnotch(50, 30, fs=fs))])
    y = (sosfilt if causal else sosfiltfilt)(sos, x[:k * WIN_S * fs], axis=0)
    y = resample_poly(y, 2, 5, axis=0) / 100.0                              # 500 -> 200 Hz, units of 100 uV
    return y.reshape(k, WIN_S * 200, -1).transpose(0, 2, 1).astype(np.float32)


def embed_cbramod(X, net, torch, bs=128):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs]).cuda()
            b, c, t = x.shape
            out.append(net.backbone(x.view(b, c, t // 200, 200)).mean(2).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def prepare(root=ROOT_DATA, cache=CACHE, embed=True, limit=None):
    import torch
    from .external_cao2019 import _events, trials
    from .external_ds004902 import read_set
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    fl = files(root)[:limit]
    net = None
    if embed:
        from .cbramod import CBraModNet
        torch.backends.cudnn.benchmark = True
        net = CBraModNet(1).cuda().eval()
    rows, parts = [], {k: [] for k in ('de', 'pow', 'logrt', 'label', 'event', 'miss')}
    k_tot = 0
    for si, f in enumerate(fl):
        data, labels, fs = read_set(f)
        assert fs == FS, (f, fs)
        x = montage_data(data, labels)
        typ, lat = _events(f)
        T = trials(typ, lat, fs)
        de, pw = de_windows(x)
        k = len(de)
        logrt, lab, ev, rt0, miss = window_labels(T, k)
        sub = int(f.stem.split('_')[0][1:])
        rows.append(dict(session=si, name=f.stem, subject=sub, n_win=k, start=k_tot, rt0=rt0, n_trials=len(T),
                         platform='motion' if f.stem.endswith('m') else 'static'))
        for key, v in (('de', de), ('pow', pw), ('logrt', logrt.astype(np.float32)), ('label', lab), ('event', ev),
                       ('miss', miss)):
            parts[key].append(v)
        xr = x[:, [ALL.index(c) for c in RAW]]
        for mode in ('offline', 'causal'):
            r = raw_windows(xr, k, mode == 'causal')
            np.save(cache / f'tmp_raw128_{mode}_{si:02d}.npy', r)
            if net is not None:
                e = embed_cbramod(raw200_windows(xr, k, mode == 'causal'), net, torch)
                np.save(cache / f'tmp_emb_{mode}_{si:02d}.npy', e)
        k_tot += k
        print(f'{si + 1}/{len(fl)} {f.stem}: {k} windows, {len(T)} trials, RT0 {rt0:.2f} s, '
              f'labelled {np.mean(lab >= 0):.0%}, drowsy {np.mean(lab == 2):.0%}', flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(cache / 'sessions.csv', index=False)
    sess = np.concatenate([np.full(r.n_win, r.session) for r in S.itertuples()])
    t = np.concatenate([np.arange(r.n_win) for r in S.itertuples()])
    subj = np.concatenate([np.full(r.n_win, r.subject) for r in S.itertuples()])
    np.savez(cache / 'meta.npz', session=sess, t=t, subject=subj, logrt=np.concatenate(parts['logrt']),
             label=np.concatenate(parts['label']), event=np.concatenate(parts['event']),
             miss=np.concatenate(parts['miss']))
    np.save(cache / 'de_causal.npy', np.concatenate(parts['de']))
    np.save(cache / 'de_offline.npy', np.concatenate([smooth(d) for d in parts['de']]))
    np.save(cache / 'pow.npy', np.concatenate(parts['pow']))
    for mode in ('offline', 'causal'):
        for kind in (('raw128', 'emb') if net is not None else ('raw128',)):
            tmp = [cache / f'tmp_{kind}_{mode}_{si:02d}.npy' for si in range(len(fl))]
            first = np.load(tmp[0])
            out = np.lib.format.open_memmap(cache / f'{kind}_{mode}.npy', mode='w+', dtype=first.dtype,
                                            shape=(k_tot,) + first.shape[1:])
            i = 0
            for pth in tmp:
                a_ = np.load(pth)                                # read fully (no memory map: Windows locks mapped files)
                out[i:i + len(a_)] = a_; i += len(a_)
                del a_
            out.flush(); del out, first
            for pth in tmp:
                pth.unlink()
    (cache / 'info.json').write_text(json.dumps(dict(channels_de=ALL, channels_raw=RAW, pow_bands=POW_BANDS,
                                                     windows=int(k_tot), sessions=len(fl)), indent=1))
    return S


# ----------------------------------------------------------------------------- loading
def load_meta(cache=CACHE):
    z = np.load(Path(cache) / 'meta.npz')
    m = {k: z[k] for k in z.files}
    m['perclos'] = m['logrt'].astype(np.float64)          # the shared protocol code calls the regression target 'perclos'
    return m
