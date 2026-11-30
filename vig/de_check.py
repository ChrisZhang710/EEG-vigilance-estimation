"""
P2: how close is our per-window (causal) DE to the official SEED-VIG features?  (python run_all.py decheck)

For every session, channel and band (theta..gamma) the Pearson r over the 885 windows is computed
between a candidate feature and the official de_movingAve (per-window DE smoothed with a moving average)
or de_LDS (smoothed with a linear dynamical system over the whole session).  The median over
23 x 17 x 4 series is reported.
Candidates (all use only the samples of each 8-s window, i.e. are available in real time):
  hann8     current pipeline: one Hann-windowed FFT over the 8-s window, mean band power -> DE
  rect8     the same with a rectangular window
  stft1s    8 non-overlapping 1-s Hann segments, band power averaged, then DE   (SEED-style STFT)
  stft1s_logmean  DE per 1-s segment, then averaged
each optionally followed by a causal EMA (alpha in ALPHAS) - the only real-time stand-in for LDS.
A centred moving average (non-causal, width 5) is included only as a sanity check against de_movingAve.
"""
import numpy as np
import pandas as pd

from .constants import BANDS, N_WIN
from .metrics import causal_ema

ALPHAS = (0.0, 0.5, 0.8, 0.9, 0.95)
FS, WIN = 200, 8


def _bandpow(seg, fs, window):
    w = np.hanning(seg.shape[1]) if window == 'hann' else np.ones(seg.shape[1])
    x = (seg - seg.mean(1, keepdims=True)) * w[None, :, None]
    psd = np.abs(np.fft.rfft(x, axis=1)) ** 2
    f = np.fft.rfftfreq(seg.shape[1], 1 / fs)
    return np.stack([psd[:, (f >= lo) & (f < hi)].mean(1) for lo, hi in BANDS.values()], -1)   # [n, C, 4]


def de_variants(data):
    x = data[:N_WIN * WIN * FS].reshape(N_WIN, WIN * FS, -1)
    de = lambda p: 0.5 * np.log(2 * np.pi * np.e * p + 1e-12)
    out = {'hann8': de(_bandpow(x, FS, 'hann')), 'rect8': de(_bandpow(x, FS, 'rect'))}
    sub = x.reshape(N_WIN * WIN, FS, -1)                          # 1-s segments
    p1 = _bandpow(sub, FS, 'hann').reshape(N_WIN, WIN, -1, 4)
    out['stft1s'] = de(p1.mean(1))
    out['stft1s_logmean'] = de(p1).mean(1)
    return out                                                      # each [885, C, 4]


def _corr(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-30)


def de_check(out_dir, root=None):
    from .prepare import _loadmat, find_dataset, read_raw
    raw_dir, _, de_dir = find_dataset(root)
    names = sorted(p.name for p in de_dir.glob('*.mat'))
    rows = []
    for n in names:
        data, fs = read_raw(raw_dir / n)
        assert fs == FS
        off = _loadmat(de_dir / n)
        ref = {k: off[k].transpose(1, 0, 2)[:, :, 1:5] for k in ('de_movingAve', 'de_LDS')}   # [885, 17, 4]
        cand = de_variants(data)
        sess = np.zeros(N_WIN, int)
        for v, E in cand.items():
            for a in ALPHAS:
                S = causal_ema(E.reshape(N_WIN, -1), a, sess).reshape(E.shape)
                for k, R in ref.items():
                    r = _corr(S, R)
                    rows += [dict(session=n, variant=v, smoothing=f'causal EMA {a:g}' if a else 'none',
                                  target=k, channel=c, band=b, r=r[c, b]) for c in range(r.shape[0])
                             for b in range(r.shape[1])]
            ma = np.apply_along_axis(lambda s: np.convolve(s, np.ones(5) / 5, mode='same'), 0, E)
            for k, R in ref.items():
                r = _corr(ma, R)
                rows += [dict(session=n, variant=v, smoothing='centred MA 5 (offline)', target=k, channel=c, band=b,
                              r=r[c, b]) for c in range(r.shape[0]) for b in range(r.shape[1])]
        print(f'  de_check {n}')
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'de_check.csv', index=False)
    g = df.groupby(['target', 'variant', 'smoothing'], sort=False).r.median().unstack(0)
    L = [f'# Per-window DE vs. official SEED-VIG features (P2), {out_dir.name}', '',
         'Median Pearson r over 23 sessions x 17 channels x 4 bands (theta..gamma), 885 windows each.', '',
         '| variant | smoothing | vs de_movingAve | vs de_LDS |', '|---|---|---|---|']
    for (v, s), r in g.iterrows():
        L.append(f'| {v} | {s} | {r["de_movingAve"]:.3f} | {r["de_LDS"]:.3f} |')
    band = df[(df.variant == 'hann8') & (df.smoothing == 'none')].groupby(['target', 'band']).r.median().unstack(0)
    L += ['', 'Current pipeline (hann8, no smoothing) by band:', '', '| band | vs de_movingAve | vs de_LDS |', '|---|---|---|']
    L += [f'| {list(BANDS)[b]} | {r["de_movingAve"]:.3f} | {r["de_LDS"]:.3f} |' for b, r in band.iterrows()]
    (out_dir / 'de_check.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'de_check -> {out_dir / "de_check.md"}')
    return df
