"""
Numerical safety tests of the shared pipeline (added 2026-12-22). No data needed; a few seconds:

    python tests/test_pipeline.py            (from the project root)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vig.data import check_aligned, check_output, ea_whitener, normalize_raw_session, zscore_sessions   # noqa: E402
from vig.metrics import causal_ema                                                     # noqa: E402
from vig.prepare import raw_windows                                                    # noqa: E402
import vig.prepare as P                                                                # noqa: E402

rng = np.random.default_rng(0)
C = 38


def later_var(x):
    return np.linalg.eigvalsh(np.einsum('nct,ndt->cd', x[C:], x[C:]) / (len(x[C:]) * x.shape[2]))[-1]


def test_rank_deficient_alignment():
    """a channel that is the mean of two others, a dead channel, a bridged pair"""
    for make in (lambda x: x[:, 0] / 2 + x[:, 1] / 2, lambda x: 0 * x[:, 0], lambda x: x[:, 0]):
        x = rng.normal(size=(80, 8, 256)).astype(np.float32)
        x[:, 4] = make(x)
        x = x.astype(np.float16).astype(np.float32)               # rounding noise as in the caches
        for mode in ('ea', 'ea_inc'):
            assert later_var(normalize_raw_session(x, mode, C)) < 3, mode


def test_full_rank_unchanged():
    x = rng.normal(size=(60, 8, 256)).astype(np.float32)
    x0 = x - x.mean(axis=2, keepdims=True)
    R = np.einsum('nct,ndt->cd', x0[:C], x0[:C]) / (C * 256)
    w, V = np.linalg.eigh(R.astype(np.float64))
    old = ((V * (1.0 / np.sqrt(np.maximum(w, 1e-10)))) @ V.T).astype(np.float32)
    assert np.array_equal(old, ea_whitener(R))


def test_causal():
    """changing the future must not change the past"""
    t0 = 60
    x = rng.normal(size=(90, 8, 256)).astype(np.float32)
    y = x.copy(); y[t0:] = 50 * rng.normal(size=y[t0:].shape)
    for mode in ('zscore', 'ea', 'ea_inc'):
        a, b = (normalize_raw_session(v, mode, C) for v in (x, y))
        assert np.array_equal(a[:t0], b[:t0]), mode
    F = rng.normal(size=(90, 8, 4)); G = F.copy(); G[t0:] += 30
    s = np.zeros(90, int)
    assert np.array_equal(zscore_sessions(F, s, 'calib')[:t0], zscore_sessions(G, s, 'calib')[:t0])
    assert np.array_equal(causal_ema(F[:, 0, 0], .9, s)[:t0], causal_ema(G[:, 0, 0], .9, s)[:t0])


def test_raw_filter_lookahead():
    """real-time raw path: only the resampling filter looks ahead, by less than 0.1 s"""
    n = P.N_WIN * P.WIN_SEC * P.FS_RAW
    x = rng.normal(size=(n, 1)); y = x.copy(); cut = 400 * P.WIN_SEC * P.FS_RAW; y[cut:] += 100
    a, b = raw_windows(x, True), raw_windows(y, True)
    d = np.abs(a[:400] - b[:400]).reshape(-1) > 1e-6
    look = (len(d) - np.flatnonzero(d)[0]) / P.FS_EEGNET if d.any() else 0.0
    assert look < 0.1, look
    return f'look-ahead {1000 * look:.0f} ms'


def test_guards_fire():
    for f in (lambda: check_aligned(1e4 * rng.normal(size=(50, 8, 64))),
              lambda: check_output(np.r_[np.zeros(38), rng.normal(size=60)], np.zeros(98, int), 'x'),
              lambda: check_output(np.r_[np.nan, rng.normal(size=60)], np.zeros(61, int), 'x')):
        try:
            f()
        except FloatingPointError:
            continue
        raise AssertionError('guard did not fire')


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            print('ok  ', k, f() or '')
