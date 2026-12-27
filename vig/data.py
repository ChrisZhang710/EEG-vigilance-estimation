"""
Data access + label-free per-session normalisation (shared by every model).

Feature sources
  lds     X_train_Mega_9x9.npy == official de_LDS (theta/alpha/beta/gamma); OFFLINE only
          (LDS smooths over the whole session, i.e. uses future windows)
  causal  data/X_causalDE_9x9.npy, per-window DE from raw EEG (vig.prepare)
  raw     data/raw_cache/raw128_{offline,causal}.npy, [N, 17, 1024] @ 128 Hz

Normalisation (per session, no labels)
  full    statistics of the whole session                       -> offline
  calib   statistics of the first CALIB_WINDOWS (~5 min) windows -> real-time
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from .constants import ALL_CHANNELS, CALIB_WINDOWS, DATA, N_WIN, THRESHOLDS

# Verified 2026-11-18 against official DE/*.mat (de_LDS); see RESULTS.md section 0.
GRID_POS = {
    'FT7': (4, 0), 'FT8': (4, 8), 'T7': (2, 0), 'T8': (2, 8),
    'TP7': (6, 0), 'TP8': (6, 8), 'CP1': (5, 3), 'CP2': (5, 4),
    'P1': (5, 5), 'PZ': (6, 3), 'P2': (6, 4), 'PO3': (6, 5),
    'POZ': (7, 3), 'PO4': (7, 4), 'O1': (7, 5), 'OZ': (8, 3), 'O2': (8, 5),
}


def to_class(p, thresholds=THRESHOLDS):
    p = np.asarray(p)
    lab = np.zeros(p.shape, dtype=np.int64)
    for i, t in enumerate(thresholds):
        lab[p > t] = i + 1
    return lab


@lru_cache(maxsize=1)
def load_meta():
    """Window-level metadata in npy order. Returns a dict of [N] arrays."""
    y = np.load(DATA / 'y_train_perclos.npy').astype(np.float64).ravel()
    smap = pd.read_csv(DATA / 'session_map.csv').sort_values('npy_session')
    sess = np.repeat(np.arange(len(smap)), N_WIN)
    return {
        'perclos': y,
        'label': to_class(y),
        'session': sess,
        'session_name': smap.session_name.to_numpy()[sess],
        'subject': smap.subject.to_numpy()[sess],
        't': np.tile(np.arange(N_WIN), len(smap)),       # window index inside its session
    }


def channel_idx(names):
    return [ALL_CHANNELS.index(c) for c in names]


@lru_cache(maxsize=2)
def _load_grid(kind):
    path = {'lds': DATA / 'X_train_Mega_9x9.npy', 'causal': DATA / 'X_causalDE_9x9.npy'}[kind]
    X = np.load(path)
    return np.stack([X[:, :, r, c] for r, c in (GRID_POS[n] for n in ALL_CHANNELS)],
                    axis=1).astype(np.float64)                       # [N, 17, 4]


def load_de(kind, norm, calib=CALIB_WINDOWS):
    """-> [N, 17, 4] z-scored per session (float64)."""
    E = _load_grid(kind).copy()
    return zscore_sessions(E, load_meta()['session'], norm, calib)


def load_raw(kind, norm, channels, calib=CALIB_WINDOWS, mode='ea', fs=128, variant=''):
    """-> [N, len(channels), 1024] float32, per-session z-score or Euclidean alignment.
    Channels are selected BEFORE normalising: EA whitening mixes channels, so an
    8-channel model must never see statistics of the other 9 electrodes."""
    X = np.load(DATA / 'raw_cache' / f'raw{fs}{variant}_{kind}.npy', mmap_mode='r')   # P9-H: variant 'bw50' = 1-50 Hz
    ch = channel_idx(channels)
    if mode == 'none':
        return np.ascontiguousarray(X[:, ch], dtype=np.float32)
    sess = load_meta()['session']
    out = np.empty((X.shape[0], len(ch), X.shape[2]), dtype=np.float32)
    for s in np.unique(sess):
        m = np.where(sess == s)[0]
        out[m] = normalize_raw_session(np.asarray(X[m][:, ch]), mode,
                                       None if norm == 'full' else calib)
    return out


def zscore_sessions(E, sess, norm, calib=CALIB_WINDOWS):
    """norm: 'full' (whole session, offline) | 'calib' (first `calib` windows, real time) |
    P1-5b drift handling, all causal and label-free, starting from the calibration statistics:
      'run:<tau>'   mean follows a causal EMA of the features with time constant tau windows (SD fixed)
      'runsd:<tau>' mean and SD both follow causal EMAs with time constant tau
      'block:<n>'   every n windows after the calibration, mean re-estimated from the last n windows"""
    if norm == 'pop':                                  # P8: no per-session normalisation (the linear models then
        return E                                       # z-score with the training subjects' statistics, per fold)
    if norm == 'calibrob':                             # P7-3: median / MAD (x 1.4826) of the calibration windows
        for s in np.unique(sess):
            m = np.where(sess == s)[0]
            ref = E[m[:calib]]
            med = np.median(ref, 0)
            E[m] = (E[m] - med) / (1.4826 * np.median(np.abs(ref - med), 0) + 1e-6)
        return E
    if norm in ('full', 'calib'):
        for s in np.unique(sess):
            m = np.where(sess == s)[0]
            ref = E[m] if norm == 'full' else E[m[:calib]]
            E[m] = (E[m] - ref.mean(0)) / (ref.std(0) + 1e-6)
        return E
    kind, n = norm.split(':')
    n = int(n)
    for s in np.unique(sess):
        m = np.where(sess == s)[0]
        X = E[m].copy()
        mu0, sd0 = X[:calib].mean(0), X[:calib].std(0) + 1e-6
        out = np.empty_like(X)
        out[:calib] = (X[:calib] - mu0) / sd0
        if kind in ('run', 'runsd'):
            b = np.exp(-1.0 / n)
            mu, var = mu0.copy(), sd0 ** 2
            for t in range(calib, len(X)):
                mu = b * mu + (1 - b) * X[t]
                if kind == 'runsd':
                    var = b * var + (1 - b) * (X[t] - mu) ** 2
                out[t] = (X[t] - mu) / (np.sqrt(var) if kind == 'runsd' else sd0)
        elif kind == 'block':
            mu = mu0
            for t in range(calib, len(X)):
                if (t - calib) % n == 0 and t - calib >= n:
                    mu = X[t - n:t].mean(0)
                out[t] = (X[t] - mu) / sd0
        else:
            raise ValueError(norm)
        E[m] = out
    return E


EA_RANK_TOL = 1e-6       # 2026-12-22: eigenvalues of the EA reference below this share of the largest are null directions


def ea_whitener(R):
    """R^(-1/2) of a reference covariance, zero along its null directions (pseudo-inverse).

    Added 2026-12-22. The released Cao 2019 recordings are rank-deficient (artefact removal, mastoid reference; in the
    8-electrode montage three electrodes are means of neighbours), so the plain inverse square root divided numerical
    noise by ~0: with 30 electrodes the aligned signal after the calibration grew by a factor of 10^3 in amplitude.
    The null eigenvalues lie below 1e-8 of the largest one and all others above 1e-6. SEED-VIG references have full
    rank (smallest ratio 1e-5), so nothing changes there."""
    w, V = np.linalg.eigh(R.astype(np.float64))
    iw = np.where(w > EA_RANK_TOL * w[-1], 1.0 / np.sqrt(np.maximum(w, 1e-10)), 0.0)
    return ((V * iw) @ V.T).astype(np.float32)


def check_aligned(x):
    """Stop when an aligned session is numerically broken: the reference windows have unit variance by construction, so the
    typical window must stay within a few orders of magnitude of 1 (seen: up to ~1e2 in both datasets, > 1e6 in the error of
    2026-12-22)."""
    v = float(np.median(x.var(axis=2).max(axis=1)))
    if not np.isfinite(x).all() or v > 1e4:
        raise FloatingPointError(f'Euclidean alignment failed: typical window variance {v:.3g} (expected ~1)')
    return x


def check_output(raw, session, name, calib=38):
    """Stop when a finished run is numerically broken: non-finite outputs, or an output that is flat during the calibration
    and moves afterwards in more than half of the sessions."""
    o = np.asarray(raw, float).reshape(len(raw), -1)
    if not np.isfinite(o).all():
        raise FloatingPointError(f'{name}: {(~np.isfinite(o)).any(1).sum()} windows without a finite output')
    flat = []
    for s in np.unique(session):
        i = np.flatnonzero(session == s)
        flat.append(o[i[:calib]].std(0).max() < 1e-2 * o[i[calib:]].std(0).max())
    if np.mean(flat) > 0.5:
        raise FloatingPointError(f'{name}: output flat during the calibration in {sum(flat)}/{len(flat)} sessions')


def normalize_raw_session(x, mode, calib=None):
    """x [n, C, T]; statistics from the first `calib` windows (None = whole session)."""
    x = x.astype(np.float32)
    ref = slice(None) if not calib else slice(0, calib)
    if mode == 'zscore':
        mu = x[ref].mean(axis=(0, 2), keepdims=True)
        return (x - mu) / (x[ref].std(axis=(0, 2), keepdims=True) + 1e-6)
    if mode == 'ea':                                   # He & Wu 2019
        x = x - x.mean(axis=2, keepdims=True)
        R = (np.einsum('nct,ndt->cd', x[ref], x[ref]) / (x[ref].shape[0] * x.shape[2]))
        return check_aligned(np.einsum('cd,ndt->nct', ea_whitener(R), x))
    if mode == 'ea_inc':                               # P7-1: causal, incremental EA (real time only)
        x = x - x.mean(axis=2, keepdims=True)
        if not calib:                                  # offline: identical to 'ea' over the whole session
            return normalize_raw_session(x, 'ea', None)
        C = np.einsum('nct,ndt->ncd', x, x).astype(np.float64) / x.shape[2]
        R = C[:calib].mean(0)
        b = np.exp(-1.0 / EA_INC_TAU)
        out = np.empty_like(x)
        out[:calib] = np.einsum('cd,ndt->nct', ea_whitener(R), x[:calib])
        for t in range(calib, len(x)):                 # window t is whitened with the reference of windows < t
            out[t] = ea_whitener(R) @ x[t]
            R = b * R + (1 - b) * C[t]
        return out
    raise ValueError(mode)


EA_INC_TAU = 56          # P7-1: incremental-EA time constant in windows (7.5 min), fixed before running
