"""Tangent-space features of the 8 x 8 covariance matrices in the four bands (Riemannian baseline), real time.

  python scripts/tangent_space.py          # -> runs/2026-12-28/jne/{cov,ts}_{seed,drv}.npy

Covariance of a band: real part of the cross-spectrum (Hann window, as for the band power) of the causally filtered 200-Hz windows, summed over the
bins of the band; its diagonal is the band power behind the DE features.  Shrinkage 0.01 towards the scaled identity (the driving montage has rank 7).
Each matrix is whitened with the log-Euclidean mean of the user's calibration, mapped with the matrix logarithm and vectorised; the features are then
z-scored with the calibration like all other features."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from vig.constants import BANDS, CALIB_WINDOWS                                                             # noqa: E402

OUT, SHRINK = ROOT / 'runs' / '2026-12-28' / 'jne', 0.01


def covariances(X, fs=200):
    """X [n, 8, 1600] -> [n, 4, 8, 8]"""
    X = np.asarray(X, np.float32)
    F = np.fft.rfft((X - X.mean(2, keepdims=True)) * np.hanning(X.shape[2]).astype(np.float32), axis=2)
    f = np.fft.rfftfreq(X.shape[2], 1 / fs)
    return np.stack([np.einsum('ncf,ndf->ncd', F[:, :, s], F[:, :, s].conj()).real for a, b in BANDS.values() for s in [(f >= a) & (f < b)]], 1).astype(np.float64)


def matfun(A, f):
    w, V = np.linalg.eigh(A)
    return np.einsum('...ij,...j,...kj->...ik', V, f(np.maximum(w, 1e-300)), V)


def tangent(C, session):
    n = C.shape[-1]
    C = (1 - SHRINK) * C + SHRINK * np.trace(C, axis1=2, axis2=3)[..., None, None] / n * np.eye(n)
    iu, out = np.triu_indices(n), np.empty((len(C), C.shape[1] * n * (n + 1) // 2))
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
    for s in np.unique(session):
        i = np.where(session == s)[0]
        W = matfun(matfun(matfun(C[i[:CALIB_WINDOWS]], np.log).mean(0), np.exp), lambda v: v ** -0.5)
        T = matfun(W @ C[i] @ W, np.log)
        F = (T[:, :, iu[0], iu[1]] * w).reshape(len(i), -1)
        r = F[:CALIB_WINDOWS]
        out[i] = (F - r.mean(0)) / (r.std(0) + 1e-6)
    return out


def main():
    from frozen_probes import load, windows
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in ('seed', 'drv'):
        p = OUT / f'cov_{ds}.npy'
        if not p.exists():
            np.save(p, np.concatenate([covariances(np.asarray(X)) for X in windows(ds)]))
        T = tangent(np.load(p), load(ds)['session'])
        np.save(OUT / f'ts_{ds}.npy', T.astype(np.float32))
        print(ds, T.shape, np.abs(T).max())


if __name__ == '__main__':
    main()
