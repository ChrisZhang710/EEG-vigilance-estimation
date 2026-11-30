"""
P4-3 neurophysiological interpretation of the linear real-time model (python run_all.py interpret).

  * weights: final Ridge-8 / Ridge-17 (all 21 subjects) and the 21 leave-one-subject-out fold models
    (each with its own inner-CV lambda), mean +- SD across folds -> stability (sign agreement).
  * activation patterns (Haufe et al. 2014, NeuroImage 87:96): A = Cov(X) w / Var(y_hat), on the training
    features; unlike weights they show which features co-vary with the model output.
  * univariate Spearman correlation of every feature with PERCLOS, per subject (real-time features,
    windows after the calibration), then mean over subjects.
  * group ablation: Ridge-8 real time retrained with feature subsets (posterior / temporal electrodes,
    single bands, no temporal gamma), same protocol (outer leave-one-subject-out, inner group 4-fold for
    lambda and the EMA); per-subject r compared with the full model (Wilcoxon, Holm).
  * EMG check on the raw SEED-VIG EEG: correlation of log band power with PERCLOS in 31-40 Hz vs 40-50 Hz
    and in beta, temporal vs posterior electrodes (muscle activity rises with frequency and dominates
    temporal sites; cortical gamma does not).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .constants import ALL_CHANNELS, BANDS, CALIB_WINDOWS, GREEDY8
from .metrics import causal_ema, holm

BAND_NAMES = list(BANDS)
TEMPORAL = ['T7', 'TP7', 'TP8']
POSTERIOR = ['PO4', 'O2', 'POZ', 'P2', 'OZ']
ABLATIONS = {
    'all 8 x 4 (Ridge-8)': (GREEDY8, BAND_NAMES),
    'posterior electrodes only': (POSTERIOR, BAND_NAMES),
    'temporal electrodes only': (TEMPORAL, BAND_NAMES),
    'theta only': (GREEDY8, ['theta']),
    'alpha only': (GREEDY8, ['alpha']),
    'beta only': (GREEDY8, ['beta']),
    'gamma only': (GREEDY8, ['gamma']),
    'no gamma': (GREEDY8, ['theta', 'alpha', 'beta']),
}


def _data():
    from .data import load_de, load_meta
    meta = load_meta()
    X = load_de('causal', 'calib')                        # [N, 17, 4] real-time features
    y = meta['perclos'].astype(float)
    mask = meta['t'] >= CALIB_WINDOWS
    return meta, X, y, mask


def _fit_ridge(X, y, lam):
    from sklearn.linear_model import Ridge
    m = Ridge(alpha=lam).fit(X, y)
    return m.coef_, m.intercept_


def _pattern(X, w):
    """Haufe: A = Cov(X) w / Var(X w)."""
    Xc = X - X.mean(0)
    s = Xc @ w
    return (Xc.T @ s / (len(X) - 1)) / (s.var(ddof=1) + 1e-30)


def weights_and_patterns(out_dir, meta, X, y):
    from .data import channel_idx
    res = {}
    for name, chans, run in (('Ridge-8', GREEDY8, 'realtime__Ridge-8'), ('Ridge-17', ALL_CHANNELS, 'realtime__Ridge-17')):
        ci = channel_idx(chans)
        Xc = X[:, ci, :].reshape(len(X), -1)
        folds = json.loads((Path(out_dir) / run / 'exp.json').read_text())['folds']
        W, A = [], []
        for s, f in sorted(folds.items(), key=lambda kv: int(kv[0])):
            tr = meta['subject'] != int(s)
            w, _ = _fit_ridge(Xc[tr], y[tr], f['hp']['alpha'])
            W.append(w / np.linalg.norm(w)); A.append(_pattern(Xc[tr], w))
        lam = float(np.median([f['hp']['alpha'] for f in folds.values()]))
        wf, b0 = _fit_ridge(Xc, y, lam)
        af = _pattern(Xc, wf)
        W, A = np.array(W), np.array(A)
        sign_agree = (np.sign(W) == np.sign(W.mean(0))).mean(0)
        res[name] = dict(channels=chans, lam=lam, w_final=wf.reshape(len(chans), 4), a_final=af.reshape(len(chans), 4),
                         w_mean=W.mean(0).reshape(len(chans), 4), w_sd=W.std(0).reshape(len(chans), 4),
                         a_mean=A.mean(0).reshape(len(chans), 4), a_sd=A.std(0).reshape(len(chans), 4),
                         sign_agree=sign_agree.reshape(len(chans), 4),
                         cos_w_a=float(wf @ af / np.linalg.norm(wf) / np.linalg.norm(af)))
    return res


def univariate(meta, X, y, mask):
    """Per-subject Spearman of every feature with PERCLOS (windows after the calibration) -> [S, 17, 4]."""
    R = []
    for s in np.unique(meta['subject']):
        i = (meta['subject'] == s) & mask
        R.append([[stats.spearmanr(X[i, c, b], y[i])[0] for b in range(4)] for c in range(X.shape[1])])
    return np.array(R)


def ablation(meta, X, y, mask, seed=20261125):
    from .data import channel_idx
    from .experiment import _choose_alpha
    from .models import LINEAR_GRID, linear_fit_predict
    from .splits import inner_splits, outer_splits
    rows = []
    for name, (chans, bands) in ABLATIONS.items():
        Xs = X[:, channel_idx(chans)][:, :, [BAND_NAMES.index(b) for b in bands]]
        out = np.full(len(y), np.nan)
        for test_s, tr, te in outer_splits(meta['subject']):
            inner = inner_splits(meta['subject'], tr, seed=seed)
            best = (None, None, -np.inf)
            for hp in LINEAR_GRID['reg']:
                oof = np.full(len(y), np.nan)
                for itr, iva in inner:
                    oof[iva] = linear_fit_predict(Xs[itr], y[itr], [Xs[iva]], 'reg', hp)[0]
                a, sc = _choose_alpha(oof[tr], tr, 'reg', meta, mask, None)
                if sc > best[2]:
                    best = (hp, a, sc)
            hp, a, _ = best
            o = linear_fit_predict(Xs[tr], y[tr], [Xs[te]], 'reg', hp)[0]
            out[te] = causal_ema(o, a, meta['session'][te])
        for s in np.unique(meta['subject']):
            i = (meta['subject'] == s) & mask
            rows.append(dict(variant=name, subject=int(s), r=stats.pearsonr(out[i], y[i])[0]))
        print(f'ablation {name}: r {np.mean([r["r"] for r in rows if r["variant"] == name]):.3f}', flush=True)
    D = pd.DataFrame(rows)
    ref = D[D.variant == 'all 8 x 4 (Ridge-8)'].set_index('subject').r
    T = []
    for name in ABLATIONS:
        if name.startswith('all'):
            continue
        v = D[D.variant == name].set_index('subject').r
        T.append(dict(variant=name, r=v.mean(), r_all=ref.mean(), p=stats.wilcoxon(v, ref).pvalue))
    T = pd.DataFrame(T)
    T['p_holm'] = holm(T.p.values)
    return D, T


def emg_check(root=None):
    """Raw SEED-VIG: Spearman(log band power, PERCLOS) per session for beta (14-31), 31-40 and 40-50 Hz."""
    from .data import load_meta
    from .prepare import find_dataset, read_raw
    meta = load_meta()
    smap = pd.read_csv(Path(__file__).resolve().parent.parent / 'data' / 'session_map.csv').sort_values('npy_session')
    raw_dir, _, _ = find_dataset(root)
    sub_bands = {'beta 14-31': (14, 31), 'gamma 31-40': (31, 40), 'gamma 40-50': (40, 50), 'high 50-70': (50, 70)}
    rows = []
    for _, r in smap.iterrows():
        data, fs = read_raw(raw_dir / r.session_name)
        n = 8 * fs
        k = min(len(data) // n, int((meta['session'] == r.npy_session).sum()))
        y = meta['perclos'][meta['session'] == r.npy_session][:k]
        f = np.fft.rfftfreq(n, 1 / fs)
        P = np.stack([np.abs(np.fft.rfft((data[i * n:(i + 1) * n] - data[i * n:(i + 1) * n].mean(0)) *
                                         np.hanning(n)[:, None], axis=0)) ** 2 for i in range(k)])
        for name, (lo, hi) in sub_bands.items():
            if hi > fs / 2:
                continue
            bp = np.log(P[:, (f >= lo) & (f < hi)].mean(1) + 1e-12)       # [k, 17]
            for c, ch in enumerate(ALL_CHANNELS):
                rows.append(dict(session=int(r.npy_session), subject=int(r.subject), band=name, channel=ch,
                                 rho=stats.spearmanr(bp[CALIB_WINDOWS:, c], y[CALIB_WINDOWS:])[0]))
    D = pd.DataFrame(rows)
    D['site'] = np.where(D.channel.isin(['FT7', 'FT8', 'T7', 'T8', 'TP7', 'TP8']), 'temporal', 'posterior')
    return D


# ----------------------------------------------------------------------------- report
def interpret_report(out_dir, root=None):
    out_dir = Path(out_dir)
    meta, X, y, mask = _data()
    WP = weights_and_patterns(out_dir, meta, X, y)
    U = univariate(meta, X, y, mask)
    D, T = ablation(meta, X, y, mask)
    E = emg_check(root)
    D.to_csv(out_dir / 'interpret_ablation_subjects.csv', index=False)
    T.to_csv(out_dir / 'interpret_ablation.csv', index=False)
    E.to_csv(out_dir / 'interpret_emg.csv', index=False)
    Um, Us = U.mean(0), U.std(0)
    J = {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in WP.items()}
    J['univariate'] = dict(channels=ALL_CHANNELS, bands=BAND_NAMES, mean=Um.tolist(), sd=Us.tolist(),
                           frac_pos=(U > 0).mean(0).tolist())
    Eg = E.groupby(['site', 'band', 'subject']).rho.mean().groupby(['site', 'band']).agg(['mean', 'std'])
    J['emg'] = {f'{s}|{b}': dict(mean=float(r['mean']), sd=float(r['std'])) for (s, b), r in Eg.iterrows()}
    # the per-subject test: temporal 40-50 vs 31-40 Hz
    pv = E[E.site == 'temporal'].groupby(['subject', 'band']).rho.mean().unstack()
    J['emg_test'] = dict(p_40_50_vs_31_40=float(stats.wilcoxon(pv['gamma 40-50'], pv['gamma 31-40']).pvalue),
                         p_31_40_vs_beta=float(stats.wilcoxon(pv['gamma 31-40'], pv['beta 14-31']).pvalue))
    J['ablation'] = T.to_dict('records')
    (out_dir / 'interpret.json').write_text(json.dumps(J, indent=1, default=float), encoding='utf-8')
    # markdown
    L = ['# P4-3 interpretation of the linear real-time model', '',
         'Real-time features (causal per-window DE, 5-min calibration z-score). Weights / patterns of the final models '
         '(all 21 subjects) and of the 21 fold models. Pattern = Haufe et al. 2014: A = Cov(X) w / Var(Xw).', '']
    for name, r in WP.items():
        L += [f'## {name} (lambda {r["lam"]:g}; cosine(weights, pattern) = {r["cos_w_a"]:.2f})', '',
              '| channel | ' + ' | '.join(f'w {b}' for b in BAND_NAMES) + ' | ' + ' | '.join(f'A {b}' for b in BAND_NAMES) +
              ' | sign agreement (folds) |', '|' + '---|' * 10]
        for i, c in enumerate(r['channels']):
            L.append(f'| {c} | ' + ' | '.join(f'{v:+.2e}' for v in r['w_final'][i]) + ' | ' +
                     ' | '.join(f'{v:+.3f}' for v in r['a_final'][i]) + ' | ' +
                     '/'.join(f'{v:.2f}' for v in r['sign_agree'][i]) + ' |')
        L.append('')
    L += ['## Univariate Spearman with PERCLOS (mean over 21 subjects; share of subjects > 0)', '',
          '| channel | ' + ' | '.join(BAND_NAMES) + ' |', '|---|---|---|---|---|']
    fp = (U > 0).mean(0)
    for c, ch in enumerate(ALL_CHANNELS):
        L.append(f'| {ch}{" *" if ch in GREEDY8 else ""} | ' +
                 ' | '.join(f'{Um[c, b]:+.2f} ({100 * fp[c, b]:.0f}%)' for b in range(4)) + ' |')
    L += ['', '\\* = in the greedy-8 montage.', '', '## Ablation (Ridge, real time, same protocol; Pearson r per subject)', '',
          '| features | r | r (all 8 x 4) | p | p (Holm) |', '|---|---|---|---|---|']
    for _, r in T.iterrows():
        L.append(f'| {r.variant} | {r.r:.3f} | {r.r_all:.3f} | {r.p:.2g} | {r.p_holm:.2g} |')
    L += ['', '## EMG check (raw EEG; Spearman of log band power with PERCLOS, mean over subjects)', '',
          '| site | ' + ' | '.join(sorted(E.band.unique())) + ' |', '|---|' + '---|' * E.band.nunique()]
    for s in ('temporal', 'posterior'):
        L.append(f'| {s} | ' + ' | '.join(f'{J["emg"][f"{s}|{b}"]["mean"]:+.2f}' for b in sorted(E.band.unique())) + ' |')
    L += ['', f'Temporal 40-50 vs 31-40 Hz: p = {J["emg_test"]["p_40_50_vs_31_40"]:.2g}; '
              f'temporal 31-40 Hz vs beta: p = {J["emg_test"]["p_31_40_vs_beta"]:.2g} (Wilcoxon over subjects).']
    (out_dir / 'interpret.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    return J
