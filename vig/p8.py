"""
P8 (2026-11-30): experiments answering the mock review (report/mock_review_2026-11-30.md, section 5A).

  python run_all.py p8features --date 2026-11-23   -> data/X_p8_*.npy (inputs of the p8 runs in configs/experiments.yaml)
  python run_all.py run --block p8 --date 2026-11-23
  python run_all.py p8 --date 2026-11-23           -> runs/<date>/p8_*.csv, p8.md (tables / macros: `paper`)

All choices below were fixed before running.
Features (causal, per 8-s window, SEED-VIG raw files):
  ratio_tab / ratio_tb  log((P_theta + P_alpha) / P_beta) and log(P_theta / P_beta), band power P = exp(2 DE) of the
                        per-window DE, averaged over the 8 montage electrodes.
  eog                   from the horizontal and vertical EOG (125 Hz): log variance in 0.1-0.5 Hz (slow eye movements)
                        and 0.5-4 Hz (blinks / saccades) of each, causal 2nd-order Butterworth band-passes; blink count
                        and mean blink width at half prominence (s) from peaks of the vertical EOG band-passed 0.5-8 Hz,
                        polarity set so that the calibration (first 38 windows) is positively skewed, threshold median
                        + 6 x 1.4826 MAD of the calibration, peaks >= 0.25 s apart.
  eeg8_eog              the 8 x 4 per-window DE of the montage + the 6 EOG features.
  eeg8_eogreg           per-window DE after regressing the EOG out of the EEG: EEG and EOG (EOG resampled to 200 Hz)
                        high-passed at 0.5 Hz (causal), least-squares weights EEG ~ [EOG_h, EOG_v] estimated on each
                        session's calibration (first 38 windows) and applied to the whole session.
Analyses:
  tracking controls     per-subject partial r of each output with PERCLOS controlling for time on task and for the EOG
                        model output; r within the windows with PERCLOS < 0.35 (eyes mostly open).
  level                 between-subject Spearman of mean output vs mean PERCLOS (scored windows), and mean |bias|.
  symmetric VM          the same label-free variance matching applied after the fact to every real-time regressor:
                        each subject's output is mapped with the pooled (and within-subject) mean / SD of the other 20
                        subjects' leave-one-subject-out outputs vs their PERCLOS. (Second-order: those outputs come from
                        models trained with the subject; the same for every model.)
  seeds                 EEGNet-8 / EEG-Conformer-8 with three seeds: per-model seed SD and seed-averaged comparison.
  alarms                relative rule as P1-7 for the new outputs; subject-cluster bootstrap CI of the pooled detection
                        rate (5000 draws); per-subject false alarms; operating points chosen on fully nested outputs
                        (for test subject k, the other subjects' outputs come from ridge models trained without k);
                        surrogate controls: circular shift of the trigger train inside each session and the trigger train
                        of another session (200 draws each); one-sided CUSUM detector on the calibration-standardised
                        output, S_t = max(0, S_{t-1} + z_t - kappa), alarm while S_t > h, (kappa, h) chosen like the
                        relative rule.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .constants import CALIB_WINDOWS, DATA, GREEDY8, N_WIN
from .metrics import causal_ema, ccc, holm, pearson
from .equiv import N_BOOT

WIN_S = 8
SEED8 = 20261130
FS_EOG = 125


# ----------------------------------------------------------------------------- features
def _eog_features(h, v):
    from scipy.signal import butter, find_peaks, peak_widths, sosfilt
    n = N_WIN * WIN_S * FS_EOG
    h, v = h[:n].astype(float), v[:n].astype(float)
    feats = []
    for x in (h, v):
        for lo, hi in ((0.1, 0.5), (0.5, 4.0)):
            y = sosfilt(butter(2, [lo, hi], btype='band', fs=FS_EOG, output='sos'), x)
            feats.append(np.log(y.reshape(N_WIN, -1).var(1) + 1e-6))
    b = sosfilt(butter(2, [0.5, 8.0], btype='band', fs=FS_EOG, output='sos'), v)
    cal = b[:CALIB_WINDOWS * WIN_S * FS_EOG]
    if stats.skew(cal) < 0:
        b, cal = -b, -cal
    med = np.median(cal)
    thr = med + 6 * 1.4826 * np.median(np.abs(cal - med))
    pk, _ = find_peaks(b, height=thr, distance=int(0.25 * FS_EOG))
    wid = peak_widths(b, pk, rel_height=0.5)[0] / FS_EOG if len(pk) else np.array([])
    win = pk // (WIN_S * FS_EOG)
    cnt = np.bincount(win, minlength=N_WIN)[:N_WIN].astype(float)
    dur = np.zeros(N_WIN)
    for w in np.unique(win):
        if w < N_WIN:
            dur[w] = wid[win == w].mean()
    feats += [cnt, dur]
    return np.stack(feats, 1)                                    # [885, 6]


def _eog_regressed_de(eeg, h, v, fs=200):
    from scipy.signal import butter, resample_poly, sosfilt
    from .prepare import window_de
    n = N_WIN * WIN_S * fs
    eog = np.stack([resample_poly(h.astype(float), 8, 5), resample_poly(v.astype(float), 8, 5)], 1)[:n]
    sos = butter(2, 0.5, btype='high', fs=fs, output='sos')
    E, O = sosfilt(sos, eeg[:n], axis=0), sosfilt(sos, eog, axis=0)
    c = CALIB_WINDOWS * WIN_S * fs
    B, *_ = np.linalg.lstsq(np.c_[O[:c], np.ones(c)], E[:c], rcond=None)
    return window_de(E - O @ B[:2]), window_de(E)               # regressed, high-passed only (sanity check)


def make_features():
    from .data import _load_grid, channel_idx, load_meta
    from .p7 import _raw_sessions
    from .prepare import _loadmat, read_raw
    meta = load_meta()
    ch = channel_idx(GREEDY8)
    E = _load_grid('causal')                                     # [N, 17, 4] per-window DE (un-normalised)
    P = np.exp(2 * E[:, ch, :])
    np.save(DATA / 'X_p8_ratio_tab.npy', np.log((P[..., 0] + P[..., 1]) / P[..., 2]).mean(1).astype(np.float32))
    np.save(DATA / 'X_p8_ratio_tb.npy', np.log(P[..., 0] / P[..., 2]).mean(1).astype(np.float32))
    eog, reg, chk = [], [], []
    for s, (f, _) in sorted(_raw_sessions().items()):
        m = _loadmat(f)['EOG']
        h, v = np.asarray(m.eog_h, float).ravel(), np.asarray(m.eog_v, float).ravel()
        eog.append(_eog_features(h, v))
        data, fs = read_raw(f)
        r_, hp_ = _eog_regressed_de(data, h, v, fs)
        reg.append(r_[:, ch, :]); chk.append(hp_[:, ch, :])
        print(f'  p8 features: session {s}')
    eog, reg, chk = np.concatenate(eog), np.concatenate(reg), np.concatenate(chk)
    np.save(DATA / 'X_p8_eog.npy', eog.astype(np.float32))
    np.save(DATA / 'X_p8_eeg8_eog.npy', np.c_[E[:, ch, :].reshape(len(E), -1), eog].astype(np.float32))
    np.save(DATA / 'X_p8_eeg8_eogreg.npy', reg.astype(np.float32))
    ref = E[:, ch, :]
    r_hp = np.median([np.corrcoef(chk[:, c, b], ref[:, c, b])[0, 1] for c in range(8) for b in range(4)])
    r_reg = np.median([np.corrcoef(reg[:, c, b], ref[:, c, b])[0, 1] for c in range(8) for b in range(4)])
    y = meta['perclos']
    info = {'median_r_highpassed_vs_cached_DE': float(r_hp), 'median_r_regressed_vs_cached_DE': float(r_reg),
            'eog_feature_r_with_perclos': [float(np.corrcoef(eog[:, j], y)[0, 1]) for j in range(eog.shape[1])]}
    (DATA / 'X_p8_info.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return info


# ----------------------------------------------------------------------------- shared
def _run(out_dir, name):
    d = Path(out_dir) / name
    if not (d / 'predictions.npz').exists():
        return None, None
    return np.load(d / 'predictions.npz')['out'], json.loads((d / 'exp.json').read_text())


def _partial(a, b, c):
    rab, rac, rbc = pearson(a, b), pearson(a, c), pearson(b, c)
    den = np.sqrt(max((1 - rac ** 2) * (1 - rbc ** 2), 1e-12))
    return (rab - rac * rbc) / den


def _wil(x, alternative='two-sided'):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(stats.wilcoxon(x, alternative=alternative).pvalue) if np.any(x != 0) else 1.0


TRACK_RUNS = ['Ridge-8', 'Index-8', 'Index-8-ta', 'Ratio-8-tab', 'Ratio-8-tb', 'Time', 'Ridge-EOG', 'Ridge-8-EOG',
              'Ridge-8-EOGreg', 'EEGNet-8-reg', 'EEGNet-8-reg-incEA', 'Conformer-8-reg', 'CBraModLP-8-reg']


# ----------------------------------------------------------------------------- tracking controls
def tracking_controls(out_dir):
    """Per subject: r, partial r | time on task, partial r | EOG-model output, r on windows with PERCLOS < 0.35."""
    from .data import load_meta
    meta = load_meta()
    y, subj, t = meta['perclos'].astype(float), meta['subject'], meta['t'].astype(float)
    mask = meta['t'] >= CALIB_WINDOWS
    eog, _ = _run(out_dir, 'realtime__Ridge-EOG')
    rows = []
    for n in TRACK_RUNS:
        o, _ = _run(out_dir, f'realtime__{n}')
        if o is None:
            continue
        for s in np.unique(subj):
            m = mask & (subj == s)
            lo = m & (y < 0.35)
            rows.append(dict(run=n, subject=int(s), r=pearson(o[m], y[m]),
                             r_time=pearson(t[m], y[m]), partial_time=_partial(o[m], y[m], t[m]),
                             partial_eog=_partial(o[m], y[m], eog[m]) if eog is not None and n != 'Ridge-EOG' else np.nan,
                             r_lowP=pearson(o[lo], y[lo]) if lo.sum() > 30 else np.nan, n_lowP=int(lo.sum())))
    D = pd.DataFrame(rows)
    D.to_csv(Path(out_dir) / 'p8_tracking_subjects.csv', index=False)
    summ = []
    ref = D[D.run == 'Ridge-8'].set_index('subject')
    for n, g in D.groupby('run', sort=False):
        g = g.set_index('subject')
        row = dict(run=n, r=g.r.mean(), partial_time=g.partial_time.mean(), n_pos_time=int((g.partial_time > 0).sum()),
                   p_time_gt0=_wil(g.partial_time, 'greater'), partial_eog=g.partial_eog.mean(),
                   n_pos_eog=int((g.partial_eog > 0).sum()),
                   p_eog_gt0=_wil(g.partial_eog, 'greater') if g.partial_eog.notna().any() else np.nan,
                   r_lowP=g.r_lowP.mean(), n_lowP_subjects=int(g.r_lowP.notna().sum()))
        if n != 'Ridge-8':
            k = g.index.intersection(ref.index)
            row['p_lowP_vs_ridge'] = _wil((g.r_lowP - ref.r_lowP).loc[k])
        summ.append(row)
    S = pd.DataFrame(summ)
    S['r_time_mean'] = D[D.run == 'Ridge-8'].r_time.mean()
    S.to_csv(Path(out_dir) / 'p8_tracking_summary.csv', index=False)
    return S


# ----------------------------------------------------------------------------- level transfer
LEVEL_RUNS = [('realtime', 'Ridge-8'), ('realtime', 'Ridge-8-VM'), ('realtime', 'Ridge-8-pop'),
              ('realtime', 'Ridge-8-wholenorm'), ('offline', 'Ridge-8'), ('offline', 'Ridge-8-pop'),
              ('offline', 'Ridge-8-LDScalib'), ('realtime', 'Ridge-EOG')]


def level_transfer(out_dir):
    """Does the between-subject level of PERCLOS transfer? Spearman over the 21 subjects of mean output vs mean
    PERCLOS on the scored windows, and the mean absolute per-subject bias."""
    from .data import load_meta
    meta = load_meta()
    y, subj = meta['perclos'].astype(float), meta['subject']
    mask = meta['t'] >= CALIB_WINDOWS
    rows = []
    for mode, n in LEVEL_RUNS:
        o, _ = _run(out_dir, f'{mode}__{n}')
        if o is None:
            continue
        mo = np.array([o[mask & (subj == s)].mean() for s in np.unique(subj)])
        my = np.array([y[mask & (subj == s)].mean() for s in np.unique(subj)])
        rho, p = stats.spearmanr(mo, my)
        rng = np.random.default_rng(SEED8)
        bs = [stats.spearmanr(mo[i], my[i])[0] for i in (rng.integers(0, len(mo), len(mo)) for _ in range(2000))]
        rows.append(dict(mode=mode, run=n, rho_level=float(rho), p=float(p), lo=float(np.nanquantile(bs, 0.025)),
                         hi=float(np.nanquantile(bs, 0.975)), abs_bias=float(np.mean(np.abs(mo - my))),
                         sd_pred_means=float(mo.std()), sd_true_means=float(my.std())))
    D = pd.DataFrame(rows)
    D.to_csv(Path(out_dir) / 'p8_level.csv', index=False)
    return D


# ----------------------------------------------------------------------------- symmetric variance matching
VM_RUNS = ['Ridge-8', 'EEGNet-8-reg', 'EEGNet-8-reg-incEA', 'Shallow-8-reg', 'Conformer-8-reg', 'CBraMod-8-reg',
           'LaBraM-8-reg', 'CBraModLP-8-reg', 'CBraMod-8-reg-partial', 'CBraMod-8-reg-full', 'EEGNet-8-reg-incEA-E40',
           'Conformer-8-reg-E40', 'LaBraM-8-reg-recipe', 'CBraMod-8-reg-full-lr1e5', 'Index-8',
           'VIGNet-8-reg', 'ICNN-8-reg']     # P9-N fatigue networks


def symmetric_vm(out_dir):
    """The same label-free variance matching for every real-time regressor, after the fact."""
    from .data import load_meta
    meta = load_meta()
    y, subj = meta['perclos'].astype(float), meta['subject']
    mask = meta['t'] >= CALIB_WINDOWS
    subs = np.unique(subj)
    rows = []
    for n in VM_RUNS:
        o, _ = _run(out_dir, f'realtime__{n}')
        if o is None:
            continue
        sd_o = {q: o[mask & (subj == q)].std() for q in subs}
        sd_y = {q: y[mask & (subj == q)].std() for q in subs}
        for kind in ('none', 'pooled', 'within'):
            for s in subs:
                m = mask & (subj == s)
                if kind == 'none':
                    z = o[m]
                else:
                    oth = mask & (subj != s)
                    if kind == 'pooled':
                        k = y[oth].std() / o[oth].std()
                    else:
                        k = np.mean([sd_y[q] for q in subs if q != s]) / np.mean([sd_o[q] for q in subs if q != s])
                    z = y[oth].mean() + k * (o[m] - o[oth].mean())
                rows.append(dict(run=n, vm=kind, subject=int(s), r=pearson(z, y[m]), ccc=ccc(z, y[m]),
                                 rmse=float(np.sqrt(np.mean((z - y[m]) ** 2))), sdratio=float(z.std() / y[m].std())))
    D = pd.DataFrame(rows)
    D.to_csv(Path(out_dir) / 'p8_symvm_subjects.csv', index=False)
    S = D.groupby(['run', 'vm'], sort=False)[['r', 'ccc', 'rmse', 'sdratio']].mean().reset_index()
    S.to_csv(Path(out_dir) / 'p8_symvm_summary.csv', index=False)
    tests = []
    for kind in ('pooled', 'within'):
        ref = D[(D.run == 'Ridge-8') & (D.vm == kind)].set_index('subject')
        for mtr in ('ccc', 'rmse'):
            fam = []
            for n in D.run.unique():
                if n == 'Ridge-8':
                    continue
                g = D[(D.run == n) & (D.vm == kind)].set_index('subject')
                fam.append(dict(vm=kind, metric=mtr, run=n, ridge=ref[mtr].mean(), model=g[mtr].mean(),
                                p=_wil((g[mtr] - ref[mtr]).loc[ref.index])))
            for x, q in zip(fam, holm([f['p'] for f in fam])):
                x['p_holm'] = float(q)
            tests += fam
    T = pd.DataFrame(tests)
    T.to_csv(Path(out_dir) / 'p8_symvm_tests.csv', index=False)
    return S, T


# ----------------------------------------------------------------------------- seeds
SEED_SETS = {'EEGNet-8-reg': ('r', 'ccc', 'rmse'), 'EEGNet-8-cls': ('macroF1', 'balAcc'),
             'Conformer-8-reg': ('r', 'ccc', 'rmse'), 'Conformer-8-cls': ('macroF1', 'balAcc'),
             # P9-L: the other end-to-end / fine-tuned regressors of the main table (+ the LaBraM authors' recipe)
             'Shallow-8-reg': ('r', 'ccc', 'rmse'), 'CBraMod-8-reg': ('r', 'ccc', 'rmse'),
             'LaBraM-8-reg': ('r', 'ccc', 'rmse'), 'LaBraM-8-reg-recipe': ('r', 'ccc', 'rmse'),
             # P9-M fatigue networks (Holm family of the main-table regressors: 5 -> 7)
             'VIGNet-8-reg': ('r', 'ccc', 'rmse'), 'ICNN-8-reg': ('r', 'ccc', 'rmse')}


def seeds(out_dir):
    from .data import load_meta
    from .report import score_run
    meta = load_meta()
    mask = meta['t'] >= CALIB_WINDOWS
    sc = {}
    for n in ['Ridge-8', 'LR-8'] + [f'{b}{s}' for b in SEED_SETS for s in ('', '-s2', '-s3')]:
        o, _ = _run(out_dir, f'realtime__{n}')
        if o is not None:
            sc[n] = score_run(o, mask, 'cls' if ('-cls' in n or n.startswith('LR')) else 'reg', meta)
    rows = []
    for base, mets in SEED_SETS.items():
        names = [f'{base}{s}' for s in ('', '-s2', '-s3') if f'{base}{s}' in sc]
        if len(names) < 2:
            continue
        ref = sc['LR-8' if '-cls' in base else 'Ridge-8']
        for mtr in mets:
            per_seed = [np.mean([v[mtr] for v in sc[n].values()]) for n in names]
            avg = {s: np.mean([sc[n][s][mtr] for n in names]) for s in ref}
            d = np.array([avg[s] - ref[s][mtr] for s in ref])
            # P9-L: seed-mean - reference (raw; for RMSE positive = deep worse), subject bootstrap 95% CI as equiv.paired
            bm = np.random.default_rng(0).choice(d, (N_BOOT, len(d))).mean(1)
            rows.append(dict(model=base, metric=mtr, n_seeds=len(names),
                             seed_means=' / '.join(f'{x:.3f}' for x in per_seed), mean=float(np.mean(per_seed)),
                             seed_sd=float(np.std(per_seed, ddof=1)), ref=float(np.mean([ref[s][mtr] for s in ref])),
                             diff=float(d.mean()), ci_lo=float(np.percentile(bm, 2.5)),
                             ci_hi=float(np.percentile(bm, 97.5)), p_vs_linear=_wil(d)))
    D = pd.DataFrame(rows)
    if len(D):
        # classifiers: Holm over the metrics of each model (as P8). P9-L: the five main-table regressors: Holm over the
        # models within each metric; the LaBraM authors' recipe (an extra variant) keeps its uncorrected p
        rec = D.model.str.endswith('-recipe')
        reg = D.model.str.endswith('-reg')
        for base in D[~reg & ~rec].model.unique():
            i = D.model == base
            D.loc[i, 'p_holm'] = holm(D.loc[i, 'p_vs_linear'].values)
        for mtr in D[reg].metric.unique():
            i = reg & (D.metric == mtr)
            D.loc[i, 'p_holm'] = holm(D.loc[i, 'p_vs_linear'].values)
        D.loc[rec, 'p_holm'] = D.loc[rec, 'p_vs_linear']
    D.to_csv(Path(out_dir) / 'p8_seeds.csv', index=False)
    return D


# ----------------------------------------------------------------------------- Cao: variance-matching fixes
def cao_vm(out_dir):
    from .cao_data import load_meta as cao_meta
    from .cao_report import load_runs, score
    S, _ = score(cao_meta(), load_runs(Path(out_dir) / 'cao'))
    rows = []
    for mt in ('ours8', 'all30'):
        ref = S.get(('realtime', f'Ridge-{mt}-VM'))
        if ref is None:
            continue
        for v in ('VM', 'VMn', 'VMw', 'VMnw'):
            g = S.get(('realtime', f'Ridge-{mt}-{v}'))
            if g is None:
                continue
            row = dict(montage=mt, run=f'Ridge-{mt}-{v}')
            for mtr in ('ccc', 'rmse', 'sdratio'):
                row[mtr] = float(np.mean([x[mtr] for x in g.values()]))
                if v != 'VM':
                    row[f'p_{mtr}'] = _wil([g[s][mtr] - ref[s][mtr] for s in ref])
            rows.append(row)
        base = S.get(('realtime', f'Ridge-{mt}'))
        if base is not None:
            rows.append(dict(montage=mt, run=f'Ridge-{mt}', **{k: float(np.mean([x[k] for x in base.values()]))
                                                               for k in ('ccc', 'rmse', 'sdratio')}))
    D = pd.DataFrame(rows)
    D.to_csv(Path(out_dir) / 'p8_cao_vm.csv', index=False)
    return D


CAO_VM_RUNS = {'ours8': ['Ridge-ours8', 'EEGNet-ours8-reg', 'Conformer-ours8-reg', 'Probe-ours8-reg',
                         'VIGNet-ours8-reg', 'ICNN-ours8-reg'],
               'all30': ['Ridge-all30', 'EEGNet-all30-reg', 'Conformer-all30-reg', 'Probe-all30-reg']}


def cao_symmetric_vm(out_dir):
    """O5 (2026-12-14): the post-hoc symmetric variance matching of `symmetric_vm` on the driving dataset (Cao 2019,
    real time, log RT; subjects = participants, scored windows = the runs' own mask). Writes p8_cao_symvm_*.csv."""
    from .cao_data import load_meta as cao_meta
    meta = cao_meta()
    y, subj = meta['perclos'].astype(float), meta['subject']
    cdir = Path(out_dir) / 'cao'
    rows = []
    for mt, names in CAO_VM_RUNS.items():
        for n in names:
            f = cdir / f'realtime__{n}' / 'predictions.npz'
            if not f.exists():
                continue
            z = np.load(f)
            o, mask = z['out'].astype(float).ravel(), z['mask']
            subs = np.unique(subj[mask])
            sd_o = {q: o[mask & (subj == q)].std() for q in subs}
            sd_y = {q: y[mask & (subj == q)].std() for q in subs}
            for kind in ('none', 'pooled', 'within'):
                for s in subs:
                    m = mask & (subj == s)
                    if kind == 'none':
                        zz = o[m]
                    else:
                        oth = mask & (subj != s)
                        k = (y[oth].std() / o[oth].std() if kind == 'pooled' else
                             np.mean([sd_y[q] for q in subs if q != s]) / np.mean([sd_o[q] for q in subs if q != s]))
                        zz = y[oth].mean() + k * (o[m] - o[oth].mean())
                    rows.append(dict(montage=mt, run=n, vm=kind, subject=int(s), r=pearson(zz, y[m]), ccc=ccc(zz, y[m]),
                                     rmse=float(np.sqrt(np.mean((zz - y[m]) ** 2))), sdratio=float(zz.std() / y[m].std())))
    D = pd.DataFrame(rows)
    D.to_csv(Path(out_dir) / 'p8_cao_symvm_subjects.csv', index=False)
    S = D.groupby(['montage', 'run', 'vm'], sort=False)[['r', 'ccc', 'rmse', 'sdratio']].mean().reset_index()
    S.to_csv(Path(out_dir) / 'p8_cao_symvm_summary.csv', index=False)
    tests = []
    for mt in CAO_VM_RUNS:
        for kind in ('pooled', 'within'):
            ref = D[(D.run == f'Ridge-{mt}') & (D.vm == kind)].set_index('subject')
            for mtr in ('ccc', 'rmse'):
                fam = []
                for n in D[D.montage == mt].run.unique():
                    if n == f'Ridge-{mt}':
                        continue
                    g = D[(D.run == n) & (D.vm == kind)].set_index('subject')
                    fam.append(dict(montage=mt, vm=kind, metric=mtr, run=n, ridge=ref[mtr].mean(), model=g[mtr].mean(),
                                    p=_wil((g[mtr] - ref[mtr]).loc[ref.index])))
                for x, q in zip(fam, holm([f['p'] for f in fam])):
                    x['p_holm'] = float(q)
                tests += fam
    T = pd.DataFrame(tests)
    T.to_csv(Path(out_dir) / 'p8_cao_symvm_tests.csv', index=False)
    return S, T


# ----------------------------------------------------------------------------- alarms
ALARM_SYSTEMS = [('Ridge-8, relative', 'Ridge-8', 'rel'), ('Index-8, relative', 'Index-8', 'rel'),
                 ('EOG model, relative', 'Ridge-EOG', 'rel'), ('EEG + EOG, relative', 'Ridge-8-EOG', 'rel'),
                 ('EEG after EOG regression, relative', 'Ridge-8-EOGreg', 'rel'),
                 ('Time on task (no EEG)', 'TIME', 'time')]
CUSUM_KAPPA = (0.0, 0.5, 1.0, 2.0, 4.0)
CUSUM_H = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0)


def _op_summary(op, name):
    nev, det = op.n_ev.to_numpy(float), op.det.to_numpy(float)
    rng = np.random.default_rng(SEED8)
    i = rng.integers(0, len(op), (5000, len(op)))
    boot = det[i].sum(1) / np.maximum(nev[i].sum(1), 1)
    dl = [float(x) for d in op.delays for x in (d if isinstance(d, (list, np.ndarray)) else [])]
    fa_h = op.fa / op.hours
    return dict(system=name, n_events=int(nev.sum()), detected=int(det.sum()), det_rate=det.sum() / nev.sum(),
                ci_lo=float(np.quantile(boot, 0.025)), ci_hi=float(np.quantile(boot, 0.975)),
                det_within60=sum(d <= 60 for d in dl) / nev.sum(), fa_h=op.fa.sum() / op.hours.sum(),
                n_subjects_fa=int((op.fa > 0).sum()), max_subject_fa_h=float(fa_h.max()),
                median_subject_fa_h=float(fa_h.median()), delay_median=float(np.median(dl)) if dl else np.nan,
                n_subjects_events=int((op.n_ev > 0).sum()), n_subjects_one_event=int((op.n_ev == 1).sum()))


def _alarm_inputs(out_dir, names):
    from .alarms import sessions
    from .data import load_meta
    meta = load_meta()
    outs, infos = {}, {}
    for n in names:
        o, inf = _run(out_dir, f'realtime__{n}')
        if o is not None:
            outs[n], infos[n] = o, inf
    return meta, sessions(meta, outs, infos)


def _cusum_triggers(raw, kappa, h, rearm):
    c = raw[:CALIB_WINDOWS]
    z = (raw - c.mean()) / (c.std() + 1e-12)
    s, last, trig = 0.0, -10 ** 9, []
    for t in range(CALIB_WINDOWS, len(z)):
        s = max(0.0, s + z[t] - kappa)
        if s > h and t - last >= rearm:
            trig.append(t)
            last, s = t, 0.0
    trig = np.array(trig, int)
    act = np.zeros(len(raw), bool)
    act[trig] = True
    return trig, act


def _sweep_cusum(S, model):
    from .alarms import REARM, score_session, true_events
    ev = {id(s): true_events(s['y'], 'abs') for s in S}
    rows = []
    for kappa in CUSUM_KAPPA:
        for h in CUSUM_H:
            per = {}
            for s in S:
                trig, act = _cusum_triggers(s['raw'][model], kappa, h, REARM)
                d, fa, dl = score_session(ev[id(s)], trig, act)
                p = per.setdefault(s['subject'], dict(n_ev=0, det=0, fa=0, hours=0.0, on=0, delays=[]))
                p['n_ev'] += len(ev[id(s)]); p['det'] += d; p['fa'] += fa; p['on'] += int(act.sum())
                p['hours'] += (len(s['y']) - CALIB_WINDOWS) * WIN_S / 3600; p['delays'] += dl
            for subj, p in per.items():
                rows.append(dict(alpha=kappa, level=h, m=1, subject=subj, **p))
    return pd.DataFrame(rows)


def _nested_nested_raw():
    """For every pair (k, j): Ridge-8 trained without subjects k and j (lambda by group 4-fold CV on the other 19,
    criterion r as in the main protocol), raw output on subject j. -> {(k, j): raw [n_windows of j]}"""
    from .data import channel_idx, load_de, load_meta
    from .experiment import _choose_alpha
    from .models import LINEAR_GRID, linear_fit_predict
    from .splits import inner_splits
    meta = load_meta()
    X = load_de('causal', 'calib')[:, channel_idx(GREEDY8), :].reshape(len(meta['perclos']), -1)
    y, subj = meta['perclos'].astype(float), meta['subject']
    mask = meta['t'] >= CALIB_WINDOWS
    subs = np.unique(subj)
    R = {}
    for k in subs:
        for j in subs:
            if j == k:
                continue
            T = np.where((subj != k) & (subj != j))[0]
            inner = inner_splits(subj, T)
            best = (None, -np.inf)
            for hp in LINEAR_GRID['reg']:
                oof = np.full(len(T), np.nan)
                for itr, iva in inner:
                    oof[np.searchsorted(T, iva)] = linear_fit_predict(X[itr], y[itr], [X[iva]], 'reg', hp)[0]
                _, sc = _choose_alpha(oof, T, 'reg', meta, mask, None, 'r')
                if sc > best[1]:
                    best = (hp, sc)
            te = np.where(subj == j)[0]
            R[(int(k), int(j))] = (te, linear_fit_predict(X[T], y[T], [X[te]], 'reg', best[0])[0], best[0]['alpha'])
        print(f'  p8 nested-nested ridge: test subject {k} done')
    return R


def alarm_analyses(out_dir):
    from .alarms import (alarm_triggers, choose, nested_operating_point, score_session, sweep, true_events)
    out_dir = Path(out_dir)
    meta, S = _alarm_inputs(out_dir, [m for _, m, _ in ALARM_SYSTEMS if m != 'TIME'])
    ops, summ = {}, []
    for name, model, rule in ALARM_SYSTEMS:
        if model != 'TIME' and model not in S[0]['raw']:
            continue
        op = nested_operating_point(sweep(S, model, rule, 'abs'))
        op['system'] = name
        ops[name] = op
        summ.append(_op_summary(op, name))
    op = nested_operating_point(_sweep_cusum(S, 'Ridge-8'))
    op['system'] = 'Ridge-8, CUSUM'
    ops['Ridge-8, CUSUM'] = op
    summ.append(_op_summary(op, 'Ridge-8, CUSUM'))
    # fully nested operating points (the other subjects' outputs from models trained without the test subject)
    R = _nested_nested_raw()
    sess, t = meta['session'], meta['t']
    ev0 = {s['session']: true_events(s['y'], 'abs') for s in S}
    rows = []
    for k in sorted({s['subject'] for s in S}):
        Sk = []
        for s in S:
            if s['subject'] == k:
                continue
            te, raw, _ = R[(k, s['subject'])]
            idx = np.where(sess == s['session'])[0]
            idx = idx[np.argsort(t[idx])]
            Sk.append(dict(subject=s['subject'], session=s['session'], y=s['y'], raw={'R': raw[np.searchsorted(te, idx)]}))
        a, lv, m = choose(sweep(Sk, 'R', 'rel', 'abs'))
        p = dict(subject=k, alpha=a, level=lv, m=m, n_ev=0, det=0, fa=0, hours=0.0, on=0, delays=[])
        for s in S:
            if s['subject'] != k:
                continue
            trig, act = alarm_triggers(s['raw']['Ridge-8'], 'rel', a, lv, m)
            d, fa, dl = score_session(ev0[s['session']], trig, act)
            p['n_ev'] += len(ev0[s['session']]); p['det'] += d; p['fa'] += fa; p['on'] += int(act.sum())
            p['hours'] += (len(s['y']) - CALIB_WINDOWS) * WIN_S / 3600; p['delays'] += dl
        rows.append(p)
    opn = pd.DataFrame(rows)
    opn['det_rate'] = np.where(opn.n_ev > 0, opn.det / opn.n_ev.clip(lower=1), np.nan)
    opn['fa_h'] = opn.fa / opn.hours
    opn['system'] = 'Ridge-8, relative, fully nested operating point'
    ops[opn.system.iloc[0]] = opn
    summ.append(_op_summary(opn, opn.system.iloc[0]))
    ref = ops['Ridge-8, relative']
    same = int(sum((ref.set_index('subject').loc[r.subject, ['alpha', 'level', 'm']].values == [r.alpha, r.level, r.m]).all()
                   for r in opn.itertuples()))
    # surrogate controls for Ridge-8 relative at its nested operating points
    setting = ref.set_index('subject')[['alpha', 'level', 'm']].to_dict('index')
    trig = {s['session']: alarm_triggers(s['raw']['Ridge-8'], 'rel', setting[s['subject']]['alpha'],
                                         setting[s['subject']]['level'], int(setting[s['subject']]['m']))[0] for s in S}
    real = {s['session']: score_session(ev0[s['session']], trig[s['session']], None)[0] for s in S}
    n_ev_tot = sum(len(v) for v in ev0.values())
    real_pooled = sum(real.values()) / n_ev_tot
    rng = np.random.default_rng(SEED8)
    draws, per_sub_circ = [], {}
    for _ in range(200):
        tot = 0
        for s in S:
            tr_ = trig[s['session']]
            T_mon = len(s['y']) - CALIB_WINDOWS
            sh = np.sort(CALIB_WINDOWS + (tr_ - CALIB_WINDOWS + rng.integers(1, T_mon)) % T_mon)
            d = score_session(ev0[s['session']], sh, None)[0]
            tot += d
            per_sub_circ.setdefault(s['subject'], []).append(d)
        draws.append(tot / n_ev_tot)
    cross, per_sub_cross = 0.0, {}
    for s in S:
        st = setting[s['subject']]
        ds = [score_session(ev0[s['session']], alarm_triggers(o['raw']['Ridge-8'], 'rel', st['alpha'], st['level'],
                                                               int(st['m']))[0], None)[0]
              for o in S if o['subject'] != s['subject']]
        cross += np.mean(ds)
        per_sub_cross[s['subject']] = per_sub_cross.get(s['subject'], 0.0) + np.mean(ds)
    nev_sub = ref.set_index('subject').n_ev
    det_sub = ref.set_index('subject').det
    k_ev = nev_sub[nev_sub > 0].index
    circ_rate = pd.Series({q: np.mean(per_sub_circ[q]) * len(per_sub_circ[q]) / 200 / nev_sub[q] for q in k_ev})
    cross_rate = pd.Series({q: per_sub_cross[q] / nev_sub[q] for q in k_ev})
    real_rate = det_sub[k_ev] / nev_sub[k_ev]
    sur = dict(real_det=real_pooled, circular_mean=float(np.mean(draws)), circular_q95=float(np.quantile(draws, 0.95)),
               p_circular=float((1 + np.sum(np.array(draws) >= real_pooled)) / (1 + len(draws))),
               # P-2 (2026-12-21): per-subject Wilcoxon two-sided, as in the driving dataset; one-sided kept
               p_circular_subjects=_wil((real_rate - circ_rate).values),
               p_circular_subjects_one_sided=_wil((real_rate - circ_rate).values, 'greater'),
               cross_session=float(cross / n_ev_tot),
               p_cross_subjects=_wil((real_rate - cross_rate).values),
               p_cross_subjects_one_sided=_wil((real_rate - cross_rate).values, 'greater'),
               nested_same_setting=same, n_subjects=len(opn))
    # tests: per-subject detection rate and FA/h vs Ridge-8 relative
    tests = []
    for mtr in ('det_rate', 'fa_h'):
        fam = []
        for name, op_ in ops.items():
            if name == 'Ridge-8, relative':
                continue
            a_, b_ = ref.set_index('subject'), op_.set_index('subject')
            kk = a_.index[a_.n_ev > 0] if mtr == 'det_rate' else a_.index
            fam.append(dict(metric=mtr, system=name, ref=float(a_.loc[kk, mtr].mean()), value=float(b_.loc[kk, mtr].mean()),
                            p=_wil((b_.loc[kk, mtr] - a_.loc[kk, mtr]).values)))
        for x, q in zip(fam, holm([f['p'] for f in fam])):
            x['p_holm'] = float(q)
        tests += fam
    O = pd.concat(ops.values())
    O.to_csv(out_dir / 'p8_alarm_subjects.csv', index=False)
    A = pd.DataFrame(summ)
    A.to_csv(out_dir / 'p8_alarm_summary.csv', index=False)
    pd.DataFrame(tests).to_csv(out_dir / 'p8_alarm_tests.csv', index=False)
    (out_dir / 'p8_alarm_surrogates.json').write_text(json.dumps(sur, indent=1))
    return A, sur


# ----------------------------------------------------------------------------- all
def _md(df, floatfmt='.3f'):
    return df.to_markdown(index=False, floatfmt=floatfmt) if len(df) else '(no data)'


def p8_all(out_dir, parts=('tracking', 'level', 'vm', 'seeds', 'caovm', 'alarms')):
    out_dir = Path(out_dir)
    md = ['# P8: answers to the mock review (2026-11-30)\n']
    if 'tracking' in parts:
        md += ['## Tracking controls (real time, Pearson r per subject, mean over 21)\n', _md(tracking_controls(out_dir)), '']
    if 'level' in parts:
        md += ['## Does the between-subject level transfer?\n', _md(level_transfer(out_dir)), '']
    if 'vm' in parts:
        S, T = symmetric_vm(out_dir)
        md += ['## The same variance matching for every regressor\n', _md(S), '', _md(T), '']
    if 'seeds' in parts:
        md += ['## Seeds\n', _md(seeds(out_dir)), '']
    if 'caovm' in parts:
        md += ['## Variance-matching fixes on the driving dataset\n', _md(cao_vm(out_dir)), '']
    if 'alarms' in parts:
        A, sur = alarm_analyses(out_dir)
        md += ['## Alarms (PERCLOS >= 0.70 episodes, operating points chosen on the other subjects)\n', _md(A), '',
               '```\n' + json.dumps(sur, indent=1) + '\n```', '',
               _md(pd.read_csv(out_dir / 'p8_alarm_tests.csv')), '']
    (out_dir / 'p8.md').write_text('\n'.join(md), encoding='utf-8')
    print(f'P8 -> {out_dir / "p8.md"}')
