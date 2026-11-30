"""
External validation of the deployed model on OpenNeuro ds004902 (Xiang et al., Sci Data 2024):
71 people, 5-min eyes-open resting EEG after normal sleep (NS, ses-1) and after 24-30 h of sleep
deprivation (SD, ses-2); session order counterbalanced. 61 ch Brain Products, 500 Hz, FCz reference, raw.

  python run_all.py external --date 2026-11-23      # data in data/external/ds004902 (BIDS, EEGLAB .set/.fdt)

The model file (models/vigilance_ridge8.json) is applied unchanged. The analysis was fixed before looking at
the results (report/external_datasets.md):
  * the whole NS recording (37 x 8-s windows) is the calibration; features of both recordings are z-scored
    with the NS statistics; dz = (mean output SD - mean output NS) / SD of the NS output
    (the unit of the relative alarm rule). Also in PERCLOS units through the VM scale.
  * H1: dz > 0 (one-sided Wilcoxon, n = 71). Order effect: NS->SD vs SD->NS groups.
  * H2: Spearman(dz, change in KSS / SSS / PVT median RT / PVT lapses) > 0, one-sided, Holm over 4.
  * alarm: relative rule streaming SD after an NS calibration vs. the reverse direction (exact McNemar).
  * single-feature references (mean theta, alpha DE, theta-alpha over the 8 electrodes) and the drift
    within one recording (first half calibration, second half evaluation).
  * every recording: its first 37 windows (296 s); a recording with < 19 windows excludes the subject;
    a .fdt shorter than its header is read up to its last complete sample.
  * recordings at 5000 Hz (3 SD sessions) are resampled to 500 Hz first.
  * primary re-reference CPz (assumed SEED-VIG reference: the released SEED-VIG channels have no CPZ);
    sensitivity: FCz as recorded; CPz + causal 1-Hz high-pass + 50-Hz notch.
"""
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io as sio
from scipy import signal, stats

from .constants import DATA, GREEDY8
from .deploy import ALARM, MODEL_PATH, WIN_S, window_de
from .metrics import bootstrap_ci, holm

DS = DATA / 'external' / 'ds004902'
VARIANTS = {'cpz': 'CPz re-reference (primary)', 'fcz': 'FCz, as recorded', 'cpz_hp': 'CPz + 1-Hz high-pass + 50-Hz notch'}
BEHAVIOUR = {'KSS': 'KSS', 'SSS': 'SSS', 'PVT_item2': 'PVT median RT', 'PVT_item1': 'PVT lapses'}
MARKERS = ('theta', 'alpha', 'theta-alpha')
FS = 500.0        # common sampling rate
MAX_WIN = 37      # first 296 s of every recording (the nominal length is 300 s)
MIN_WIN = 19      # recordings shorter than 2.5 min are excluded (both halves of the drift check need >= 9)


# ----------------------------------------------------------------------------- reading
def read_set(path):
    """EEGLAB .set (+ .fdt) -> data [T, C] float64 (uV), channel labels, fs."""
    path = Path(path)
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    E = m['EEG'] if 'EEG' in m else SimpleNamespace(**m)    # some files store the EEG fields at top level
    labels = [str(c.labels) for c in np.atleast_1d(E.chanlocs)]
    n_ch, n_t = int(E.nbchan), int(E.pnts)
    if isinstance(E.data, str):
        x = np.fromfile(path.with_name(E.data), dtype='<f4')
        n_t = min(n_t, x.size // n_ch)               # some uploaded .fdt files are shorter than the header says
        data = x[:n_t * n_ch].reshape(n_t, n_ch)     # EEGLAB writes [nbchan, pnts] column-major
    else:
        data = np.asarray(E.data, float).reshape(n_ch, n_t).T
    return data.astype(np.float64), labels, float(E.srate)


def features(data, labels, fs, variant):
    up = [l.upper() for l in labels]
    x = data
    if fs != FS:                                     # 3 SD recordings are at 5000 Hz: NS and SD must share fs,
        x = signal.resample_poly(x, int(FS), int(fs), axis=0)   # because one is z-scored with the other's statistics
        fs = FS
    if variant.startswith('cpz'):
        x = x - x[:, [up.index('CPZ')]]
    x = x[:, [up.index(c) for c in GREEDY8]]
    if variant.endswith('_hp'):                       # causal, as a device would run it
        x = signal.sosfilt(signal.butter(2, 1.0, 'highpass', fs=fs, output='sos'), x, axis=0)
        b, a = signal.iirnotch(50.0, 30.0, fs=fs)
        x = signal.lfilter(b, a, x, axis=0)
    n = int(round(WIN_S * fs))
    k = min(len(x) // n, MAX_WIN)
    return np.stack([window_de(x[i * n:(i + 1) * n], fs) for i in range(k)])     # [k, 8, 4]


def load_features(variant, root=DS):
    F = {}
    for sub in sorted(p.name for p in Path(root).glob('sub-*')):
        pair = []
        for ses in ('ses-1', 'ses-2'):
            f = Path(root) / sub / ses / 'eeg' / f'{sub}_{ses}_task-eyesopen_eeg.set'
            pair.append(features(*read_set(f), variant) if f.exists() else None)
        if all(p is not None and len(p) >= MIN_WIN for p in pair):
            F[sub] = tuple(pair)
    return F


# ----------------------------------------------------------------------------- per subject
def _sustained(b, m):
    run, out = 0, np.zeros(len(b), bool)
    for i, v in enumerate(b):
        run = run + 1 if v else 0
        out[i] = run >= m
    return out


def _alarm(calib_raw, eval_raw, a=ALARM):
    """Relative rule exactly as VigilanceMonitor: EMA warmed on the calibration, z vs. calibration output."""
    r = np.concatenate([calib_raw, eval_raw])
    sig = np.empty_like(r)
    sig[0] = r[0]
    for i in range(1, len(r)):
        sig[i] = a['alpha'] * sig[i - 1] + (1 - a['alpha']) * r[i]
    z = (sig - calib_raw.mean()) / (calib_raw.std() + 1e-12)
    act = _sustained(z > a['k'], a['m'])[len(calib_raw):]
    return bool(act.any()), float(z[len(calib_raw):].max())


def _dz(calib, ev, W, b0):
    mu, sd = calib.mean(0), calib.std(0) + 1e-6
    rc = ((calib - mu) / sd * W).sum((1, 2)) + b0
    re = ((ev - mu) / sd * W).sum((1, 2)) + b0
    Zc, Ze = (calib - mu) / sd, (ev - mu) / sd
    mk = {'theta': lambda Z: Z[:, :, 0].mean(1), 'alpha': lambda Z: Z[:, :, 1].mean(1),
          'theta-alpha': lambda Z: Z[:, :, 0].mean(1) - Z[:, :, 1].mean(1)}
    s = rc.std() + 1e-12
    out = dict(dz=(re.mean() - rc.mean()) / s, draw=re.mean() - rc.mean())
    for k, f in mk.items():
        c, e = f(Zc), f(Ze)
        out[f'dz_{k}'] = (e.mean() - c.mean()) / (c.std() + 1e-12)
    return out, rc, re


def subject_table(F, model, beh):
    W, b0 = np.asarray(model['ridge']['coef'], float), float(model['ridge']['intercept'])
    scale = model['display']['variance_matching']['scale']
    rows = []
    for sub, (ns, sd) in F.items():
        fw, rc, re = _dz(ns, sd, W, b0)
        bw, rc2, re2 = _dz(sd, ns, W, b0)
        h = len(ns) // 2
        wn, _, _ = _dz(ns[:h], ns[h:], W, b0)
        ws, _, _ = _dz(sd[:h], sd[h:], W, b0)
        al_f, zmax_f = _alarm(rc, re)
        al_b, zmax_b = _alarm(rc2, re2)
        r = dict(subject=sub, n_win_ns=len(ns), n_win_sd=len(sd), dz=fw['dz'], dperclos=scale * fw['draw'],
                 dz_reverse=bw['dz'], dz_within_ns=wn['dz'], dz_within_sd=ws['dz'],
                 alarm_sd_after_ns=al_f, alarm_ns_after_sd=al_b, zmax_sd_after_ns=zmax_f, zmax_ns_after_sd=zmax_b)
        r.update({f'dz_{k}': fw[f'dz_{k}'] for k in MARKERS})
        b = beh.loc[sub]
        r['order'] = b.SessionOrder
        for c in BEHAVIOUR:
            r[f'd_{c}'] = b[f'{c}_SD'] - b[f'{c}_NS']
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- statistics
def _one_sample(x, alternative):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    lo, hi = bootstrap_ci(x)
    return dict(n=len(x), mean=x.mean(), median=np.median(x), ci_lo=lo, ci_hi=hi, frac_pos=(x > 0).mean(),
                p=float(stats.wilcoxon(x, alternative=alternative).pvalue))


def summarise(S):
    res = {'primary': _one_sample(S.dz, 'greater'), 'dperclos': _one_sample(S.dperclos, 'greater')}
    for k in MARKERS:
        res[f'marker_{k}'] = _one_sample(S[f'dz_{k}'], 'two-sided')
    res['within_ns'] = _one_sample(S.dz_within_ns, 'two-sided')
    res['within_sd'] = _one_sample(S.dz_within_sd, 'two-sided')
    g = {o: S[S.order == o].dz for o in ('NS->SD', 'SD->NS')}
    res['order'] = dict(n_ns_sd=len(g['NS->SD']), n_sd_ns=len(g['SD->NS']),
                        mean_ns_sd=g['NS->SD'].mean(), mean_sd_ns=g['SD->NS'].mean(),
                        condition=(g['NS->SD'].mean() + g['SD->NS'].mean()) / 2,
                        second_recording=(g['NS->SD'].mean() - g['SD->NS'].mean()) / 2,
                        p_ns_sd=float(stats.wilcoxon(g['NS->SD'], alternative='greater').pvalue),
                        p_sd_ns=float(stats.wilcoxon(g['SD->NS'], alternative='greater').pvalue),
                        p_group_diff=float(stats.mannwhitneyu(g['NS->SD'], g['SD->NS']).pvalue))
    # post hoc (added after the first results; not pre-declared): medians, robust to the few |dz| > 5 subjects
    res['posthoc'] = dict(median_ns_sd=g['NS->SD'].median(), median_sd_ns=g['SD->NS'].median(),
                          pos_ns_sd=(g['NS->SD'] > 0).mean(), pos_sd_ns=(g['SD->NS'] > 0).mean(),
                          n_abs_gt5=int((S.dz.abs() > 5).sum()),
                          p_between_vs_within_ns=float(stats.wilcoxon(S.dz, S.dz_within_ns).pvalue),
                          p_within_sd_vs_ns=float(stats.wilcoxon(S.dz_within_sd, S.dz_within_ns).pvalue))
    cor = []
    for c, name in BEHAVIOUR.items():
        m = S[f'd_{c}'].notna()
        rho, p = stats.spearmanr(S.dz[m], S[f'd_{c}'][m], alternative='greater')
        dx = S[f'd_{c}'][m]
        cor.append(dict(measure=name, n=int(m.sum()), mean_change=dx.mean(),
                        p_change=float(stats.wilcoxon(dx[dx != 0]).pvalue) if (dx != 0).sum() > 5 else np.nan,
                        rho=rho, p=p))
    C = pd.DataFrame(cor)
    C['p_holm'] = holm(C.p.values)
    res['correlations'] = C.to_dict('records')
    b = int((S.alarm_sd_after_ns & ~S.alarm_ns_after_sd).sum())
    c = int((~S.alarm_sd_after_ns & S.alarm_ns_after_sd).sum())
    res['alarm'] = dict(n=len(S), sd_after_ns=int(S.alarm_sd_after_ns.sum()), ns_after_sd=int(S.alarm_ns_after_sd.sum()),
                        only_forward=b, only_reverse=c,
                        p_mcnemar=float(stats.binomtest(b, b + c, 0.5, alternative='greater').pvalue) if b + c else 1.0)
    return res


# ----------------------------------------------------------------------------- report
def _f(v, d=2):
    return f'{v:.{d}f}'


def _p(p):
    return f'{p:.2g}' if p >= 1e-3 else f'{p:.1e}'


def external_report(out_dir, root=DS, model_path=MODEL_PATH):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = json.loads(Path(model_path).read_text(encoding='utf-8'))
    beh = pd.read_csv(Path(root) / 'participants.tsv', sep='\t', na_values='n/a').set_index('participant_id')
    allres, tabs = {}, []
    for v in VARIANTS:
        F = load_features(v, root)
        S = subject_table(F, model, beh)
        S.insert(0, 'variant', v)
        tabs.append(S)
        allres[v] = summarise(S)
        print(f'{v}: n {len(S)}  dz mean {S.dz.mean():.2f} median {S.dz.median():.2f}  '
              f'p {allres[v]["primary"]["p"]:.2g}  frac>0 {allres[v]["primary"]["frac_pos"]:.2f}')
    S = pd.concat(tabs)
    S.to_csv(out_dir / 'external_ds004902_subjects.csv', index=False)
    (out_dir / 'external_ds004902.json').write_text(json.dumps(allres, indent=1, default=float), encoding='utf-8')
    L = ['# External validation: OpenNeuro ds004902 (sleep deprivation, eyes-open rest)', '',
         f'Model `{Path(model_path).name}` applied unchanged; electrodes {" ".join(GREEDY8)}. '
         'Per subject the normal-sleep (NS) recording is the 5-min calibration and the sleep-deprived (SD) '
         'recording is evaluated. dz = change of the mean model output in SDs of the NS output '
         '(the unit of the relative alarm rule; positive = more drowsy). Analysis fixed before the results '
         '(report/external_datasets.md).', '',
         '## Main result', '',
         '| pre-processing | n | dz mean [95% CI] | median | share > 0 | p (one-sided) | dPERCLOS (VM units) |',
         '|---|---|---|---|---|---|---|']
    for v, name in VARIANTS.items():
        r, q = allres[v]['primary'], allres[v]['dperclos']
        L.append(f'| {name} | {r["n"]} | {_f(r["mean"])} [{_f(r["ci_lo"])}, {_f(r["ci_hi"])}] | {_f(r["median"])} | '
                 f'{100 * r["frac_pos"]:.0f}% | {_p(r["p"])} | {_f(q["mean"], 3)} |')
    L += ['', '## References (same calibration; two-sided p)', '',
          '| pre-processing | quantity | mean | median | share > 0 | p |', '|---|---|---|---|---|---|']
    for v, name in VARIANTS.items():
        for k, lab in [(f'marker_{m}', f'mean {m} DE, 8 electrodes') for m in MARKERS] + \
                      [('within_ns', 'Ridge, NS 1st half -> 2nd half'), ('within_sd', 'Ridge, SD 1st half -> 2nd half')]:
            r = allres[v][k]
            L.append(f'| {name} | {lab} | {_f(r["mean"])} | {_f(r["median"])} | {100 * r["frac_pos"]:.0f}% | {_p(r["p"])} |')
    L += ['', '## Session order (dz, SD - NS)', '',
          '| pre-processing | NS->SD: n, mean, p | SD->NS: n, mean, p | condition effect | second-recording effect | p (groups differ) |',
          '|---|---|---|---|---|---|']
    for v, name in VARIANTS.items():
        o = allres[v]['order']
        L.append(f'| {name} | {o["n_ns_sd"]}, {_f(o["mean_ns_sd"])}, {_p(o["p_ns_sd"])} | '
                 f'{o["n_sd_ns"]}, {_f(o["mean_sd_ns"])}, {_p(o["p_sd_ns"])} | {_f(o["condition"])} | '
                 f'{_f(o["second_recording"])} | {_p(o["p_group_diff"])} |')
    L += ['', '## Post hoc (not pre-declared): medians and drift', '',
          '| pre-processing | median dz NS->SD / SD->NS | share > 0 NS->SD / SD->NS | subjects with abs(dz) > 5 | '
          'SD-vs-NS change vs. NS within-recording drift (p) | SD vs. NS within-recording drift (p) |',
          '|---|---|---|---|---|---|']
    for v, name in VARIANTS.items():
        h = allres[v]['posthoc']
        L.append(f'| {name} | {_f(h["median_ns_sd"])} / {_f(h["median_sd_ns"])} | {100 * h["pos_ns_sd"]:.0f}% / '
                 f'{100 * h["pos_sd_ns"]:.0f}% | {h["n_abs_gt5"]} | {_p(h["p_between_vs_within_ns"])} | '
                 f'{_p(h["p_within_sd_vs_ns"])} |')
    L += ['', '## dz vs. change in behaviour (Spearman, one-sided > 0, Holm over 4)', '',
          '| pre-processing | measure | n | mean change SD - NS (p) | rho | p | p (Holm) |', '|---|---|---|---|---|---|---|']
    for v, name in VARIANTS.items():
        for c in allres[v]['correlations']:
            L.append(f'| {name} | {c["measure"]} | {c["n"]} | {_f(c["mean_change"])} ({_p(c["p_change"])}) | '
                     f'{_f(c["rho"])} | {_p(c["p"])} | {_p(c["p_holm"])} |')
    L += ['', '## Relative alarm (alpha 0.8, k 4, m 8) on a 5-min recording', '',
          '| pre-processing | SD after NS calibration | NS after SD calibration (control) | only forward / only reverse | p (exact McNemar) |',
          '|---|---|---|---|---|']
    for v, name in VARIANTS.items():
        a = allres[v]['alarm']
        L.append(f'| {name} | {a["sd_after_ns"]}/{a["n"]} | {a["ns_after_sd"]}/{a["n"]} | '
                 f'{a["only_forward"]} / {a["only_reverse"]} | {_p(a["p_mcnemar"])} |')
    (out_dir / 'external_ds004902.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'-> {out_dir / "external_ds004902.md"}')
    return allres
