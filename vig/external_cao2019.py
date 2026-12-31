"""
External validation on Cao et al. 2019 (Sci Data 6:19): 26 people, 61 sessions (62 files, one of them a copy) of ~90-min sustained-attention
driving with lane-departure events every 5-10 s; pre-processed release (figshare 7666055: 1-50 Hz FIR, AAR,
A1/A2 mastoid reference). Tests what ds004902 could not: tracking WITHIN a session and the alarm.

  python run_all.py cao --date 2026-11-23           # data in data/external/cao2019/data/*.set

Analysis fixed before looking at the data (report/external_datasets.md):
  * RT per trial = first response onset (253) after a deviation onset (251/252), before the next deviation;
    no response = missing for correlations, drowsy for events.
  * label per 8-s window: median RT of the trials with onset within +-45 s of the window centre.
  * model A (primary): the deployed model file unchanged, CPz re-reference, the 3 missing electrodes as means of
    neighbours (POZ=(PZ+OZ)/2, PO4=(P4+O2)/2, P2=(PZ+P4)/2); first 38 windows = calibration; display EMA 0.9.
    model B: Ridge retrained on SEED-VIG with the 10 shared electrodes (same procedure as deploy.train_final).
    sensitivity: model A with the mastoid reference as released.
  * tracking: per-session Spearman(output, log local RT) for windows after the calibration; per-subject mean;
    one-sided Wilcoxon > 0 (n = 27). References: time vs log RT; partial rho with the linear time trend removed;
    trial level (last complete window before each deviation).
  * alarm: RT0 = median RT in the first 10 min; drowsy window = local RT > 2.5 RT0 or a missed response within
    +-45 s; episodes merged / filtered as in P1-7; deployed relative rule (alpha 0.8, k 4, m 8, re-arm 38), no
    tuning; control = random triggers, same count per session (200 draws).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

from .alarms import merge, runs_of, score_session, alarm_triggers, MIN_LEN, WIN_S
from .constants import BANDS, CALIB_WINDOWS, DATA
from .deploy import ALARM, MODEL_PATH, window_de
from .external_ds004902 import read_set
from .metrics import bootstrap_ci, holm

ROOT_DATA = DATA / 'external' / 'cao2019' / 'data'
SHARED10 = ['FT7', 'FT8', 'T7', 'T8', 'TP7', 'TP8', 'PZ', 'O1', 'OZ', 'O2']
ALIAS = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}
APPROX = {'POZ': ('PZ', 'OZ'), 'PO4': ('P4', 'O2'), 'P2': ('PZ', 'P4')}
HALF = 45.0                       # s, half width of the RT label window
BASE_MIN = 10.0                   # min, RT baseline
DROWSY = 2.5                      # x RT0
N_RAND = 200
VARIANTS = {'A_cpz': ('model A (deployed), CPz', 'A', 'cpz'),
            'A_mastoid': ('model A (deployed), mastoid ref.', 'A', 'mastoid'),
            'B_cpz': ('model B (10 shared electrodes), CPz', 'B', 'cpz')}


# ----------------------------------------------------------------------------- reading
def _events(path):
    from scipy import io as sio
    from types import SimpleNamespace
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    E = m['EEG'] if 'EEG' in m else SimpleNamespace(**m)
    ev = np.atleast_1d(E.event)
    typ = np.array([str(e.type).strip() for e in ev])
    lat = np.array([float(e.latency) for e in ev]) - 1          # EEGLAB latencies are 1-based samples
    return typ, lat


def trials(typ, lat, fs):
    """-> DataFrame onset_s, rt_s (nan = no response)."""
    dev = np.where(np.isin(typ, ['251', '252']))[0]
    resp = lat[typ == '253']
    rows = []
    for j, i in enumerate(dev):
        nxt = lat[dev[j + 1]] if j + 1 < len(dev) else np.inf
        r = resp[(resp > lat[i]) & (resp < nxt)]
        rows.append(dict(onset_s=lat[i] / fs, rt_s=(r[0] - lat[i]) / fs if len(r) else np.nan))
    return pd.DataFrame(rows)


def channels_for(data, labels, model_channels, ref):
    up = [ALIAS.get(l.upper(), l.upper()) for l in labels]
    x = data
    if ref == 'cpz':
        x = x - x[:, [up.index('CPZ')]]
    cols = []
    for c in model_channels:
        if c in up:
            cols.append(x[:, up.index(c)])
        else:
            a, b = APPROX[c]
            cols.append(0.5 * (x[:, up.index(a)] + x[:, up.index(b)]))
    return np.stack(cols, 1)


def session_features(path, model_channels, ref):
    data, labels, fs = read_set(path)
    x = channels_for(data, labels, model_channels, ref)
    n = int(round(8 * fs))
    k = len(x) // n
    F = np.stack([window_de(x[i * n:(i + 1) * n], fs) for i in range(k)])
    return F, fs


# ----------------------------------------------------------------------------- per session
def predict(F, model):
    W, b0 = np.asarray(model['ridge']['coef'], float), float(model['ridge']['intercept'])
    c = F[:CALIB_WINDOWS]
    return ((F - c.mean(0)) / (c.std(0) + 1e-6) * W).sum((1, 2)) + b0


def ema(x, a):
    return signal.lfilter([1 - a], [1, -a], x, zi=[a * x[0]])[0]


def labels(T, n_win):
    centre = (np.arange(n_win) + 0.5) * WIN_S
    lrt = np.full(n_win, np.nan)
    miss = np.zeros(n_win, bool)
    on, rt = T.onset_s.values, T.rt_s.values
    for w, c in enumerate(centre):
        sel = (on >= c - HALF) & (on < c + HALF)
        if sel.any():
            v = rt[sel]
            miss[w] = np.isnan(v).any()
            if np.isfinite(v).any():
                lrt[w] = np.nanmedian(v)
    return lrt, miss


def _partial_spearman(a, b, t):
    ra, rb, rt = (stats.rankdata(v) for v in (a, b, t))
    res = lambda v: v - np.polyval(np.polyfit(rt, v, 1), rt)
    return stats.pearsonr(res(ra), res(rb))[0]


def analyse_session(F, T, model, rng):
    raw = predict(F, model)
    disp = ema(raw, model['display']['ema_alpha'])
    n = len(F)
    lrt, miss = labels(T, n)
    ok = np.isfinite(lrt) & (np.arange(n) >= CALIB_WINDOWS)
    t = np.arange(n, dtype=float)
    out = dict(n_win=n, n_trials=len(T), miss_rate=float(T.rt_s.isna().mean()),
               rho=stats.spearmanr(disp[ok], np.log(lrt[ok]))[0],
               rho_time=stats.spearmanr(t[ok], np.log(lrt[ok]))[0],
               rho_partial=_partial_spearman(disp[ok], np.log(lrt[ok]), t[ok]))
    # trial level: last complete window before the deviation onset
    w = np.floor(T.onset_s.values / WIN_S).astype(int) - 1
    sel = (w >= CALIB_WINDOWS) & (w < n) & T.rt_s.notna().values
    out['rho_trial'] = stats.spearmanr(disp[w[sel]], np.log(T.rt_s.values[sel]))[0] if sel.sum() > 10 else np.nan
    # alarm
    base = T[(T.onset_s < BASE_MIN * 60) & T.rt_s.notna()].rt_s
    rt0 = float(base.median()) if len(base) else np.nan
    drowsy = ((lrt > DROWSY * rt0) | miss) & (np.arange(n) >= CALIB_WINDOWS)
    events = [r for r in merge(runs_of(drowsy)) if r[1] - r[0] >= MIN_LEN]
    trig, act = alarm_triggers(raw, 'rel', ALARM['alpha'], ALARM['k'], ALARM['m'])
    det, fa, delays = score_session(events, trig, act)
    rd = []
    if len(trig):
        for _ in range(N_RAND):
            rt_ = np.sort(rng.choice(np.arange(CALIB_WINDOWS, n), len(trig), replace=False))
            rd.append(score_session(events, rt_, act)[:2])
    rd = np.array(rd) if rd else np.zeros((1, 2))
    out.update(rt0=rt0, n_events=len(events), detected=det, fa=fa, n_trig=len(trig),
               delays=';'.join(str(d) for d in delays), hours=(n - CALIB_WINDOWS) * WIN_S / 3600,
               rand_det=float(rd[:, 0].mean()), rand_fa=float(rd[:, 1].mean()),
               frac_drowsy=float(drowsy[CALIB_WINDOWS:].mean()))
    return out


# ----------------------------------------------------------------------------- driver
def model_b(cache):
    cache = Path(cache)
    if cache.exists():
        return json.loads(cache.read_text(encoding='utf-8'))
    from .deploy import train_final
    m = train_final(path=None, channels=SHARED10)
    cache.write_text(json.dumps(m, indent=1), encoding='utf-8')
    return m


def run(out_dir, root=ROOT_DATA):
    out_dir = Path(out_dir)
    models = {'A': json.loads(Path(MODEL_PATH).read_text(encoding='utf-8')),
              'B': model_b(out_dir / 'cao2019_modelB_shared10.json')}
    from .cao_data import files as recordings                    # without the duplicated recording of the release
    files = recordings(root)
    rows, traces = [], {}
    for f in files:
        typ, lat = _events(f)
        for v, (name, mk, ref) in VARIANTS.items():
            F, fs = session_features(f, models[mk]['channels'], ref)
            T = trials(typ, lat, fs)
            r = analyse_session(F, T, models[mk], np.random.default_rng(0))
            lrt, miss = labels(T, len(F))
            base = T[(T.onset_s < BASE_MIN * 60) & T.rt_s.notna()].rt_s.median()
            traces[f'{v}|{f.stem}|raw'] = predict(F, models[mk])
            traces[f'{v}|{f.stem}|drowsy'] = ((lrt > DROWSY * base) | miss)
            r.update(variant=v, session=f.stem, subject=f.stem.split('_')[0],
                     platform='motion' if f.stem.endswith('m') else 'static', fs=fs)
            rows.append(r)
        print(f'{f.stem}: {len(T)} trials, {rows[-3]["n_win"]} windows, rho A {rows[-3]["rho"]:.2f}', flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(out_dir / 'external_cao2019_sessions.csv', index=False)
    np.savez_compressed(out_dir / 'cao2019_traces.npz', **traces)
    return S


# ----------------------------------------------------------------------------- post hoc (after the first results)
POST_KS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
POST_MS = (4, 8)


def posthoc(out_dir, S):
    """Not pre-declared. Why does the deployed alarm fail here? (i) the relative rule over k and m, against a
    random alarm with the same number of triggers; (ii) window-level AUC of the calibration-z-scored output
    (EMA 0.8) for drowsy vs. other windows after the calibration, per session, averaged per subject."""
    Z = np.load(Path(out_dir) / 'cao2019_traces.npz')
    rng = np.random.default_rng(1)
    rows, aucs = [], []
    for v in VARIANTS:
        sess = S[S.variant == v][['session', 'subject']].values
        for k in POST_KS:
            for m in POST_MS:
                det = nev = fa = trig_n = rdet = rfa = 0
                hours = 0.0
                for name, subj in sess:
                    raw, dr = Z[f'{v}|{name}|raw'], Z[f'{v}|{name}|drowsy'].copy()
                    dr[:CALIB_WINDOWS] = False
                    ev = [r for r in merge(runs_of(dr)) if r[1] - r[0] >= MIN_LEN]
                    trig, act = alarm_triggers(raw, 'rel', ALARM['alpha'], k, m)
                    d, f_, _ = score_session(ev, trig, act)
                    det += d; nev += len(ev); fa += f_; trig_n += len(trig)
                    hours += (len(raw) - CALIB_WINDOWS) * WIN_S / 3600
                    if len(trig):
                        rr = [score_session(ev, np.sort(rng.choice(np.arange(CALIB_WINDOWS, len(raw)), len(trig),
                                                                    replace=False)), act)[:2] for _ in range(50)]
                        rr = np.mean(rr, 0)
                        rdet += rr[0]; rfa += rr[1]
                rows.append(dict(variant=v, k=k, m=m, det_rate=det / max(nev, 1), fa_h=fa / hours,
                                 trig_h=trig_n / hours, rand_det_rate=rdet / max(nev, 1), rand_fa_h=rfa / hours))
        from sklearn.metrics import roc_auc_score
        for name, subj in sess:
            raw, dr = Z[f'{v}|{name}|raw'], Z[f'{v}|{name}|drowsy']
            sig = ema(raw, ALARM['alpha'])
            c = raw[:CALIB_WINDOWS]
            z = ((sig - c.mean()) / (c.std() + 1e-12))[CALIB_WINDOWS:]
            y = dr[CALIB_WINDOWS:]
            if 0 < y.sum() < len(y):
                aucs.append(dict(variant=v, session=name, subject=subj, auc=roc_auc_score(y, z),
                                 z_drowsy=float(np.median(z[y])), z_other=float(np.median(z[~y]))))
    P = pd.DataFrame(rows)
    A = pd.DataFrame(aucs)
    P.to_csv(Path(out_dir) / 'external_cao2019_posthoc_alarm.csv', index=False)
    A.to_csv(Path(out_dir) / 'external_cao2019_posthoc_auc.csv', index=False)
    out = {}
    for v in VARIANTS:
        g = A[A.variant == v].groupby('subject')[['auc', 'z_drowsy', 'z_other']].mean()
        out[v] = dict(auc=_one(g.auc - 0.5, 'greater'), auc_mean=float(g.auc.mean()),
                      z_drowsy=float(g.z_drowsy.median()), z_other=float(g.z_other.median()), n=int(len(g)))
    return P, out


def _one(x, alt):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    lo, hi = bootstrap_ci(x)
    return dict(n=len(x), mean=x.mean(), median=np.median(x), ci_lo=lo, ci_hi=hi, frac_pos=(x > 0).mean(),
                p=float(stats.wilcoxon(x, alternative=alt).pvalue))


def summarise(S):
    res = {}
    for v in VARIANTS:
        s = S[S.variant == v]
        g = s.groupby('subject')[['rho', 'rho_time', 'rho_partial', 'rho_trial']].mean()
        r = {k: _one(g[k], 'greater' if k != 'rho_time' else 'two-sided') for k in g}
        r['model_vs_time_p'] = float(stats.wilcoxon(g.rho, g.rho_time).pvalue)
        a = s.groupby('subject')[['n_events', 'detected', 'fa', 'hours', 'rand_det', 'rand_fa', 'n_trig']].sum()
        has = a[a.n_events > 0]
        det_rate = has.detected / has.n_events
        rand_rate = has.rand_det / has.n_events
        delays = [float(d) for x in s.delays.dropna().astype(str) for d in x.split(';') if d not in ('', 'nan')]
        r['alarm'] = dict(n_events=int(a.n_events.sum()), detected=int(a.detected.sum()),
                          det_rate=float(a.detected.sum() / max(a.n_events.sum(), 1)),
                          fa_h=float(a.fa.sum() / a.hours.sum()),
                          rand_det_rate=float(a.rand_det.sum() / max(a.n_events.sum(), 1)),
                          rand_fa_h=float(a.rand_fa.sum() / a.hours.sum()),
                          delay_median_s=float(np.median(delays)) if delays else np.nan,
                          n_subjects_with_events=int(len(has)),
                          p_vs_random=float(stats.wilcoxon(det_rate, rand_rate).pvalue) if (det_rate != rand_rate).any() else 1.0,
                          trig_per_h=float(a.n_trig.sum() / a.hours.sum()))
        r['by_platform'] = {p: float(s[s.platform == p].rho.mean()) for p in ('motion', 'static')}
        res[v] = r
    A = S[S.variant == 'A_cpz'].groupby('subject').rho.mean()
    B = S[S.variant == 'B_cpz'].groupby('subject').rho.mean()
    M = S[S.variant == 'A_mastoid'].groupby('subject').rho.mean()
    res['A_vs_B_p'] = float(stats.wilcoxon(A, B).pvalue)
    res['A_vs_mastoid_p'] = float(stats.wilcoxon(A, M).pvalue)
    s = S[S.variant == 'A_cpz']
    res['data'] = dict(sessions=int(len(s)), subjects=int(s.subject.nunique()), trials=int(s.n_trials.sum()),
                       miss_rate=float(s.miss_rate.mean()), minutes_median=float(np.median(s.n_win) * WIN_S / 60),
                       frac_drowsy=float(s.frac_drowsy.mean()), rt0_median=float(s.rt0.median()))
    return res


def example_trace(S, out_dir, root=ROOT_DATA):
    """Per-window trace of the session whose model-A rho is closest to the median (for the figure)."""
    s = S[S.variant == 'A_cpz'].dropna(subset=['rho'])
    name = s.loc[(s.rho - s.rho.median()).abs().idxmin(), 'session']
    f = next(p for p in Path(root).rglob(f'{name}.set') if p.is_file())
    model = json.loads(Path(MODEL_PATH).read_text(encoding='utf-8'))
    typ, lat = _events(f)
    F, fs = session_features(f, model['channels'], 'cpz')
    T = trials(typ, lat, fs)
    raw = predict(F, model)
    lrt, miss = labels(T, len(F))
    trig, act = alarm_triggers(raw, 'rel', ALARM['alpha'], ALARM['k'], ALARM['m'])
    base = T[(T.onset_s < BASE_MIN * 60) & T.rt_s.notna()].rt_s.median()
    pd.DataFrame(dict(t_min=(np.arange(len(F)) + 0.5) * WIN_S / 60, display=ema(raw, model['display']['ema_alpha']),
                      local_rt=lrt, missed=miss, alarm_active=act, trigger=np.isin(np.arange(len(F)), trig),
                      rt0=base, session=name)).to_csv(out_dir / 'external_cao2019_example.csv', index=False)


def _f(v, d=2):
    return f'{v:.{d}f}'


def _p(p):
    return f'{p:.2g}' if p >= 1e-3 else f'{p:.1e}'


def cao_report(out_dir, root=ROOT_DATA):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = run(out_dir, root)
    R = summarise(S)
    example_trace(S, out_dir, root)
    P, R['posthoc_auc'] = posthoc(out_dir, S)
    R['posthoc_alarm'] = P.to_dict('records')
    (out_dir / 'external_cao2019.json').write_text(json.dumps(R, indent=1, default=float), encoding='utf-8')
    d = R['data']
    L = ['# External validation: Cao et al. 2019 (90-min driving, lane-departure reaction times)', '',
         f'{d["sessions"]} sessions, {d["subjects"]} subjects, {d["trials"]} lane-departure trials '
         f'(no response in {100 * d["miss_rate"]:.1f}%), median {d["minutes_median"]:.0f} min per session, '
         f'median baseline RT {d["rt0_median"]:.2f} s; {100 * d["frac_drowsy"]:.0f}% of the monitored windows are "drowsy" '
         f'(local RT > {DROWSY} x baseline or a missed response). Analysis fixed before the data '
         '(report/external_datasets.md). rho: per-session Spearman between the model output and log local RT, '
         'averaged per subject.', '',
         '## Tracking (per-subject mean of per-session rho)', '',
         '| model | rho mean [95% CI] | share > 0 | p (one-sided) | rho time vs RT | model vs time (p) | '
         'partial rho, time removed (p) | trial-level rho (p) | motion / static |', '|---|---|---|---|---|---|---|---|---|']
    for v, (name, _, _) in VARIANTS.items():
        r = R[v]
        L.append(f'| {name} | {_f(r["rho"]["mean"])} [{_f(r["rho"]["ci_lo"])}, {_f(r["rho"]["ci_hi"])}] | '
                 f'{100 * r["rho"]["frac_pos"]:.0f}% | {_p(r["rho"]["p"])} | {_f(r["rho_time"]["mean"])} | '
                 f'{_p(r["model_vs_time_p"])} | {_f(r["rho_partial"]["mean"])} ({_p(r["rho_partial"]["p"])}) | '
                 f'{_f(r["rho_trial"]["mean"])} ({_p(r["rho_trial"]["p"])}) | '
                 f'{_f(r["by_platform"]["motion"])} / {_f(r["by_platform"]["static"])} |')
    L += ['', f'Model A vs B (rho, two-sided): p = {_p(R["A_vs_B_p"])}; CPz vs mastoid reference: p = {_p(R["A_vs_mastoid_p"])}.',
          '', '## Alarm (deployed relative rule, no tuning)', '',
          '| model | episodes detected | FA/h | median delay (s) | triggers/h | random, same count: detected, FA/h | p vs random (subjects) |',
          '|---|---|---|---|---|---|---|']
    for v, (name, _, _) in VARIANTS.items():
        a = R[v]['alarm']
        L.append(f'| {name} | {a["detected"]}/{a["n_events"]} ({100 * a["det_rate"]:.0f}%) | {_f(a["fa_h"])} | '
                 f'{a["delay_median_s"]:.0f} | {_f(a["trig_per_h"])} | {100 * a["rand_det_rate"]:.0f}%, {_f(a["rand_fa_h"])} | '
                 f'{_p(a["p_vs_random"])} (n={a["n_subjects_with_events"]}) |')
    L += ['', '## Post hoc (not pre-declared): why the alarm fails', '',
          'Window-level AUC of the calibration-z-scored output (EMA 0.8) for drowsy vs. other windows '
          '(per session, mean per subject; p: one-sided Wilcoxon AUC > 0.5) and the median z in each group:', '',
          '| model | AUC | p | median z, drowsy / other windows |', '|---|---|---|---|']
    for v, (name, _, _) in VARIANTS.items():
        a = R['posthoc_auc'][v]
        L.append(f'| {name} | {_f(a["auc_mean"])} | {_p(a["auc"]["p"])} | {_f(a["z_drowsy"])} / {_f(a["z_other"])} |')
    L += ['', 'Relative rule over k and m (alpha 0.8), pooled over sessions, against random triggers at the same count:', '',
          '| model | k | m | detected | FA/h | triggers/h | random: detected, FA/h |', '|---|---|---|---|---|---|---|']
    for r in R['posthoc_alarm']:
        L.append(f'| {VARIANTS[r["variant"]][0]} | {r["k"]:g} | {r["m"]} | {100 * r["det_rate"]:.0f}% | {_f(r["fa_h"])} | '
                 f'{_f(r["trig_h"])} | {100 * r["rand_det_rate"]:.0f}%, {_f(r["rand_fa_h"])} |')
    (out_dir / 'external_cao2019.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    return R
