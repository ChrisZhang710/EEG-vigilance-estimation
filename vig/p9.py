"""
P9 (2026-12-01): analyses asked by the second mock review (report/mock_review_2026-12-01.md) for the CIBM manuscript.

  python run_all.py p9 --date 2026-11-23   -> runs/<date>/p9_alarm_latency.csv, p9_alarm_latency.json, p9_nosmooth.csv,
                                              p9_cao_circular.json, p9.md
  python run_all.py paper                  -> report/generated/tab_alarm_latency.tex, tab_deep_settings.tex,
                                              p9.tex (macros \\rv{key})

All choices fixed before running; nothing here changes an earlier number.
  A. Alarm latency (M5). SEED-VIG, real time, Ridge-8 with the deployed relative rule at the nested operating point of
     P1-7 (alpha, k, m chosen on the other 20 subjects), events PERCLOS >= 0.70 (P1-7). An event counts as detected
     "within L s" if the first trigger of the original detection window [onset - 64 s, offset) comes at most L s after
     the onset (early triggers count, as in the main protocol); L = 30, 60, 120 s, plus the full window. False alarms as
     in P1-7 (independent of L). Controls, each 200 draws:
       circular shift  the session's trigger train shifted circularly inside the monitored time (t >= 38), the same
                       draws as P8 (seed 20261130, same order), so the full-window value is P8's 35%;
       same count      the session's number of triggers placed uniformly at random in t >= 38, the same draws as
                       P1-7b (seed 20261124, same order), so the full-window value is P1-7b's 36%.
     Test: per subject with events, detection rate of the deployed rule vs. the subject's mean over the circular-shift
     draws, one-sided Wilcoxon (as P8), Holm over the four columns; L = 60 s is the pre-declared primary column.
  B. Unsmoothed correlation. The saved outputs were smoothed by the causal EMA chosen in each fold's inner CV (alpha 0.9
     for Ridge-8 in every fold); inverting that EMA exactly (vig.alarms.un_ema, per session) gives the output with
     alpha = 0 and every other setting (electrodes, lambda) unchanged. Per-subject r with PERCLOS after the calibration,
     smoothed vs. unsmoothed, two-sided Wilcoxon, Holm over {real time, offline}.
  C. Deep-model settings: one table, every entry read from the code (vig/models.py, vig/experiment.py, vig/data.py,
     vig/prepare.py, vig/cbramod.py, vig/labram.py) or from the runs' exp.json (chosen epochs).
  E. Cao 2019 circular-shift surrogate for the alarm: every P6-2 alarm system (relative rule at the operating point
     chosen on the other 26 people), 200 draws, seed 20261201; per person with events, detection vs. the circular mean,
     two-sided Wilcoxon, Holm over the systems (the family of P6-2's random-alarm tests). Table 7 uses Ridge on our
     eight electrodes; its one-sided test is reported as for SEED-VIG.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .constants import CALIB_WINDOWS
from .metrics import holm, pearson

LAT = (30, 60, 120)
COLS = [f'{L}' for L in LAT] + ['full']
N_DRAW = 200
SEED_CIRC, SEED_RAND, SEED_CAO = 20261130, 20261124, 20261201


def _wil(x, alternative='two-sided'):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(stats.wilcoxon(x, alternative=alternative).pvalue) if np.any(x != 0) else 1.0


def _first_delays(events, trig):
    """Per event: delay (s) of the first trigger in [onset - TOL, offset), NaN if none; false-alarm count."""
    from .alarms import TOL, WIN_S
    d = []
    for s, e in events:
        w = trig[(trig >= s - TOL) & (trig < e)]
        d.append((w[0] - s) * WIN_S if len(w) else np.nan)
    fa = sum(1 for t in trig if not any(s - TOL <= t < e + TOL for s, e in events))
    return np.array(d, float), fa


def _counts(delays):
    """-> detected within each L and in the full window."""
    ok = np.isfinite(delays)
    return [int(np.sum(ok & (delays <= L))) for L in LAT] + [int(ok.sum())]


# ----------------------------------------------------------------------------- A. alarm latency
def alarm_latency(out_dir):
    from .alarms import alarm_triggers, nested_operating_point, sweep, true_events, WIN_S
    from .p8 import _alarm_inputs
    out_dir = Path(out_dir)
    meta, S = _alarm_inputs(out_dir, ['Ridge-8'])
    op = nested_operating_point(sweep(S, 'Ridge-8', 'rel', 'abs')).set_index('subject')
    ev = {s['session']: true_events(s['y'], 'abs') for s in S}
    trig = {}
    for s in S:
        r = op.loc[s['subject']]
        trig[s['session']] = alarm_triggers(s['raw']['Ridge-8'], 'rel', r.alpha, r.level, int(r.m))[0]
    subs = sorted(op.index)
    hours = {q: sum((len(s['y']) - CALIB_WINDOWS) * WIN_S / 3600 for s in S if s['subject'] == q) for q in subs}
    n_ev = {q: sum(len(ev[s['session']]) for s in S if s['subject'] == q) for q in subs}

    def per_subject(trains):
        """trains: {session: triggers} -> {subject: [det_30, det_60, det_120, det_full, fa]}"""
        out = {q: np.zeros(5) for q in subs}
        for s in S:
            d, fa = _first_delays(ev[s['session']], trains[s['session']])
            out[s['subject']] += np.array(_counts(d) + [fa], float)
        return out

    real = per_subject(trig)
    # circular shift: same draws, same order as vig.p8.alarm_analyses
    rng = np.random.default_rng(SEED_CIRC)
    circ = {q: np.zeros(5) for q in subs}
    circ_pooled = []
    for _ in range(N_DRAW):
        tr = {}
        for s in S:
            t_ = trig[s['session']]
            T_mon = len(s['y']) - CALIB_WINDOWS
            tr[s['session']] = np.sort(CALIB_WINDOWS + (t_ - CALIB_WINDOWS + rng.integers(1, T_mon)) % T_mon)
        ps = per_subject(tr)
        tot = sum(ps.values())
        circ_pooled.append(tot)
        for q in subs:
            circ[q] += ps[q] / N_DRAW
    circ_pooled = np.array(circ_pooled)                                   # [draws, 5]
    # same count, uniformly at random: same draws, same order as vig.alarms_extra.run_extra (kind 'abs')
    rng = np.random.default_rng(SEED_RAND)
    rand = {q: np.zeros(5) for q in subs}
    for s in S:
        acc = np.zeros(5)
        for _ in range(N_DRAW):
            t_ = np.sort(rng.choice(np.arange(CALIB_WINDOWS, len(s['y'])), len(trig[s['session']]), replace=False))
            d, fa = _first_delays(ev[s['session']], t_)
            acc += np.array(_counts(d) + [fa], float)
        rand[s['subject']] += acc / N_DRAW
    N, H = sum(n_ev.values()), sum(hours.values())
    rows = []
    for name, D in (('deployed', real), ('circular', circ), ('random', rand)):
        tot = sum(D.values())
        rows.append(dict(system=name, **{f'det_{c}': tot[i] / N for i, c in enumerate(COLS)}, fa_h=tot[4] / H))
    rows.append(dict(system='circular_q95', **{f'det_{c}': float(np.quantile(circ_pooled[:, i] / N, 0.95))
                                                for i, c in enumerate(COLS)},
                     fa_h=float(np.quantile(circ_pooled[:, 4] / H, 0.95))))
    A = pd.DataFrame(rows)
    # per-subject tests (subjects with events), deployed vs. circular mean
    k = [q for q in subs if n_ev[q] > 0]
    tests = []
    for i, c in enumerate(COLS):
        a = np.array([real[q][i] / n_ev[q] for q in k])
        b = np.array([circ[q][i] / n_ev[q] for q in k])
        tests.append(dict(column=c, deployed=float(a.mean()), circular=float(b.mean()), n=len(k),
                          better=int(np.sum(a > b)), worse=int(np.sum(a < b)), p=_wil(a - b, 'greater'),
                          p_pooled=float((1 + np.sum(circ_pooled[:, i] >= sum(real.values())[i])) / (1 + N_DRAW))))
    for t, ph in zip(tests, holm([t['p'] for t in tests])):
        t['p_holm'] = float(ph)
    T = pd.DataFrame(tests)
    A.to_csv(out_dir / 'p9_alarm_latency.csv', index=False)
    T.to_csv(out_dir / 'p9_alarm_latency_tests.csv', index=False)
    per = pd.DataFrame([dict(subject=q, n_ev=n_ev[q], hours=hours[q], alpha=op.loc[q, 'alpha'], k=op.loc[q, 'level'],
                             m=int(op.loc[q, 'm']), **{f'det_{c}': real[q][i] for i, c in enumerate(COLS)},
                             fa=real[q][4], **{f'circ_{c}': circ[q][i] for i, c in enumerate(COLS)},
                             **{f'rand_{c}': rand[q][i] for i, c in enumerate(COLS)}) for q in subs])
    per.to_csv(out_dir / 'p9_alarm_latency_subjects.csv', index=False)
    js = dict(n_events=int(N), n_subjects_with_events=len(k), hours=H,
              check_full_det_vs_p1_7=float(sum(op.det) / sum(op.n_ev)))
    (out_dir / 'p9_alarm_latency.json').write_text(json.dumps(js, indent=1))
    return A, T, js


# ----------------------------------------------------------------------------- B. unsmoothed r
def nosmooth(out_dir, runs=('Ridge-8',)):
    from .alarms import un_ema
    from .data import load_meta
    out_dir = Path(out_dir)
    meta = load_meta()
    rows, tests = [], []
    for mode in ('realtime', 'offline'):
        for run in runs:
            d = out_dir / f'{mode}__{run}'
            if not (d / 'predictions.npz').exists():
                continue
            z = np.load(d / 'predictions.npz')
            out, mask = np.asarray(z['out'], float), z['mask']
            info = json.loads((d / 'exp.json').read_text())
            raw = np.full(len(out), np.nan)
            for sess in np.unique(meta['session']):
                i = np.where(meta['session'] == sess)[0]
                i = i[np.argsort(meta['t'][i])]
                a = info['folds'][str(int(meta['subject'][i[0]]))]['alpha'] or 0.0
                raw[i] = un_ema(out[i], a)
            y = meta['perclos'].astype(float)
            per = []
            for q in np.unique(meta['subject'][mask]):
                m = mask & (meta['subject'] == q)
                per.append(dict(mode=mode, run=run, subject=int(q), r_smooth=pearson(out[m], y[m]),
                                r_raw=pearson(raw[m], y[m])))
            P = pd.DataFrame(per)
            rows.append(P)
            alphas = sorted({str(v['alpha']) for v in info['folds'].values()})
            tests.append(dict(mode=mode, run=run, r_smooth=P.r_smooth.mean(), r_raw=P.r_raw.mean(),
                              smooth_better=int((P.r_smooth > P.r_raw).sum()), n=len(P),
                              p=_wil((P.r_smooth - P.r_raw).values), ema_alpha=', '.join(alphas)))
    T = pd.DataFrame(tests)
    if len(T):
        T['p_holm'] = holm(T.p.values)
        pd.concat(rows).to_csv(out_dir / 'p9_nosmooth_subjects.csv', index=False)
    T.to_csv(out_dir / 'p9_nosmooth.csv', index=False)
    return T


# ----------------------------------------------------------------------------- E. Cao circular-shift surrogate
def cao_circular(out_dir):
    """Every alarm system of P6-2 (same family as its 'det_rate vs random' tests): triggers recomputed from the saved
    per-person operating point (checked against cao_alarm_subjects.csv), circularly shifted inside the monitored time,
    200 draws. Tests per person with events: detection vs. the person's circular mean, two-sided Wilcoxon, Holm over the
    systems (as the P6-2 random-alarm family); the one-sided test of the deployed system (Ridge, our eight electrodes)
    is reported as for SEED-VIG."""
    import ast
    import os
    from .alarms import alarm_triggers, score_session
    from .cao_data import CALIB, load_meta
    from .cao_report import _sessions
    from .metrics import paired_wilcoxon
    out_dir = Path(out_dir)
    cdir = out_dir / os.environ.get('VIG_CAO_SUB', 'cao')
    f = cdir / 'cao_alarm_subjects.csv'
    if not f.exists():
        return None
    P_all = pd.read_csv(f)
    meta = load_meta()
    sess = _sessions(meta)
    rng = np.random.default_rng(SEED_CAO)
    res, rows = {}, []
    for system in dict.fromkeys(P_all.system):
        if system == 'Time on task':
            run, rule = None, 'time'
        else:
            base, mt = system.split('-', 1)
            run, rule = (f'realtime__{system}' if base == 'Ridge' else f'realtime__{system}-reg'), 'rel'
            if not (cdir / run / 'predictions.npz').exists():
                continue
        raw = np.load(cdir / run / 'predictions.npz')['raw'] if run else None
        P = P_all[P_all.system == system].set_index('subject')
        trig, det_chk = {}, {}
        for s in sess:
            a, k, m = ast.literal_eval(P.loc[s['subject'], 'setting'])
            x = raw[s['idx']] if run else np.zeros(len(s['idx']))
            tr = alarm_triggers(x, rule, a, k, int(m))[0]
            trig[s['session']] = tr[tr >= CALIB]
            det_chk[s['subject']] = det_chk.get(s['subject'], 0) + score_session(s['ev'], trig[s['session']], None)[0]
        same = all(det_chk[q] == P.loc[q, 'det'] for q in det_chk)
        subs = sorted(det_chk)
        circ = {q: 0.0 for q in subs}
        pooled = []
        N = int(P.n_ev.sum())
        for _ in range(N_DRAW):
            tot = 0
            for s in sess:
                t_ = trig[s['session']]
                T_mon = len(s['idx']) - CALIB
                sh = np.sort(CALIB + (t_ - CALIB + rng.integers(1, T_mon)) % T_mon) if len(t_) else t_
                d = score_session(s['ev'], sh, None)[0]
                tot += d
                circ[s['subject']] += d / N_DRAW
            pooled.append(tot / N)
        k = [q for q in subs if P.loc[q, 'n_ev'] > 0]
        a = np.array([P.loc[q, 'det'] / P.loc[q, 'n_ev'] for q in k])
        b = np.array([circ[q] / P.loc[q, 'n_ev'] for q in k])
        real = float(P.det.sum() / N)
        rows.append(dict(system=system, det=real, circular_mean=float(np.mean(pooled)),
                         circular_q95=float(np.quantile(pooled, 0.95)), random_same_count=float(P.rand_det.sum() / N),
                         n=len(k), better=int(np.sum(a > b)), worse=int(np.sum(a < b)),
                         p=paired_wilcoxon(a, b), p_one_sided=_wil(a - b, 'greater'),
                         p_pooled=float((1 + np.sum(np.array(pooled) >= real)) / (1 + N_DRAW)),
                         triggers_reproduce_p6_2=bool(same)))
    T = pd.DataFrame(rows)
    T['p_holm'] = holm(T.p.values)
    T.to_csv(out_dir / 'p9_cao_circular.csv', index=False)
    r = T[T.system == 'Ridge-ours8'].iloc[0]
    js = dict(real_det=r.det, circular_mean=r.circular_mean, circular_q95=r.circular_q95, p_pooled=r.p_pooled,
              p_subjects=r.p, p_subjects_one_sided=r.p_one_sided, p_holm=r.p_holm, n_subjects_with_events=int(r.n),
              random_same_count=r.random_same_count, n_events=int(P_all[P_all.system == 'Ridge-ours8'].n_ev.sum()),
              all_triggers_reproduce_p6_2=bool(T.triggers_reproduce_p6_2.all()))
    js = {k_: (float(v) if isinstance(v, (np.floating, float)) else v) for k_, v in js.items()}
    (out_dir / 'p9_cao_circular.json').write_text(json.dumps(js, indent=1))
    return T, js


def p9_all(out_dir):
    out_dir = Path(out_dir)
    md = ['# P9: analyses for the second mock review (2026-12-01)\n']
    A, T, js = alarm_latency(out_dir)
    md += ['## A. Alarm detection by latency (SEED-VIG, real time, Ridge-8 relative, nested operating point)\n',
           A.to_markdown(index=False, floatfmt='.3f'), '', T.to_markdown(index=False, floatfmt='.3g'), '',
           '```\n' + json.dumps(js, indent=1) + '\n```', '']
    N = nosmooth(out_dir)
    md += ['## B. Unsmoothed correlation (EMA alpha = 0, everything else unchanged)\n',
           N.to_markdown(index=False, floatfmt='.3g'), '']
    C = cao_circular(out_dir)
    if C is not None:
        md += ['## E. Cao 2019: alarm vs. circular-shift surrogate (Holm over the P6-2 alarm systems)\n',
               C[0].to_markdown(index=False, floatfmt='.3g'), '', '```\n' + json.dumps(C[1], indent=1) + '\n```', '']
    (out_dir / 'p9.md').write_text('\n'.join(md), encoding='utf-8')
    print(f'P9 -> {out_dir / "p9.md"}')
    print('\n'.join(md))
