"""
Per-user alarm threshold on Cao 2019 (next step 1 of the summary; TODO P3 "警示門檻個人化").

The deployed relative rule (EMA 0.8 > calibration mean + k * calibration SD for m = 8 windows, k = 4) tracks RT
but detects only 6% of the drowsy episodes on Cao 2019. This analysis asks which way of setting the threshold
per user / per task fixes that. It is a follow-up to the post hoc results (the window AUC of 0.74 was already
known), so the methods and the selection rule are fixed here, before running, and every choice that uses labels
is made leave-one-subject-out (LOSO, 27 folds) on the other subjects:

  M0  deployed          k = 4 on the 5-min calibration SD, no tuning.
  M1  task k            k chosen on the other 26 subjects: highest pooled detection with <= 1 false alarm/h
                        (FA_BUDGET; if no k meets it, the k with the fewest false alarms). Needs labels from the
                        task, none from the user.
  M2  own spread        label-free per user: the SD is the user's own output SD over everything seen so far
                        (causal, expanding from the start), instead of the 5-min calibration SD; k chosen as M1.
  M3  feedback          start at k0 and raise k by delta after each false alarm (the user dismisses an alarm
                        while not drowsy: one bit of feedback per alarm); (k0, delta) chosen as M1.
  M4  labelled start    the first 30 min of each session are labelled (lane-departure RTs, like a few PVT blocks);
                        k_user = the smallest k in the grid with no false alarm in [5, 30) min; if every k gives a
                        false alarm, the largest k. Evaluated from 30 min on.

Evaluation: the existing episode definition and scoring (local RT > 2.5 RT0 or a miss; merged episodes >= 8
windows; detected if a trigger falls in [start - 8, end); false alarm otherwise), alpha 0.8, m 8, re-arm 38.
Two periods: from the end of the calibration (M0-M3) and from 30 min (M0-M4, same windows for all). Control: random
triggers, same count per session (50 draws). Per-subject detection rate (subjects with >= 1 episode) and false
alarms/h; paired Wilcoxon over subjects vs M0 (two-sided), Holm over the methods within each period.
Primary model: A (deployed file), CPz reference. Sensitivity: the mastoid reference.

  python run_all.py alarmadapt --date 2026-11-23     # needs runs/<date>/cao2019_traces.npz (run_all.py cao)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .alarms import FA_BUDGET, MIN_LEN, REARM, TOL, WIN_S, merge, runs_of, score_session, ema
from .constants import CALIB_WINDOWS
from .deploy import ALARM
from .metrics import holm

ALPHA, M = ALARM['alpha'], ALARM['m']
K_GRID = tuple(np.round(np.arange(0.0, 6.01, 0.25), 2))
K0_GRID = (0.5, 1.0, 1.5, 2.0, 3.0)
DELTA_GRID = (0.25, 0.5, 1.0)
LAB_MIN = 30.0                                   # labelled start for M4 (min)
T30 = int(LAB_MIN * 60 / WIN_S)
VARIANTS = ('A_cpz', 'A_mastoid')
N_RAND = 50


def simulate(raw, sd_t, k, events=None, delta=0.0, start=CALIB_WINDOWS):
    """Relative rule with a per-window SD and, if delta > 0, k += delta after each false alarm."""
    sig = ema(raw, ALPHA)
    c = raw[:CALIB_WINDOWS]
    mu = c.mean()
    run, last, prev, trig = 0, -10 ** 9, False, []
    for t in range(len(raw)):
        run = run + 1 if sig[t] > mu + k * sd_t[t] else 0
        act = run >= M and t >= start
        if act and (not prev or t - last >= REARM):
            trig.append(t)
            last = t
            if delta and not any(s - TOL <= t < e + TOL for s, e in events):
                k += delta
        prev = act
    return np.array(trig, int)


def sd_calib(raw):
    return np.full(len(raw), raw[:CALIB_WINDOWS].std() + 1e-12)


def sd_expanding(raw):
    n = np.arange(1, len(raw) + 1)
    m1 = np.cumsum(raw) / n
    m2 = np.cumsum(raw ** 2) / n
    sd = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
    sd[:CALIB_WINDOWS] = raw[:CALIB_WINDOWS].std()
    return sd + 1e-12


def episodes(dr, start):
    d = dr.copy()
    d[:start] = False
    return [r for r in merge(runs_of(d)) if r[1] - r[0] >= MIN_LEN]


def load(out_dir, variant):
    Z = np.load(Path(out_dir) / 'cao2019_traces.npz')
    S = pd.read_csv(Path(out_dir) / 'external_cao2019_sessions.csv')
    S = S[S.variant == variant]
    return [dict(session=r.session, subject=r.subject, raw=Z[f'{variant}|{r.session}|raw'],
                 dr=Z[f'{variant}|{r.session}|drowsy'].astype(bool)) for r in S.itertuples()]


def score(sess_list, trig_fn, start):
    """Per-subject totals for one rule; trig_fn(session) -> triggers (only those >= start are kept)."""
    per = {}
    for s in sess_list:
        ev = episodes(s['dr'], start)
        trig = trig_fn(s)
        trig = trig[trig >= start]
        d, fa, dl = score_session(ev, trig, None)
        p = per.setdefault(s['subject'], dict(n_ev=0, det=0, fa=0, hours=0.0, n_trig=0, delays=[]))
        p['n_ev'] += len(ev); p['det'] += d; p['fa'] += fa; p['n_trig'] += len(trig)
        p['hours'] += (len(s['raw']) - start) * WIN_S / 3600; p['delays'] += dl
    return per


def pooled(per, subjects):
    t = {k: sum(per[s][k] for s in subjects) for k in ('n_ev', 'det', 'fa', 'hours')}
    return t['det'] / max(t['n_ev'], 1), t['fa'] / t['hours']


def choose(cands, per_by_cand, subjects):
    """Highest pooled detection with <= FA_BUDGET FA/h on `subjects`; else fewest FA/h. Ties: first candidate
    (the grids run from sensitive to strict for k, so ties keep the more sensitive setting)."""
    best, ok = None, False
    for c in cands:
        det, fa = pooled(per_by_cand[c], subjects)
        good = fa <= FA_BUDGET
        key = (good, det if good else -fa)
        if best is None or key > best[0]:
            best = (key, c)
    return best[1]


def rand_control(sess_list, trig_counts, start, rng):
    per = {}
    for s in sess_list:
        ev = episodes(s['dr'], start)
        n = trig_counts[s['session']]
        d = fa = 0.0
        if n:
            pool = np.arange(start, len(s['raw']))
            r = [score_session(ev, np.sort(rng.choice(pool, min(n, len(pool)), replace=False)), None)[:2]
                 for _ in range(N_RAND)]
            d, fa = np.mean(r, 0)
        p = per.setdefault(s['subject'], dict(n_ev=0, det=0.0, fa=0.0, hours=0.0))
        p['n_ev'] += len(ev); p['det'] += d; p['fa'] += fa
        p['hours'] += (len(s['raw']) - start) * WIN_S / 3600
    return per


def run_variant(out_dir, variant):
    sess = load(out_dir, variant)
    subjects = sorted({s['subject'] for s in sess})
    sd_c = {s['session']: sd_calib(s['raw']) for s in sess}
    sd_e = {s['session']: sd_expanding(s['raw']) for s in sess}
    ev_cal = {s['session']: episodes(s['dr'], CALIB_WINDOWS) for s in sess}
    rows, chosen = [], []
    rng = np.random.default_rng(7)
    for period, start in (('calib', CALIB_WINDOWS), ('t30', T30)):
        # candidate tables (per subject) for the LOSO choices
        P1 = {k: score(sess, lambda s, k=k: simulate(s['raw'], sd_c[s['session']], k), start) for k in K_GRID}
        P2 = {k: score(sess, lambda s, k=k: simulate(s['raw'], sd_e[s['session']], k), start) for k in K_GRID}
        P3 = {(k0, d): score(sess, lambda s, k0=k0, d=d: simulate(s['raw'], sd_c[s['session']], k0,
                                                                  ev_cal[s['session']], d), start)
              for k0 in K0_GRID for d in DELTA_GRID}
        methods = {'M0': {}, 'M1': {}, 'M2': {}, 'M3': {}}
        for subj in subjects:
            others = [x for x in subjects if x != subj]
            k1 = choose(K_GRID, P1, others)
            k2 = choose(K_GRID, P2, others)
            c3 = choose(list(P3), P3, others)
            chosen.append(dict(variant=variant, period=period, subject=subj, k1=k1, k2=k2, k0=c3[0], delta=c3[1]))
            methods['M1'][subj] = P1[k1][subj]
            methods['M2'][subj] = P2[k2][subj]
            methods['M3'][subj] = P3[c3][subj]
        P0 = score(sess, lambda s: simulate(s['raw'], sd_c[s['session']], ALARM['k']), start)
        methods['M0'] = {s: P0[s] for s in subjects}
        if period == 't30':
            def m4(s):
                sd = sd_c[s['session']]
                ev = episodes(s['dr'], CALIB_WINDOWS)
                kk = K_GRID[-1]
                for k in K_GRID:
                    tr = simulate(s['raw'], sd, k)
                    tr = tr[tr < T30]
                    if score_session([e for e in ev if e[0] < T30], tr, None)[1] == 0:
                        kk = k
                        break
                s['_k4'] = kk
                return simulate(s['raw'], sd, kk)
            methods['M4'] = score(sess, m4, start)
            chosen += [dict(variant=variant, period=period, subject=s['subject'], session=s['session'],
                            k4=s['_k4']) for s in sess]
        for name, per in methods.items():
            for subj, p in per.items():
                rows.append(dict(variant=variant, period=period, method=name, subject=subj, **{
                    k: v for k, v in p.items() if k != 'delays'},
                    delays=';'.join(str(int(x)) for x in p['delays'])))
        # per-session trigger counts for the random controls: recompute each method's triggers per session
        trig_n = {}
        for name in methods:
            trig_n[name] = {}
        for s in sess:
            sid = s['session']; subj = s['subject']
            ch = next(c for c in chosen if c.get('period') == period and c['subject'] == subj and 'k1' in c
                      and c['variant'] == variant)
            tr = {'M0': simulate(s['raw'], sd_c[sid], ALARM['k']),
                  'M1': simulate(s['raw'], sd_c[sid], ch['k1']),
                  'M2': simulate(s['raw'], sd_e[sid], ch['k2']),
                  'M3': simulate(s['raw'], sd_c[sid], ch['k0'], ev_cal[sid], ch['delta'])}
            if period == 't30':
                tr['M4'] = simulate(s['raw'], sd_c[sid], s['_k4'])
            for name, t in tr.items():
                trig_n[name][sid] = int((t >= start).sum())
        for name in methods:
            per = rand_control(sess, trig_n[name], start, rng)
            for subj, p in per.items():
                rows.append(dict(variant=variant, period=period, method=name + '-rand', subject=subj, **p))
    return pd.DataFrame(rows), pd.DataFrame(chosen)


def summarise(R):
    out = []
    for (v, period), g in R.groupby(['variant', 'period']):
        piv = {}
        for meth, h in g.groupby('method'):
            h = h.set_index('subject')
            det_rate = (h.det / h.n_ev).where(h.n_ev > 0)
            fa_h = h.fa / h.hours
            piv[meth] = (det_rate, fa_h)
            dl = [float(x) for x in ';'.join(h.delays.dropna().astype(str)).split(';') if x] \
                if 'delays' in h else []
            out.append(dict(variant=v, period=period, method=meth,
                            pooled_det=h.det.sum() / max(h.n_ev.sum(), 1), pooled_fa_h=h.fa.sum() / h.hours.sum(),
                            subj_det=float(det_rate.mean()), subj_fa_h=float(fa_h.mean()),
                            n_subj_ev=int((h.n_ev > 0).sum()), delay_med=float(np.median(dl)) if dl else np.nan,
                            trig_h=float(h.n_trig.sum() / h.hours.sum()) if 'n_trig' in h and h.n_trig.notna().all()
                            else np.nan))
        # tests
        tests = []
        for meth in [m for m in piv if not m.endswith('-rand') and m != 'M0']:
            for what, i in (('det', 0), ('fa', 1)):
                a, b = piv[meth][i], piv['M0'][i]
                d = (a - b).dropna()
                p = stats.wilcoxon(d).pvalue if (d != 0).sum() >= 1 else 1.0
                tests.append((meth, what, 'M0', p, float(d.mean())))
            a, b = piv[meth][0], piv[meth + '-rand'][0]
            d = (a - b).dropna()
            p = stats.wilcoxon(d, alternative='greater').pvalue if (d != 0).sum() >= 1 else 1.0
            tests.append((meth, 'det', 'rand', p, float(d.mean())))
        ph = holm([t[3] for t in tests])
        for t, h in zip(tests, ph):
            for o in out:
                if o['variant'] == v and o['period'] == period and o['method'] == t[0]:
                    o[f'p_{t[1]}_vs_{t[2]}'] = t[3]
                    o[f'pholm_{t[1]}_vs_{t[2]}'] = float(h)
                    o[f'diff_{t[1]}_vs_{t[2]}'] = t[4]
    return pd.DataFrame(out)


def alarm_adapt_report(out_dir):
    out_dir = Path(out_dir)
    Rs, Cs = [], []
    for v in VARIANTS:
        R, C = run_variant(out_dir, v)
        Rs.append(R); Cs.append(C)
        print(f'alarm_adapt {v}: done', flush=True)
    R, C = pd.concat(Rs), pd.concat(Cs)
    R.to_csv(out_dir / 'alarm_adapt_subjects.csv', index=False)
    C.to_csv(out_dir / 'alarm_adapt_chosen.csv', index=False)
    T = summarise(R)
    T.to_csv(out_dir / 'alarm_adapt_summary.csv', index=False)
    info = dict(k_grid=list(K_GRID), k0_grid=list(K0_GRID), delta_grid=list(DELTA_GRID), fa_budget=FA_BUDGET,
                lab_min=LAB_MIN, chosen={v: {p: dict(
                    k1=C[(C.variant == v) & (C.period == p)].k1.dropna().describe().to_dict(),
                    k2=C[(C.variant == v) & (C.period == p)].k2.dropna().describe().to_dict(),
                    k0=C[(C.variant == v) & (C.period == p)].k0.dropna().value_counts().to_dict(),
                    delta=C[(C.variant == v) & (C.period == p)].delta.dropna().value_counts().to_dict(),
                    k4=C[(C.variant == v) & (C.period == p)].get('k4', pd.Series(dtype=float)).dropna()
                    .describe().to_dict()) for p in ('calib', 't30')} for v in VARIANTS})
    (out_dir / 'alarm_adapt.json').write_text(json.dumps(dict(info=info, summary=T.to_dict('records')),
                                                          indent=1, default=float), encoding='utf-8')
    lines = ['# Per-user alarm threshold (Cao 2019)', '']
    cols = ['variant', 'period', 'method', 'pooled_det', 'pooled_fa_h', 'subj_det', 'subj_fa_h', 'delay_med',
            'pholm_det_vs_M0', 'pholm_fa_vs_M0', 'pholm_det_vs_rand']
    lines.append(T[[c for c in cols if c in T]].to_markdown(index=False, floatfmt='.3g'))
    (out_dir / 'alarm_adapt.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(T[[c for c in cols if c in T]].to_string())
    return T
