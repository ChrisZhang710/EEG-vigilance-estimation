"""
P6-2 report: scores, tests, alarms and the frontal analysis of the full protocol inside Cao 2019 (vig/cao_bench.py).

  cao_bench_report(out_dir)            -> runs/<date>/cao/cao_*.csv, cao_report.md     (python run_all.py caobench)
  cao_assets(S_seedvig, out_dir, plt)  -> report/generated/tab_cao_bench.tex, tab_cao_montage.tex, tab_replication.tex,
                                          tab_cao_frontal.tex, cao.tex (macros \\cao{...}); figures cao_topo.pdf,
                                          cao_montage.pdf                              (python run_all.py paper)
Statistics (plan): paired Wilcoxon over the 27 people, Holm within each family:
  (a) electrode sets: reference ours8 (Ridge for r / CCC / RMSE, LR for macro-F1 / bal. acc.), one family per
      condition x metric; (b) models: reference Ridge / LR on the same electrodes (ours8, all30); (c) equivalence:
      Ridge-ours8 / LR-ours8 vs. the deep models with the P6-1 margins (vig.equiv.paired).
Scores per person over all of that person's sessions (as SEED-VIG subjects 4 and 5), labelled windows after the
calibration. Regression target: log local RT (higher = slower = more drowsy).
Alarms (real time, regression outputs before the EMA): relative rule; operating point (alpha, k, m) chosen on the other
26 people (highest pooled detection with <= 1 false alarm/h, as P1-7); events = local RT > 2.5 RT0 or a miss, merged
(>= 64 s); control = random triggers with the same count per session (200 draws) and time on task.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .cao_bench import MONTAGES, experiments
from .cao_data import ALL, CACHE, CALIB, CH30, POW_BANDS, load_meta
from .metrics import holm, paired_wilcoxon, reg_scores, scores

REG_M, CLS_M = ('r', 'ccc', 'rmse'), ('macroF1', 'balAcc')
MT_ORDER = ['ours8', 'cao8', 'frontal', 'frontal-noFp', 'unicorn-default', 'all30']
A_ALPHAS, A_KS, A_MS = (0.0, 0.5, 0.8, 0.9), (0.5, 1.0, 1.5, 2.0, 3.0, 4.0), (4, 8, 15)
A_TIMES = tuple(range(75, 900, 75))
FA_BUDGET, N_RAND = 1.0, 200
REGIONS = {'frontopolar': ['FP1', 'FP2'], 'frontal': ['F7', 'F3', 'FZ', 'F4', 'F8'],
           'temporal': ['FT7', 'FT8', 'T7', 'T8', 'TP7', 'TP8'], 'posterior': ['P3', 'PZ', 'P4', 'O1', 'OZ', 'O2']}


# ----------------------------------------------------------------------------- scoring
def load_runs(cdir):
    R = {}
    for e in experiments():
        p = Path(cdir) / e.name / 'predictions.npz'
        if p.exists():
            z = np.load(p)
            R[e.name] = (e, z['out'], z['raw'], z['mask'])
    return R


def score(meta, R):
    S, L = {}, {}
    y, lab, subj = meta['perclos'], meta['label'], meta['subject']
    for name, (e, out, raw, mask) in R.items():
        base = name.split('__', 1)[1]
        res = {}
        for s in np.unique(subj[mask]):
            m = mask & (subj == s)
            if e.task == 'reg':
                res[int(s)] = reg_scores(out[m], y[m])
            else:
                res[int(s)] = scores(np.argmax(out[m], 1), lab[m])
        (L if e.block == 'leakage' else S)[(e.mode, base) if e.block != 'leakage' else base] = res
    # baselines per LOSO fold: chance / majority (classes), training mean (regression)
    rng = np.random.default_rng(0)
    from .splits import outer_splits
    valid_c = (lab >= 0) & (meta['t'] >= CALIB); valid_r = np.isfinite(y) & (meta['t'] >= CALIB)
    ch, mj, mn = {}, {}, {}
    for s, tr, te in outer_splits(subj):
        f = np.bincount(lab[tr][lab[tr] >= 0], minlength=3) / (lab[tr] >= 0).sum()
        tc = te[valid_c[te]]
        sims = [scores(rng.choice(3, len(tc), p=f), lab[tc]) for _ in range(200)]
        ch[int(s)] = {k: float(np.mean([x[k] for x in sims])) for k in sims[0]}
        mj[int(s)] = scores(np.full(len(tc), np.argmax(f)), lab[tc])
        tr_ = tr[np.isfinite(y[tr])]; tt = te[valid_r[te]]
        mn[int(s)] = {'rmse': float(np.sqrt(np.mean((y[tt] - y[tr_].mean()) ** 2)))}
    for mode in ('offline', 'realtime'):
        S[(mode, 'Chance')], S[(mode, 'Majority')], S[(mode, 'Mean')] = ch, mj, mn
    for (mode, n), sc in S.items():
        for s_, v in sc.items():
            if 'rmse' in v and n != 'Mean':
                v['skill'] = 1 - v['rmse'] / mn[s_]['rmse']
    return S, L


def tests(S):
    rows = []

    def fam(name, mode, ref, others, metrics):
        for m in metrics:
            block = []
            for o in others:
                a, b = S.get((mode, ref)), S.get((mode, o))
                if a is None or b is None:
                    continue
                k = sorted(set(a) & set(b))
                xa = np.array([a[i][m] for i in k]); xb = np.array([b[i][m] for i in k])
                d = xa - xb
                block.append(dict(family=name, mode=mode, metric=m, A=ref, B=o, n=len(k), mean_A=xa.mean(),
                                  mean_B=xb.mean(), A_better=int((d < 0).sum() if m == 'rmse' else (d > 0).sum()),
                                  p=paired_wilcoxon(xa, xb)))
            for r, ph in zip(block, holm([r['p'] for r in block])):
                r['p_holm'] = ph
            rows.extend(block)
    for mode in ('realtime', 'offline'):
        fam('electrodes (Ridge)', mode, 'Ridge-ours8', [f'Ridge-{m}' for m in MT_ORDER[1:]], REG_M)
        fam('electrodes (LR)', mode, 'LR-ours8', [f'LR-{m}' for m in MT_ORDER[1:]], CLS_M)
        for mt in ('ours8', 'all30'):
            fam(f'models {mt} (Ridge)', mode, f'Ridge-{mt}',
                [f'Ridge-{mt}-VM', f'EEGNet-{mt}-reg', f'Conformer-{mt}-reg', f'Probe-{mt}-reg'], REG_M)
            fam(f'models {mt} (LR)', mode, f'LR-{mt}', [f'EEGNet-{mt}-cls', f'Conformer-{mt}-cls', f'Probe-{mt}-cls'],
                CLS_M)
        # P9-M fatigue / vigilance networks: own family, so the P6-2 families (and Table 8) are unchanged
        fam('P9 fatigue networks ours8 (Ridge)', mode, 'Ridge-ours8',
            ['VIGNet-ours8-reg', 'ICNN-ours8-reg'], REG_M)
        fam('baselines (Ridge)', mode, 'Ridge-ours8', ['Mean'], ('rmse',))
        fam('baselines (LR)', mode, 'LR-ours8', ['Chance', 'Majority'], CLS_M)
    # offline vs real time, Ridge / LR ours8
    for ref, ms in (('Ridge-ours8', ('r',)), ('LR-ours8', ('macroF1',))):
        for m in ms:
            a, b = S.get(('offline', ref)), S.get(('realtime', ref))
            if a and b:
                k = sorted(set(a) & set(b))
                xa = np.array([a[i][m] for i in k]); xb = np.array([b[i][m] for i in k])
                rows.append(dict(family='offline vs real time', mode='both', metric=m, A=f'{ref} (offline)',
                                 B=f'{ref} (real time)', n=len(k), mean_A=xa.mean(), mean_B=xb.mean(),
                                 A_better=int((xa > xb).sum()), p=paired_wilcoxon(xa, xb), p_holm=paired_wilcoxon(xa, xb)))
    return pd.DataFrame(rows)


def equivalence(S):
    from .equiv import paired
    rows = []
    for mode in ('realtime', 'offline'):
        for lab, run in (('EEGNet', 'EEGNet-ours8'), ('EEG-Conformer', 'Conformer-ours8'), ('CBraMod probe', 'Probe-ours8')):
            for ref, task, ms in (('Ridge-ours8', 'reg', REG_M), ('LR-ours8', 'cls', CLS_M)):
                a, b = S.get((mode, ref)), S.get((mode, f'{run}-{task}'))
                if a is None or b is None:
                    continue
                for m in ms:
                    rows.append(dict(mode=mode, reference=ref, model=lab, metric=m, **paired(a, b, m)))
    E = pd.DataFrame(rows)
    if len(E):
        for col in ('p_tost', 'p_noninf'):
            E[col + '_holm'] = np.nan
            for _, g in E.groupby(['mode', 'reference', 'metric']):
                E.loc[g.index, col + '_holm'] = holm(g[col].to_numpy())
    return E


# ----------------------------------------------------------------------------- alarms
def _sessions(meta):
    from .alarm_adapt import episodes
    out = []
    for s in np.unique(meta['session']):
        m = np.where(meta['session'] == s)[0]
        out.append(dict(session=int(s), subject=int(meta['subject'][m[0]]), idx=m,
                        ev=episodes(meta['event'][m].astype(bool), CALIB)))
    return out


def _trig(raw, alpha, k, m, rule='rel'):
    from .alarms import alarm_triggers
    return alarm_triggers(raw, rule, alpha, k, m)[0]


def alarms(meta, R):
    from .alarms import score_session, WIN_S
    sess = _sessions(meta)
    systems = {f'Ridge-{mt}': f'realtime__Ridge-{mt}' for mt in MT_ORDER}
    systems.update({f'{a}-{mt}': f'realtime__{a}-{mt}-reg' for a in ('EEGNet', 'Conformer', 'Probe')
                    for mt in ('ours8', 'all30')})
    rng = np.random.default_rng(0)
    rows, per_sub = [], []
    subs = sorted({s['subject'] for s in sess})
    for sysname, run in list(systems.items()) + [('Time on task', None)]:
        if run is not None and run not in R:
            continue
        raw = R[run][2] if run else None
        grid = [(a, k, m) for a in A_ALPHAS for k in A_KS for m in A_MS] if run else [(0, T, 1) for T in A_TIMES]
        # per setting, per subject totals
        tot = {}
        for g in grid:
            d = {}
            for s in sess:
                x = raw[s['idx']] if run else np.zeros(len(s['idx']))
                tr = _trig(x, *g, rule='rel' if run else 'time')
                tr = tr[tr >= CALIB]
                det, fa, dl = score_session(s['ev'], tr, None)
                p = d.setdefault(s['subject'], dict(n_ev=0, det=0, fa=0, hours=0.0, delays=[], trig={}))
                p['n_ev'] += len(s['ev']); p['det'] += det; p['fa'] += fa; p['delays'] += dl
                p['hours'] += (len(s['idx']) - CALIB) * WIN_S / 3600; p['trig'][s['session']] = tr
            tot[g] = d
        for s_ in subs:
            others = [o for o in subs if o != s_]
            best = None
            for g in grid:
                n_ev = sum(tot[g][o]['n_ev'] for o in others); det = sum(tot[g][o]['det'] for o in others)
                fa_h = sum(tot[g][o]['fa'] for o in others) / sum(tot[g][o]['hours'] for o in others)
                key = (fa_h <= FA_BUDGET, det / max(n_ev, 1) if fa_h <= FA_BUDGET else -fa_h)
                if best is None or key > best[0]:
                    best = (key, g)
            g = best[1]
            p = tot[g][s_]
            rd, rf = [], []
            for s in [x for x in sess if x['subject'] == s_]:
                n = len(p['trig'][s['session']])
                pool = np.arange(CALIB, len(s['idx']))
                r = [score_session(s['ev'], np.sort(rng.choice(pool, min(n, len(pool)), replace=False)), None)[:2]
                     for _ in range(N_RAND)] if n else [(0, 0)]
                rd.append(np.mean([x[0] for x in r])); rf.append(np.mean([x[1] for x in r]))
            per_sub.append(dict(system=sysname, subject=s_, setting=str(g), n_ev=p['n_ev'], det=p['det'], fa=p['fa'],
                                hours=p['hours'], det_rate=p['det'] / p['n_ev'] if p['n_ev'] else np.nan,
                                fa_h=p['fa'] / p['hours'], rand_det=float(np.sum(rd)), rand_fa=float(np.sum(rf)),
                                rand_det_rate=float(np.sum(rd)) / p['n_ev'] if p['n_ev'] else np.nan,
                                delays=';'.join(str(x) for x in p['delays'])))
    P = pd.DataFrame(per_sub)
    for sysname, g in P.groupby('system', sort=False):
        dl = [float(x) for v in g.delays for x in str(v).split(';') if x not in ('', 'nan')]
        rows.append(dict(system=sysname, n_events=int(g.n_ev.sum()), detected=int(g.det.sum()),
                         det_rate=g.det.sum() / g.n_ev.sum(), fa_h=g.fa.sum() / g.hours.sum(),
                         rand_det_rate=g.rand_det.sum() / g.n_ev.sum(), rand_fa_h=g.rand_fa.sum() / g.hours.sum(),
                         delay_median_s=float(np.median(dl)) if dl else np.nan,
                         settings=', '.join(f'{k}: {v}' for k, v in Counter(g.setting).most_common(3))))
    A = pd.DataFrame(rows)
    # tests: each system vs. Ridge-ours8 (detection over people with events; FA/h), and each system vs. its random control
    T = []
    ref = P[P.system == 'Ridge-ours8'].set_index('subject')
    for metric in ('det_rate', 'fa_h'):
        block = []
        for sysname, g in P.groupby('system', sort=False):
            if sysname == 'Ridge-ours8' or ref.empty:
                continue
            g = g.set_index('subject')
            k = [s for s in ref.index if s in g.index and (metric != 'det_rate' or ref.loc[s, 'n_ev'] > 0)]
            block.append(dict(metric=metric, A='Ridge-ours8', B=sysname, n=len(k),
                              p=paired_wilcoxon(ref.loc[k, metric].values, g.loc[k, metric].values)))
        for r, ph in zip(block, holm([r['p'] for r in block])):
            r['p_holm'] = ph
        T += block
    block = []
    for sysname, g in P.groupby('system', sort=False):
        g = g[g.n_ev > 0]
        block.append(dict(metric='det_rate vs random', A=sysname, B='random, same count', n=len(g),
                          p=paired_wilcoxon(g.det_rate.values, g.rand_det_rate.values)))
    for r, ph in zip(block, holm([r['p'] for r in block])):
        r['p_holm'] = ph
    T += block
    return A, P, pd.DataFrame(T)


# ----------------------------------------------------------------------------- frontal analysis
def frontal_checks(meta):
    """Within-session Spearman of band log power (no normalisation) with log RT, per person mean; one-sample Wilcoxon."""
    P = np.load(CACHE / 'pow.npy', mmap_mode='r')
    y, sess, subj, t = meta['perclos'], meta['session'], meta['subject'], meta['t']
    rows = []
    for reg, chs in REGIONS.items():
        ci = [ALL.index(c) for c in chs]
        for b, band in enumerate(POW_BANDS):
            v = np.asarray(P[:, ci, b], float).mean(1)
            per = {}
            for s in np.unique(sess):
                m = (sess == s) & (t >= CALIB) & np.isfinite(y)
                if m.sum() > 20:
                    per.setdefault(int(subj[m][0]), []).append(stats.spearmanr(v[m], y[m])[0])
            r = np.array([np.mean(x) for x in per.values()])
            rows.append(dict(region=reg, band=band, mean_rho=float(r.mean()), n_pos=int((r > 0).sum()), n=len(r),
                             p=float(stats.wilcoxon(r).pvalue)))
    F = pd.DataFrame(rows)
    F['p_holm'] = holm(F.p.to_numpy())
    return F


def ridge_all30(meta, cdir):
    from sklearn.linear_model import Ridge
    from .cao_bench import de_features
    X = de_features('realtime', meta)[:, [ALL.index(c) for c in CH30]]
    y = meta['perclos']; ok = np.isfinite(y)
    js = Path(cdir) / 'realtime__Ridge-all30' / 'exp.json'
    lam = 1.0
    if js.exists():
        f = json.loads(js.read_text())['folds']
        lam = Counter(v['hp']['alpha'] for v in f.values()).most_common(1)[0][0]
    Xf = X[ok].reshape(ok.sum(), -1).astype(np.float64)
    m = Ridge(alpha=lam).fit(Xf, y[ok])
    w = m.coef_
    yh = Xf @ w
    A = ((Xf - Xf.mean(0)) * (yh - yh.mean())[:, None]).mean(0) / yh.var()
    return w.reshape(len(CH30), 4), A.reshape(len(CH30), 4), lam


# ----------------------------------------------------------------------------- report (runs/<date>/cao)
def cao_bench_report(out_dir):
    import os
    cdir = Path(out_dir) / os.environ.get('VIG_CAO_SUB', 'cao')
    meta = load_meta()
    R = load_runs(cdir)
    S, L = score(meta, R)
    T = tests(S)
    E = equivalence(S)
    A, P, AT = alarms(meta, R)
    F = frontal_checks(meta)
    rows = []
    for (mode, n), sc in S.items():
        for s, v in sc.items():
            rows.append(dict(mode=mode, run=n, subject=s, **v))
    pd.DataFrame(rows).to_csv(cdir / 'cao_per_subject.csv', index=False)
    T.to_csv(cdir / 'cao_tests.csv', index=False)
    E.to_csv(cdir / 'cao_equiv.csv', index=False)
    A.to_csv(cdir / 'cao_alarm_summary.csv', index=False)
    P.to_csv(cdir / 'cao_alarm_subjects.csv', index=False)
    AT.to_csv(cdir / 'cao_alarm_tests.csv', index=False)
    F.to_csv(cdir / 'cao_frontal_checks.csv', index=False)
    leak = {k: float(np.mean([v['acc'] for v in sc.values()])) for k, sc in L.items()}
    (cdir / 'cao_leakage.json').write_text(json.dumps(leak, indent=1))
    M = summary_table(S)
    M.to_csv(cdir / 'cao_summary.csv', index=False)
    md = ['# P6-2: full protocol inside Cao 2019 (27 people, 62 sessions)', '',
          'Means over people (leave-one-subject-out). Regression target: log local RT.', '',
          M.to_markdown(index=False, floatfmt='.3f'), '', '## Tests (Holm within family)', '',
          T.to_markdown(index=False, floatfmt='.3g'), '', '## Equivalence (P6-1 margins)', '',
          E.to_markdown(index=False, floatfmt='.3g') if len(E) else '(no deep runs yet)', '',
          '## Alarms (real time; events: local RT > 2.5 RT0 or a miss)', '', A.to_markdown(index=False, floatfmt='.3g'),
          '', AT.to_markdown(index=False, floatfmt='.3g'), '', '## Leakage (offline, accuracy over all labelled windows)', '',
          json.dumps(leak, indent=1), '', '## Eye / muscle checks (within-session Spearman with log RT)', '',
          F.to_markdown(index=False, floatfmt='.3g')]
    (cdir / 'cao_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    return S, T, E, A


def summary_table(S):
    rows = []
    for (mode, n), sc in S.items():
        v = pd.DataFrame(sc.values())
        rows.append(dict(mode=mode, run=n, n=len(v), **{k: float(v[k].mean()) for k in
                                                         ('r', 'ccc', 'rmse', 'sdratio', 'skill', 'macroF1', 'balAcc')
                                                         if k in v}))
    return pd.DataFrame(rows).sort_values(['mode', 'run'])
