"""
P1-7 alarm simulation: detection rate, false alarms per hour and detection delay of a real-time
drowsiness alarm (python run_all.py alarms).

Pre-declared protocol
  * Ground-truth events (per session, windows t >= 38 only):
      abs : PERCLOS >= 0.70                                  (the "drowsy" class)
      rel : PERCLOS >= baseline + 0.30, baseline = mean PERCLOS of the user's calibration (t < 38)
    Above-threshold runs separated by < 8 windows (64 s) are merged; runs shorter than 8 windows are dropped.
  * Signal: the real-time model output of the main protocol, re-smoothed with a causal EMA of factor alpha.
    The saved outputs were smoothed with the inner-CV alpha of each fold; that EMA is inverted exactly
    to recover the raw per-window output (vig.metrics.causal_ema is y0 = x0, y_t = a y_{t-1} + (1-a) x_t).
  * Relative alarm rule (needs no label and is invariant to any positive affine map of the output,
    so it is immune to the scale collapse of Section 4.2):
      mu, sd = mean and SD of the raw output in the user's 5-min calibration (t < 38)
      alarm active at t if EMA_alpha(output) > mu + k * sd for the last m windows (t >= 38).
    Absolute rule (for comparison; only meaningful for an output in PERCLOS units):
      alarm active if EMA_alpha(output) >= theta for the last m windows.
    No-EEG control (time on task): alarm active from minute T of the session onwards (T chosen like the
    other settings). Shows how much of the detection comes from drowsiness simply increasing with time.
    The alarm TRIGGERS when it becomes active and re-triggers every 38 windows (~5 min) while it stays
    active (a buzzer that re-arms), so an alarm that is always on is charged for its time.
  * Scoring per session:
      an event is detected if a trigger falls in [onset - 8, offset)               (up to 64 s early)
      delay = first trigger in that range - onset (s; negative = early warning)
      a false alarm is a trigger outside every [onset - 8, offset + 8)
      false alarms per hour of monitored time (t >= 38); also the fraction of monitored time in alarm.
  * Operating point: for each test subject, (alpha, k, m) [or (alpha, theta, m)] is chosen on the OTHER
    20 subjects' leave-one-subject-out outputs: maximise the pooled detection rate subject to
    <= 1 false alarm per hour (ties: fewer false alarms). The test subject's outputs are not used, but the other
    subjects' outputs come from models trained with the test subject, so it can influence its setting indirectly.
"""
import itertools

import numpy as np
import pandas as pd

from .constants import CALIB_WINDOWS
from .data import load_meta
from .metrics import holm, paired_wilcoxon

GAP = MIN_LEN = TOL = 8                      # windows (64 s)
WIN_S = 8                                    # seconds per window
ALPHAS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99)
KS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
THETAS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
REARM = 38                                   # re-trigger interval while active (~5 min)
MS = (1, 4, 8, 15)
FA_BUDGET = 1.0                              # false alarms per hour for the operating point
EVENT_KINDS = ('abs', 'rel')
SYSTEMS = [  # (name, model run, rule)
    ('Ridge-8, relative', 'Ridge-8', 'rel'),
    ('EEGNet-8-reg, relative', 'EEGNet-8-reg', 'rel'),
    ('Ridge-8 + VM, absolute', 'Ridge-8-VM', 'abs'),
    ('Ridge-8, absolute', 'Ridge-8', 'abs'),
    ('Time on task (no EEG)', 'TIME', 'time'),
    # P4-1 baselines (their own Holm family in alarm_tests, so the P1-7 family is unchanged)
    ('ShallowConvNet-8-reg, relative', 'Shallow-8-reg', 'rel'),
    ('EEG-Conformer-8-reg, relative', 'Conformer-8-reg', 'rel'),
    ('CBraMod-8-reg, relative', 'CBraMod-8-reg', 'rel'),
    ('LaBraM-8-reg, relative', 'LaBraM-8-reg', 'rel'),
]
P4_SYSTEMS = {'ShallowConvNet-8-reg, relative', 'EEG-Conformer-8-reg, relative', 'CBraMod-8-reg, relative',
              'LaBraM-8-reg, relative'}
TIMES = tuple(range(75, 885, 75))            # alarm from window T (10, 20, ... 110 min)


# ----------------------------------------------------------------------------- helpers
def runs_of(mask):
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def merge(rs, gap=GAP):
    out = []
    for s, e in rs:
        if out and s - out[-1][1] < gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def ema(x, a):
    if not a:
        return x.copy()
    from scipy.signal import lfilter
    return lfilter([1 - a], [1, -a], x, zi=[a * x[0]])[0]


def un_ema(y, a):
    """Exact inverse of the causal EMA used in vig.metrics.causal_ema."""
    if not a:
        return y.copy()
    x = np.empty_like(y)
    x[0] = y[0]
    x[1:] = (y[1:] - a * y[:-1]) / (1 - a)
    return x


def sustained(cond, m):
    """True at t if cond held for the last m windows."""
    if m <= 1:
        return cond
    c = np.convolve(cond.astype(int), np.ones(m, int))[:len(cond)]
    return c >= m


# ----------------------------------------------------------------------------- data
def sessions(meta, outputs, infos):
    """Per session: true PERCLOS, raw output per model, subject."""
    S = []
    t = meta['t']
    for sess in np.unique(meta['session']):
        i = np.where(meta['session'] == sess)[0]
        i = i[np.argsort(t[i])]
        subj = int(meta['subject'][i[0]])
        raw = {}
        for n, out in outputs.items():
            a = infos[n]['folds'][str(subj)]['alpha']
            r = un_ema(np.asarray(out[i], float), a or 0.0)
            if 'varmatch' in infos[n]['folds'][str(subj)]:
                pass                    # already in PERCLOS units (affine of the raw output)
            raw[n] = r
        S.append(dict(subject=subj, session=int(sess), y=meta['perclos'][i].astype(float), raw=raw))
    return S


def true_events(y, kind):
    base = y[:CALIB_WINDOWS].mean()
    thr = 0.70 if kind == 'abs' else base + 0.30
    mask = y >= thr
    mask[:CALIB_WINDOWS] = False
    return [r for r in merge(runs_of(mask)) if r[1] - r[0] >= MIN_LEN]


def alarm_triggers(raw, rule, alpha, level, m):
    sig = ema(raw, alpha)
    if rule == 'time':
        cond = np.arange(len(raw)) >= level
    elif rule == 'rel':
        c = raw[:CALIB_WINDOWS]
        cond = sig > c.mean() + level * (c.std() + 1e-12)
    elif rule == 'relrob':                       # P7-3: median / MAD (x 1.4826) of the calibration output
        c = raw[:CALIB_WINDOWS]
        med = np.median(c)
        cond = sig > med + level * (1.4826 * np.median(np.abs(c - med)) + 1e-12)
    else:
        cond = sig >= level
    act = sustained(cond, m)
    act[:CALIB_WINDOWS] = False
    trig, last = [], -10 ** 9
    for t in np.where(act)[0]:
        if not act[t - 1] or t - last >= REARM:
            trig.append(t)
            last = t
    return np.array(trig, int), act


def score_session(events, trig, act):
    det, delays = 0, []
    for s, e in events:
        w = trig[(trig >= s - TOL) & (trig < e)]
        if len(w):
            det += 1
            delays.append((w[0] - s) * WIN_S)
    fa = sum(1 for t in trig if not any(s - TOL <= t < e + TOL for s, e in events))
    return det, fa, delays


# ----------------------------------------------------------------------------- sweep
def sweep(S, model, rule, kind):
    """Per (alpha, level, m) and subject: events, detected, false alarms, hours, delays."""
    levels = {'rel': KS, 'relrob': KS, 'abs': THETAS, 'time': TIMES}[rule]
    grid = itertools.product((0.0,), levels, (1,)) if rule == 'time' else itertools.product(ALPHAS, levels, MS)
    ev = {id(s): true_events(s['y'], kind) for s in S}
    rows = []
    for alpha, level, m in grid:
        per = {}
        for s in S:
            raw = s['y'] if model == 'TIME' else s['raw'][model]     # TIME ignores the signal
            trig, act = alarm_triggers(raw, rule, alpha, level, m)
            d, fa, dl = score_session(ev[id(s)], trig, act)
            p = per.setdefault(s['subject'], dict(n_ev=0, det=0, fa=0, hours=0.0, on=0, delays=[]))
            p['n_ev'] += len(ev[id(s)]); p['det'] += d; p['fa'] += fa; p['on'] += int(act.sum())
            p['hours'] += (len(s['y']) - CALIB_WINDOWS) * WIN_S / 3600; p['delays'] += dl
        for subj, p in per.items():
            rows.append(dict(alpha=alpha, level=level, m=m, subject=subj, **p))
    return pd.DataFrame(rows)


def pooled(df):
    g = df.groupby(['alpha', 'level', 'm'])
    out = g[['n_ev', 'det', 'fa', 'hours', 'on']].sum()
    out['det_rate'] = out.det / out.n_ev
    out['fa_h'] = out.fa / out.hours
    out['on_frac'] = out.on * WIN_S / 3600 / out.hours
    out['delay_med'] = g.delays.apply(lambda d: np.median(np.concatenate([np.asarray(x, float) for x in d]))
                                      if sum(len(x) for x in d) else np.nan)
    return out.reset_index()


def choose(df_other):
    """Best (alpha, level, m) on the other subjects: max detection with FA/h <= budget."""
    p = pooled(df_other)
    ok = p[p.fa_h <= FA_BUDGET]
    if ok.empty:
        ok = p.nsmallest(1, 'fa_h')
    best = ok.sort_values(['det_rate', 'fa_h'], ascending=[False, True]).iloc[0]
    return best.alpha, best.level, int(best.m)


def nested_operating_point(df):
    """Leave-one-subject-out choice of the operating point; returns per-subject test results."""
    rows = []
    for subj in sorted(df.subject.unique()):
        a, lv, m = choose(df[df.subject != subj])
        r = df[(df.subject == subj) & (df.alpha == a) & (df.level == lv) & (df.m == m)].iloc[0]
        rows.append(dict(subject=subj, alpha=a, level=lv, m=m, n_ev=r.n_ev, det=r.det, fa=r.fa,
                         hours=r.hours, on=r.on, delays=r.delays,
                         det_rate=r.det / r.n_ev if r.n_ev else np.nan, fa_h=r.fa / r.hours))
    return pd.DataFrame(rows)


def run_alarms(runs, infos, meta=None):
    meta = meta if meta is not None else load_meta()
    models = sorted({m for _, m, _ in SYSTEMS} & {k[1] for k in runs if k[0] == 'realtime'})
    S = sessions(meta, {m: runs[('realtime', m)] for m in models},
                 {m: infos[('realtime', m)] for m in models})
    sweeps, ops = [], []
    for kind in EVENT_KINDS:
        for name, model, rule in SYSTEMS:
            if model not in models and model != 'TIME':
                continue
            df = sweep(S, model, rule, kind)
            df['system'], df['events'] = name, kind
            sweeps.append(df)
            op = nested_operating_point(df)
            op['system'], op['events'] = name, kind
            ops.append(op)
    return pd.concat(sweeps, ignore_index=True), pd.concat(ops, ignore_index=True)


def summarize_ops(op):
    """Pooled test results at the nested operating points."""
    rows = []
    for (kind, name), g in op.groupby(['events', 'system'], sort=False):
        d = np.concatenate([np.asarray(x, float) for x in g.delays]) if g.delays.map(len).sum() else np.array([])
        rows.append(dict(events=kind, system=name, n_events=int(g.n_ev.sum()), detected=int(g.det.sum()),
                         det_rate=g.det.sum() / g.n_ev.sum(), fa_h=g.fa.sum() / g.hours.sum(),
                         on_frac=g.on.sum() * WIN_S / 3600 / g.hours.sum(),
                         fa_h_subject_median=g.fa_h.median(),
                         delay_median_s=np.median(d) if len(d) else np.nan,
                         delay_iqr_s=(np.percentile(d, 75) - np.percentile(d, 25)) if len(d) else np.nan,
                         settings=', '.join(f'{k}: {v}' for k, v in
                                            g.apply(lambda r: f'a={r.alpha:g},lv={r.level:g},m={r.m}', axis=1)
                                            .value_counts().items())))
    return pd.DataFrame(rows)


def alarm_tests(op, ref='Ridge-8, relative'):
    """Per event kind: each system vs. the reference, per subject (detection rate over subjects with
    events; false alarms per hour over all subjects). Wilcoxon, Holm within event kind x metric."""
    rows = []
    for kind in op.events.unique():
        a = op[(op.events == kind) & (op.system == ref)].set_index('subject')
        for metric in ('det_rate', 'fa_h'):
            for fam in ('P1-7', 'P4-1'):
                block = []
                for name in op.system.unique():
                    if name == ref or (name in P4_SYSTEMS) != (fam == 'P4-1'):
                        continue
                    b = op[(op.events == kind) & (op.system == name)].set_index('subject')
                    k = a.index.intersection(b.index)
                    if metric == 'det_rate':
                        k = [s for s in k if a.loc[s, 'n_ev'] > 0]
                    xa, xb = a.loc[k, metric].values.astype(float), b.loc[k, metric].values.astype(float)
                    block.append(dict(events=kind, metric=metric, A=ref, B=name, n=len(k), mean_A=xa.mean(),
                                      mean_B=xb.mean(), p=paired_wilcoxon(xa, xb), family=fam))
                for r, ph in zip(block, holm([r['p'] for r in block])):
                    r['p_holm'] = ph
                rows += block
    return pd.DataFrame(rows)


def alarm_report(runs, infos, meta, out_dir):
    sw, op = run_alarms(runs, infos, meta)
    sw.drop(columns='delays').to_csv(out_dir / 'alarm_sweep.csv', index=False)
    op.assign(delays=op.delays.map(lambda d: ';'.join(f'{x:g}' for x in d))).to_csv(
        out_dir / 'alarm_operating_points.csv', index=False)
    summ = summarize_ops(op)
    summ.to_csv(out_dir / 'alarm_summary.csv', index=False)
    T = alarm_tests(op)
    T.to_csv(out_dir / 'alarm_tests.csv', index=False)
    # Pareto fronts of the pooled sweep (all subjects): for the figure
    fronts = []
    for (kind, name), g in sw.groupby(['events', 'system'], sort=False):
        p = pooled(g).sort_values(['fa_h', 'det_rate'], ascending=[True, False])
        best = -1
        for _, r in p.iterrows():
            if r.det_rate > best:
                fronts.append(dict(events=kind, system=name, **r.to_dict()))
                best = r.det_rate
    pd.DataFrame(fronts).to_csv(out_dir / 'alarm_pareto.csv', index=False)

    lines = [f'# Alarm simulation (P1-7), {out_dir.name}', '',
             'Events: abs = PERCLOS >= 0.70, rel = PERCLOS >= calibration baseline + 0.30; sustained >= 64 s, '
             'gaps < 64 s merged, t >= 38 only. Relative rule: EMA(output) > mu + k*sd of the user\'s own '
             'calibration output, for m windows. Absolute rule: EMA(output) >= theta. Operating point per test '
             f'subject chosen on the other 20 subjects (max detection, <= {FA_BUDGET:g} false alarm / h).', '',
             '## Test results at the nested operating points', '',
             '| events | system | events detected | detection rate | false alarms / h (pooled) | time in alarm | '
             'FA/h median subject | delay median (s) | delay IQR (s) | chosen settings (folds) |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for _, r in summ.iterrows():
        lines.append(f'| {r.events} | {r.system} | {r.detected}/{r.n_events} | {r.det_rate:.2f} | {r.fa_h:.2f} | '
                     f'{r.on_frac:.0%} | '
                     f'{r.fa_h_subject_median:.2f} | {r.delay_median_s:.0f} | {r.delay_iqr_s:.0f} | {r.settings} |')
    lines += ['', '## Tests vs. Ridge-8 relative (per subject, Wilcoxon, Holm within events x metric)', '',
              '| events | metric | A | B | n | mean A | mean B | p | p (Holm) |', '|---|---|---|---|---|---|---|---|---|']
    for _, r in T.iterrows():
        lines.append(f'| {r.events} | {r.metric} | {r.A} | {r.B} | {r.n} | {r.mean_A:.3f} | {r.mean_B:.3f} | '
                     f'{r.p:.2g} | {r.p_holm:.2g} |')
    lines += ['', '## Pareto front of the pooled sweep (all subjects; descriptive, not nested)', '',
              '| events | system | alpha | k or theta | m | detection rate | FA/h | time in alarm | delay median (s) |',
              '|---|---|---|---|---|---|---|---|---|']
    for r in fronts:
        lines.append(f"| {r['events']} | {r['system']} | {r['alpha']:g} | {r['level']:g} | {int(r['m'])} | "
                     f"{r['det_rate']:.2f} | {r['fa_h']:.2f} | {r['on_frac']:.0%} | {r['delay_med']:.0f} |")
    (out_dir / 'alarms.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'alarms -> {out_dir / "alarms.md"}')
    return sw, op, summ, T
