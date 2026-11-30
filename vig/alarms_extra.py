"""
P1-7b: additional alarm comparisons (python run_all.py alarms; runs after vig.alarms).

Same events, trigger/re-arm logic, scoring and nested operating-point choice as vig/alarms.py.
  (1) Anchors.  Ridge-8 / Ridge-8-VM outputs calibrated with the alert+tired pair (vig/anchors.py,
      affine, from 5-59 min).  Because the anchors use labels from the first hour, this comparison is
      scored on the SECOND HALF only (events with onset >= 442, triggers >= 442, hours of the second half),
      together with the unanchored references on the same windows.
      The relative rule is invariant to a positive affine map, so for it the anchors must change nothing
      (checked explicitly).
  (2) Classifier alarms.  LR-8 / EmoCaps-8 real-time outputs (class scores; the fold EMA is inverted per
      column and re-smoothed with the alpha under test): alarm active if the arg-max class is "Drowsy"
      for m consecutive windows.
  (3) Random alarm at the same rate.  For every session, the number of triggers that Ridge-8 (relative
      rule, its nested operating point) produced is placed uniformly at random in t >= 38; 200 draws.
  (4) Who gets the false alarms.  Per-subject false alarms of Ridge-8 (relative, operating point) next to
      simple descriptors, with Spearman correlations over the 21 subjects.
  (5) Where the delay comes from.  For each (alpha, m), k is chosen on all subjects (pooled, <= 1 FA/h);
      detection, false alarms and the median delay are reported, next to the nominal lags
      (EMA mean lag alpha/(1-alpha) windows; persistence m-1 windows).  Descriptive, not nested.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import spearmanr

from .alarms import (ALPHAS, CALIB_WINDOWS, FA_BUDGET, KS, MS, REARM, THETAS, TOL, WIN_S,
                     nested_operating_point, sustained, true_events, un_ema)
from .anchors import EVAL_START, calibrate
from .metrics import holm, paired_wilcoxon

N_RANDOM = 200


def ema_nd(x, a):
    if not a:
        return np.array(x, float, copy=True)
    x = np.asarray(x, float)
    zi = a * x[:1]
    return lfilter([1 - a], [1, -a], x, axis=0, zi=zi)[0]


def triggers(raw, rule, alpha, level, m, start=CALIB_WINDOWS):
    sig = ema_nd(raw, alpha)
    if rule == 'rel':
        c = raw[:CALIB_WINDOWS]
        cond = sig > c.mean() + level * (c.std() + 1e-12)
    elif rule == 'abs':
        cond = sig >= level
    elif rule == 'cls':
        cond = np.argmax(sig, 1) == 2
    else:
        raise ValueError(rule)
    act = sustained(cond, m)
    act[:start] = False
    trig, last = [], -10 ** 9
    for t in np.where(act)[0]:
        if not act[t - 1] or t - last >= REARM:
            trig.append(t)
            last = t
    return np.array(trig, int), act


def score(events, trig, start):
    events = [(s, e) for s, e in events if s >= start]
    trig = trig[trig >= start]
    det, delays = 0, []
    for s, e in events:
        w = trig[(trig >= s - TOL) & (trig < e)]
        if len(w):
            det += 1
            delays.append((w[0] - s) * WIN_S)
    fa = sum(1 for t in trig if not any(s - TOL <= t < e + TOL for s, e in events))
    return len(events), det, fa, delays


def sweep(S, sig_key, rule, kind, start=CALIB_WINDOWS):
    levels = {'rel': KS, 'abs': THETAS, 'cls': (0.0,)}[rule]
    rows = []
    for alpha, level, m in itertools.product(ALPHAS, levels, MS):
        per = {}
        for s in S:
            trig, act = triggers(s[sig_key], rule, alpha, level, m, start)
            n, d, fa, dl = score(true_events(s['y'], kind), trig, start)
            p = per.setdefault(s['subject'], dict(n_ev=0, det=0, fa=0, hours=0.0, on=0, delays=[]))
            p['n_ev'] += n; p['det'] += d; p['fa'] += fa; p['on'] += int(act.sum())
            p['hours'] += (len(s['y']) - start) * WIN_S / 3600; p['delays'] += dl
        rows += [dict(alpha=alpha, level=level, m=m, subject=k, **v) for k, v in per.items()]
    return pd.DataFrame(rows)


def build_sessions(meta, runs, infos):
    """Per session: y and raw (EMA-inverted) outputs, incl. anchored and classifier outputs."""
    t = meta['t']
    anchored = {}
    for n in ('Ridge-8', 'Ridge-8-VM'):
        if ('realtime', n) in runs:
            anchored[n] = calibrate(runs[('realtime', n)], meta, 'pair', 'affine')
    S = []
    for sess in np.unique(meta['session']):
        i = np.where(meta['session'] == sess)[0]
        i = i[np.argsort(t[i])]
        subj = int(meta['subject'][i[0]])
        d = dict(subject=subj, session=int(sess), y=meta['perclos'][i].astype(float))
        for n in ('Ridge-8', 'Ridge-8-VM', 'LR-8', 'EmoCaps-8'):
            if ('realtime', n) not in runs:
                continue
            a = infos[('realtime', n)]['folds'][str(subj)]['alpha'] or 0.0
            d[n] = un_ema(np.asarray(runs[('realtime', n)][i], float), a)
            if n in anchored:
                d[n + '+pair'] = un_ema(np.asarray(anchored[n][i], float), a)
        S.append(d)
    return S


def summarize(op, name, kind):
    d = np.concatenate([np.asarray(x, float) for x in op.delays]) if op.delays.map(len).sum() else np.array([])
    return dict(events=kind, system=name, n_events=int(op.n_ev.sum()), detected=int(op.det.sum()),
                det_rate=op.det.sum() / max(op.n_ev.sum(), 1), fa_h=op.fa.sum() / op.hours.sum(),
                delay_median_s=np.median(d) if len(d) else np.nan,
                settings=', '.join(f'{k}: {v}' for k, v in op.apply(
                    lambda r: f'a={r.alpha:g},lv={r.level:g},m={r.m}', axis=1).value_counts().items()))


def tests(ops, ref, names, kind, tag):
    rows = []
    a = ops[(ref, kind)].set_index('subject')
    for metric in ('det_rate', 'fa_h'):
        block = []
        for n in names:
            b = ops[(n, kind)].set_index('subject')
            k = a.index.intersection(b.index)
            if metric == 'det_rate':
                k = [s for s in k if a.loc[s, 'n_ev'] > 0 and b.loc[s, 'n_ev'] > 0]
            xa, xb = a.loc[k, metric].values.astype(float), b.loc[k, metric].values.astype(float)
            block.append(dict(analysis=tag, events=kind, metric=metric, A=ref, B=n, n=len(k),
                              mean_A=xa.mean(), mean_B=xb.mean(), p=paired_wilcoxon(xa, xb)))
        for r, ph in zip(block, holm([r['p'] for r in block])):
            r['p_holm'] = ph
        rows += block
    return rows


def run_extra(runs, infos, meta, out_dir):
    S = build_sessions(meta, runs, infos)
    summ, trows, sweeps = [], [], {}
    ops = {}
    # ---- (1) anchors, second half only
    half = [('Ridge-8, relative', 'Ridge-8', 'rel'),
            ('Ridge-8 + pair anchors, relative', 'Ridge-8+pair', 'rel'),
            ('Ridge-8 + VM, absolute', 'Ridge-8-VM', 'abs'),
            ('Ridge-8 + VM + pair anchors, absolute', 'Ridge-8-VM+pair', 'abs'),
            ('Ridge-8 + pair anchors, absolute', 'Ridge-8+pair', 'abs')]
    for kind in ('abs', 'rel'):
        for name, key, rule in half:
            df = sweep(S, key, rule, kind, start=EVAL_START)
            sweeps[(name + ' [2nd half]', kind)] = df
            op = nested_operating_point(df)
            ops[(name + ' [2nd half]', kind)] = op
            summ.append(dict(analysis='anchors (2nd half)', **summarize(op, name, kind)))
        trows += tests(ops, 'Ridge-8, relative [2nd half]', [n + ' [2nd half]' for n, _, _ in half[1:]],
                       kind, 'anchors (2nd half)')
    # identical-trigger check for the relative rule
    same = all(np.array_equal(triggers(s['Ridge-8'], 'rel', a, k, m)[0], triggers(s['Ridge-8+pair'], 'rel', a, k, m)[0])
               for s in S for a, k, m in [(0.8, 4.0, 8), (0.5, 2.0, 4), (0.95, 1.0, 15)])
    # ---- (2) classifiers + (3) random alarm, full monitored time
    full = [('Ridge-8, relative', 'Ridge-8', 'rel'), ('LR-8, "Drowsy" class', 'LR-8', 'cls'),
            ('EmoCaps-8, "Drowsy" class', 'EmoCaps-8', 'cls')]
    rng = np.random.default_rng(20261124)
    for kind in ('abs', 'rel'):
        for name, key, rule in full:
            df = sweep(S, key, rule, kind)
            sweeps[(name, kind)] = df
            op = nested_operating_point(df)
            ops[(name, kind)] = op
            summ.append(dict(analysis='classifiers / random', **summarize(op, name, kind)))
        # random alarm with the per-session trigger count of Ridge-8 relative at its operating point
        op = ops[('Ridge-8, relative', kind)].set_index('subject')
        per = {}
        for s in S:
            r = op.loc[s['subject']]
            trig, _ = triggers(s['Ridge-8'], 'rel', r.alpha, r.level, int(r.m))
            ev = true_events(s['y'], kind)
            res = [score(ev, np.sort(rng.choice(np.arange(CALIB_WINDOWS, len(s['y'])), len(trig), replace=False)),
                         CALIB_WINDOWS) for _ in range(N_RANDOM)]
            p = per.setdefault(s['subject'], dict(n_ev=0, det=0.0, fa=0.0, hours=0.0, delays=[]))
            p['n_ev'] += len(ev); p['det'] += np.mean([x[1] for x in res]); p['fa'] += np.mean([x[2] for x in res])
            p['hours'] += (len(s['y']) - CALIB_WINDOWS) * WIN_S / 3600
            p['delays'] += [d for x in res[:20] for d in x[3]]
        rnd = pd.DataFrame([dict(subject=k, alpha=np.nan, level=np.nan, m=0, **v) for k, v in per.items()])
        rnd['det_rate'] = rnd.det / rnd.n_ev.replace(0, np.nan)
        rnd['fa_h'] = rnd.fa / rnd.hours
        ops[('Random alarm, same rate', kind)] = rnd
        summ.append(dict(analysis='classifiers / random', **summarize(rnd.assign(alpha=0, level=0), 'Random alarm, same rate', kind)))
        trows += tests(ops, 'Ridge-8, relative', ['LR-8, "Drowsy" class', 'EmoCaps-8, "Drowsy" class',
                                                  'Random alarm, same rate'], kind, 'classifiers / random')
    # ---- (4) false-alarm subjects (absolute events, Ridge-8 relative operating point)
    op = ops[('Ridge-8, relative', 'abs')].set_index('subject')
    desc = []
    for subj in sorted(op.index):
        ss = [s for s in S if s['subject'] == subj]
        y = np.concatenate([s['y'][CALIB_WINDOWS:] for s in ss])
        yc = np.concatenate([s['y'][:CALIB_WINDOWS] for s in ss])
        raw = [s['Ridge-8'] for s in ss]
        sd_ratio = np.mean([r[:CALIB_WINDOWS].std() / r[CALIB_WINDOWS:].std() for r in raw])
        drift = np.mean([(ema_nd(r, 0.8)[CALIB_WINDOWS:].mean() - r[:CALIB_WINDOWS].mean()) / (r[:CALIB_WINDOWS].std() + 1e-12)
                         for r in raw])
        desc.append(dict(subject=subj, fa=int(op.loc[subj, 'fa']), fa_h=op.loc[subj, 'fa_h'],
                         n_events=int(op.loc[subj, 'n_ev']), calib_perclos=yc.mean(), mean_perclos=y.mean(),
                         frac_drowsy=np.mean(y >= 0.7), frac_tired=np.mean((y >= 0.35) & (y < 0.7)),
                         calib_sd_over_session_sd=sd_ratio, output_rise_in_calib_sd=drift))
    desc = pd.DataFrame(desc)
    corr = []
    for c in ['calib_perclos', 'mean_perclos', 'frac_drowsy', 'frac_tired', 'calib_sd_over_session_sd',
              'output_rise_in_calib_sd', 'n_events']:
        rho, p = spearmanr(desc.fa_h, desc[c])
        corr.append(dict(descriptor=c, spearman_rho=rho, p=p))
    corr = pd.DataFrame(corr)
    # ---- (5) delay breakdown (descriptive): best k per (alpha, m) on all subjects, abs events
    from .alarms import pooled
    base = sweeps[('Ridge-8, relative', 'abs')]
    dl = []
    for a, m in itertools.product(ALPHAS, MS):
        p = pooled(base[(base.alpha == a) & (base.m == m)])
        ok = p[p.fa_h <= FA_BUDGET]
        if ok.empty:
            continue
        r = ok.sort_values(['det_rate', 'fa_h'], ascending=[False, True]).iloc[0]
        dl.append(dict(alpha=a, m=m, k=r.level, det_rate=r.det_rate, fa_h=r.fa_h, delay_median_s=r.delay_med,
                       ema_lag_s=a / (1 - a) * WIN_S if a < 1 else np.nan, persistence_s=(m - 1) * WIN_S))
    dl = pd.DataFrame(dl)
    return pd.DataFrame(summ), pd.DataFrame(trows), desc, corr, dl, same


def alarm_extra_report(runs, infos, meta, out_dir):
    summ, T, desc, corr, dl, same = run_extra(runs, infos, meta, out_dir)
    for n, d in (('alarm_extra_summary', summ), ('alarm_extra_tests', T), ('alarm_fa_subjects', desc),
                 ('alarm_fa_correlations', corr), ('alarm_delay_breakdown', dl)):
        d.to_csv(out_dir / f'{n}.csv', index=False)
    L = [f'# Alarm simulation, additional comparisons (P1-7b), {out_dir.name}', '',
         'Same events, triggers (re-arm every 5 min) and nested operating points as alarms.md.', '',
         f'Relative rule gives identical triggers with and without the pair anchors: **{same}**.', '',
         '## Results at the nested operating points', '',
         '| analysis | events | system | detected | detection rate | FA / h | delay median (s) | settings (folds) |',
         '|---|---|---|---|---|---|---|---|']
    for _, r in summ.iterrows():
        L.append(f'| {r.analysis} | {r.events} | {r.system} | {r.detected:.0f}/{r.n_events} | {r.det_rate:.2f} | '
                 f'{r.fa_h:.2f} | {r.delay_median_s:.0f} | {r.settings} |')
    L += ['', '## Tests (per subject, Wilcoxon, Holm within analysis x events x metric)', '',
          '| analysis | events | metric | A | B | n | mean A | mean B | p | p (Holm) |', '|---|---|---|---|---|---|---|---|---|---|']
    for _, r in T.iterrows():
        L.append(f'| {r.analysis} | {r.events} | {r.metric} | {r.A} | {r.B} | {r.n} | {r.mean_A:.3f} | {r.mean_B:.3f} | '
                 f'{r.p:.2g} | {r.p_holm:.2g} |')
    L += ['', '## Who gets the false alarms (Ridge-8 relative, PERCLOS >= 0.7 events)', '',
          '| subject | false alarms | FA/h | events | calib PERCLOS | mean PERCLOS | time drowsy | time tired | '
          'calib SD / session SD (output) | output rise (calib SD) |', '|---|---|---|---|---|---|---|---|---|---|']
    for _, r in desc.sort_values('fa_h', ascending=False).iterrows():
        L.append(f'| {int(r.subject)} | {int(r.fa)} | {r.fa_h:.2f} | {int(r.n_events)} | {r.calib_perclos:.2f} | {r.mean_perclos:.2f} | '
                 f'{r.frac_drowsy:.0%} | {r.frac_tired:.0%} | {r.calib_sd_over_session_sd:.2f} | '
                 f'{r.output_rise_in_calib_sd:.1f} |')
    L += ['', 'Spearman correlation of FA/h with each descriptor (n = 21):', '',
          '| descriptor | rho | p |', '|---|---|---|']
    L += [f'| {r.descriptor} | {r.spearman_rho:.2f} | {r.p:.2g} |' for _, r in corr.iterrows()]
    L += ['', '## Delay breakdown (descriptive; k chosen on all subjects, <= 1 FA/h, PERCLOS >= 0.7 events)', '',
          '| alpha | m | k | detection | FA/h | delay median (s) | nominal EMA lag (s) | persistence (s) |',
          '|---|---|---|---|---|---|---|---|']
    L += [f'| {r.alpha:g} | {int(r.m)} | {r.k:g} | {r.det_rate:.2f} | {r.fa_h:.2f} | {r.delay_median_s:.0f} | '
          f'{r.ema_lag_s:.0f} | {r.persistence_s:.0f} |' for _, r in dl.iterrows()]
    (out_dir / 'alarms_extra.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'alarms extra -> {out_dir / "alarms_extra.md"}')
    return summ, T, desc, corr, dl, same
