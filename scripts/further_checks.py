"""Post hoc checks written down (TODO_Q.md, R-7) before they were run; CPU only.  Each part writes runs/2026-12-28/r7_<part>.json

  python scripts/further_checks.py corrections   # every scale correction, also limited to 0-1, against the uncorrected ridge
  python scripts/further_checks.py common        # CCC_post with one set of coefficients for all folds instead of leave-one-subject-out ones
  python scripts/further_checks.py numbers       # numbers quoted in the text: the subject of Fig. 2, least-squares outputs as classes, false alarms by state
  python scripts/further_checks.py driving       # driving dataset: the re-tuned alarm with fully nested operating points
  python scripts/further_checks.py alarm         # fully nested alarm as main result: random and time-based alarms, false alarms, fixed setting
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from error_and_controls import FAMILY, NETS8, OUT, RUNS, cmp_, correct, pred, recalibrated, rmse, seed_vig, subj    # noqa: E402
from vig.constants import CALIB_WINDOWS                                                                              # noqa: E402
from vig.metrics import ccc, holm, paired_wilcoxon, pearson                                                          # noqa: E402


def corrections():
    X, y, valid, m, mask, d = seed_vig()
    sub = m['subject']
    base, Z, _ = recalibrated(X, y, valid, m, mask, d('Ridge-8'))
    S = {'none': base, 'vm': pred(d('Ridge-8-VM')), 'vm_n': pred(d('Ridge-8-VMn')), 'ols': Z['ols'], 'index': pred(d('Index-8'))}
    S |= {k + '_clip': np.clip(v, 0, 1) for k, v in S.items()}
    T = {n: {k: subj(lambda i: f(o[i], y[i]), sub, mask) for k, f in (('r', pearson), ('ccc', ccc), ('rmse', rmse))} for n, o in S.items()}
    R = {n: {k: float(v.mean()) for k, v in t.items()} | dict(outside=float(np.mean((S[n][mask] < 0) | (S[n][mask] > 1)))) for n, t in T.items()}
    R['tests'] = {f'{a}_vs_{b}': {k: cmp_(T[a][k], T[b][k]) for k in ('ccc', 'rmse')} for a, b in
                  [(n, 'none') for n in ('vm', 'vm_n', 'ols', 'vm_clip', 'vm_n_clip', 'ols_clip')] + [(n, 'none_clip') for n in ('vm_clip', 'vm_n_clip', 'ols_clip')]
                  + [('vm_n', 'vm'), ('vm_n_clip', 'ols_clip')]}
    v = pred(d('VIGNet-8-reg'))
    R['VIGNet_vs'] = {n: {k: cmp_(subj(lambda i: f(v[i], y[i]), sub, mask), T[n][k]) for k, f in (('ccc', ccc), ('rmse', rmse))} for n in ('vm_n', 'vm_n_clip', 'ols', 'ols_clip')}
    return R


def common():
    X, y, valid, m, mask, d = seed_vig()
    sub = m['subject']

    def one(o):                                                     # the same map for all subjects, from all monitored windows
        return y[mask].mean() + y[mask].std() / o[mask].std() * (o - o[mask].mean())
    E = lambda o, f: subj(lambda i: f(o[i], y[i]), sub, mask)
    ref = pred(d('Ridge-8'))
    R, c = {}, {}
    A = {'loo': E(correct(ref, y, sub, mask), ccc), 'one': E(one(ref), ccc)}
    R['Ridge-8'] = {k: float(v.mean()) for k, v in A.items()}
    for n, f in NETS8.items():
        o = pred(d(f))
        c[n] = {k: cmp_(E(g(o), ccc), A[k]) for k, g in (('loo', lambda q: correct(q, y, sub, mask)), ('one', one))}
    for k in ('loo', 'one'):
        for n, p in zip(FAMILY, holm([c[n][k]['p'] for n in FAMILY])):
            c[n][k]['p_holm'] = float(p)
    R['nets'] = c
    R['largest_change'] = float(max(abs(v['one']['a'] - v['loo']['a']) for v in c.values()))
    return R


def numbers():
    """after `alarm`"""
    from vig.alarms import TOL, alarm_triggers, score_session, true_events
    from vig.data import to_class
    from vig.metrics import macro_f1
    from vig.p8 import _alarm_inputs
    X, y, valid, m, mask, d = seed_vig()
    sub, sess, R = m['subject'], m['session'], {}
    base, Z, _ = recalibrated(X, y, valid, m, mask, d('Ridge-8'))
    r = {s: pearson(base[i], y[i]) for s in np.unique(sub) for i in [mask & (sub == s)]}
    s = sorted(r, key=r.get)[len(r) // 2]
    i = sess == np.unique(sess[sub == s])[0]
    R['median_subject'] = dict(subject=int(s), r=float(r[s]), windows=int(i.sum())) | {n: float(np.mean(v[i] >= .70)) for n, v in (
        ('perclos', y), ('ridge', base), ('vm', pred(d('Ridge-8-VM'))), ('vm_n', pred(d('Ridge-8-VMn'))), ('ols', Z['ols']))}
    G = X.reshape(len(y), -1)                                        # large penalties: weights proportional to the feature-label covariances
    c, R['weights_vs_covariance'] = ((G - G.mean(0)) * (y - y.mean())[:, None]).mean(0), {}
    for lam in (1e4, 1e5, 1e6):
        w = np.linalg.solve((G - G.mean(0)).T @ (G - G.mean(0)) + lam * np.eye(G.shape[1]), c * len(y))
        R['weights_vs_covariance'][f'{lam:g}'] = float(np.corrcoef(w, c)[0, 1])
    lab, lr = to_class(y), np.argmax(np.load(d('LR-8') / 'predictions.npz')['out'], 1)
    F = lambda c: subj(lambda j: macro_f1(c[j], lab[j]), sub, mask)
    R['macro_f1_vs_LR'] = {n: cmp_(F(to_class(v)), F(lr)) for n, v in (('ols', Z['ols']), ('vm', pred(d('Ridge-8-VM'))), ('vm_n', pred(d('Ridge-8-VMn'))))}
    A = json.loads((OUT / 'r7_alarm.json').read_text())
    _, S = _alarm_inputs(RUNS, ['Ridge-8'])
    for n in ('first', 'nested'):
        P, by = [], {}
        for q in S:
            a, l, k = A[n]['settings'][str(int(q['subject']))]
            tr, _ = alarm_triggers(q['raw']['Ridge-8'], 'rel', a, l, int(k))
            ev = true_events(q['y'], 'abs')
            P += [float(q['y'][t]) for t in tr if not any(u - TOL <= t < v + TOL for u, v in ev)]
            by[f"{q['subject']}/{q['session']}"] = dict(episodes=len(ev), detected=score_session(ev, tr, None)[0], calibration_perclos=float(q['y'][:CALIB_WINDOWS].mean()))
        P = np.array(P)
        R['false_alarms_' + n] = dict(n=len(P), below_035=int((P < .35).sum()), between=int(((P >= .35) & (P < .70)).sum()), above_070=int((P >= .70).sum()),
                                      high_calibration={k: v for k, v in by.items() if v['calibration_perclos'] > .35})
    return R


def driving():
    from error_and_controls import driving as data
    from vig.alarms import FA_BUDGET, WIN_S, score_session
    from vig.cao_data import CALIB
    from vig.cao_report import A_ALPHAS, A_KS, A_MS, _sessions, _trig
    from vig.metrics import ALPHAS, causal_ema, select_score
    from vig.splits import inner_splits
    X, y, v, m, mask, d = data()
    X, sub, sess = X.reshape(len(y), -1).astype(np.float64), m['subject'], m['session']
    raw = np.load(d('Ridge-ours8') / 'predictions.npz')['raw'].astype(float).ravel()
    U, S, lams = np.unique(sub), _sessions(m), 10.0 ** np.arange(0, 8)
    G = {s: (X[i].T @ X[i], X[i].sum(0), X[i].T @ y[i], y[i].sum(), len(i)) for s in U for i in [np.where((sub == s) & v)[0]]}

    def fit(tr, te):                                                 # ridge from the sums over the training participants, all lambdas
        a, b, c, e, n = [sum(G[s][k] for s in tr) for k in range(5)]
        mu, ym = b / n, e / n
        w, V = np.linalg.eigh(a - n * np.outer(mu, mu))
        return ((X[te] - mu) @ V) @ ((V.T @ (c - n * mu * ym))[:, None] / (np.maximum(w, 0)[:, None] + lams)) + ym

    def lam_by_r(T):
        oof = np.full((len(y), len(lams)), np.nan)
        for itr, iva in inner_splits(sub, T):
            oof[iva] = fit(np.unique(sub[itr]), iva)
        q = [max(select_score(causal_ema(oof[T, i], a, sess[T]), 'reg', None, y[T], sub[T], mask[T], 'r') for a in ALPHAS) for i in range(len(lams))]
        return int(np.argmax(q))
    k0 = U[0]                                                        # check: the saved outputs are reproduced
    T = np.where(sub != k0)[0]
    err = np.abs(fit(np.unique(sub[T]), np.where(sub == k0)[0])[:, lam_by_r(T)] - raw[sub == k0]).max()
    assert err < 1e-4, err
    grid = [(a, k, n) for a in A_ALPHAS for k in A_KS for n in A_MS]
    trains, settings = {}, {}
    for k in U:
        tot = np.zeros((len(grid), 4))
        for j in U:
            if j == k:
                continue
            T = np.where((sub != k) & (sub != j))[0]
            te = np.where(sub == j)[0]
            o = np.full(len(y), np.nan)
            o[te] = fit(np.unique(sub[T]), te)[:, lam_by_r(T)]
            for s in S:
                if s['subject'] == j:
                    for g, st in enumerate(grid):
                        t = _trig(o[s['idx']], *st, rule='rel')
                        a, b, _ = score_session(s['ev'], t[t >= CALIB], None)
                        tot[g] += (len(s['ev']), a, b, (len(s['idx']) - CALIB) * WIN_S / 3600)
        rate, fa = tot[:, 1] / tot[:, 0], tot[:, 2] / tot[:, 3]
        ok = fa <= FA_BUDGET
        settings[int(k)] = grid[int(np.argmax(np.where(ok, rate, -np.inf)) if ok.any() else np.argmin(fa))]
        for s in S:
            if s['subject'] == k:
                t = _trig(raw[s['idx']], *settings[int(k)], rule='rel')
                trains[s['session']] = t[t >= CALIB]
        print('driving alarm, participant', k, settings[int(k)], flush=True)

    def table(tr):
        c = {int(k): np.zeros(2) for k in U}
        for s in S:
            c[int(s['subject'])] += score_session(s['ev'], tr[s['session']], None)[:2]
        return np.array([c[int(k)] for k in U])
    n_ev = np.array([sum(len(s['ev']) for s in S if s['subject'] == k) for k in U], float)
    hours = sum((len(s['idx']) - CALIB) * WIN_S / 3600 for s in S)
    real, rng, C, D = table(trains), np.random.default_rng(20261230), 0, 0
    for _ in range(200):
        q, u = {}, {}
        for s in S:
            t, n = trains[s['session']], len(s['idx']) - CALIB
            q[s['session']] = np.sort(CALIB + (t - CALIB + rng.integers(1, n)) % n)
            u[s['session']] = np.sort(rng.choice(np.arange(CALIB, len(s['idx'])), min(len(t), n), replace=False))
        C, D = C + table(q) / 200, D + table(u) / 200
    K = n_ev > 0
    w = lambda z: dict(rate=float(z[:, 0].sum() / n_ev.sum()), p=paired_wilcoxon(real[K, 0] / n_ev[K], z[K, 0] / n_ev[K]), better=int((real[K, 0] > z[K, 0]).sum()),
                       worse=int((real[K, 0] < z[K, 0]).sum()), n=int(K.sum()))
    return dict(n_events=int(n_ev.sum()), detected=int(real[:, 0].sum()), det_rate=float(real[:, 0].sum() / n_ev.sum()), fa_h=float(real[:, 1].sum() / hours), circular=w(C), random=w(D),
                settings={k: list(v) for k, v in settings.items()}, max_difference_of_reproduced_output=float(err))


def alarm():
    from vig.alarms import (REARM, TOL, WIN_S, alarm_triggers, choose, nested_operating_point, score_session, sweep, true_events)
    from vig.p8 import _alarm_inputs, _nested_nested_raw
    meta, S = _alarm_inputs(RUNS, ['Ridge-8'])
    ev = {s['session']: true_events(s['y'], 'abs') for s in S}
    subs = sorted({int(s['subject']) for s in S})
    first = nested_operating_point(sweep(S, 'Ridge-8', 'rel', 'abs')).set_index('subject')
    ev2 = {s['session']: true_events(s['y'], 'rel') for s in S}
    second = {}                                                      # episodes defined as 0.30 above the calibration baseline: settings chosen for them
    sets = {'first': {k: (first.loc[k].alpha, first.loc[k].level, int(first.loc[k].m)) for k in subs}, 'nested': {}, 'fixed': {k: (0.8, 4.0, 8) for k in subs}}
    N, sess, t = _nested_nested_raw(), meta['session'], meta['t']
    for k in subs:
        Sk = []
        for s in S:
            if s['subject'] != k:
                te, raw, _ = N[(k, int(s['subject']))]
                i = np.where(sess == s['session'])[0]
                i = i[np.argsort(t[i])]
                Sk.append(dict(subject=s['subject'], session=s['session'], y=s['y'], raw={'R': raw[np.searchsorted(te, i)]}))
        a, l, q = choose(sweep(Sk, 'R', 'rel', 'abs'))
        sets['nested'][k] = (a, l, int(q))
        a, l, q = choose(sweep(Sk, 'R', 'rel', 'rel'))
        second[k] = (a, l, int(q))
    time = nested_operating_point(sweep(S, 'TIME', 'time', 'abs')).set_index('subject')             # no model output: fully nested by construction
    n_ev = np.array([sum(len(ev[s['session']]) for s in S if s['subject'] == k) for k in subs], float)
    hours = np.array([sum((len(s['y']) - CALIB_WINDOWS) * WIN_S / 3600 for s in S if s['subject'] == k) for k in subs])
    K = n_ev > 0
    ix = {k: i for i, k in enumerate(subs)}

    def table(trains):
        """per subject: detected, false alarms, delays; list of the false alarms with the driver's state"""
        det, fa, dl, F = np.zeros(len(subs)), np.zeros(len(subs)), [], []
        for s in S:
            tr, i = trains[s['session']], ix[int(s['subject'])]
            a, b, c = score_session(ev[s['session']], tr, None)
            det[i] += a; fa[i] += b; dl += c
            f = [x for x in tr if not any(p - TOL <= x < q + TOL for p, q in ev[s['session']])]
            F += [(int(s['subject']), float(s['y'][x]), bool(len(tr[tr < x]) and x - tr[tr < x][-1] <= REARM)) for x in f]
        return det, fa, dl, F
    tired = {}                                                       # share of windows with PERCLOS >= 0.35 where a false alarm is possible
    for s in S:
        o = np.ones(len(s['y']), bool)
        o[:CALIB_WINDOWS] = False
        for a, b in ev[s['session']]:
            o[max(0, a - TOL):b + TOL] = False
        tired.setdefault(int(s['subject']), []).append(s['y'][o])
    tired = {k: float(np.mean(np.concatenate(v) >= .35)) for k, v in tired.items()}
    rng0 = np.random.default_rng(20261228)
    boot = rng0.integers(0, len(subs), (10000, len(subs)))
    R = dict(n_events=int(n_ev.sum()), n_subjects_events=int(K.sum()), hours=float(hours.sum()))
    for name, st in sets.items():
        tr = {s['session']: alarm_triggers(s['raw']['Ridge-8'], 'rel', *st[int(s['subject'])])[0] for s in S}
        det, fa, dl, F = table(tr)
        rng, C, D, pc, pr, pcf = np.random.default_rng(20261229), np.zeros(len(subs)), np.zeros(len(subs)), [], [], []
        for _ in range(200):
            q, u = {}, {}
            for s in S:
                T = len(s['y']) - CALIB_WINDOWS
                q[s['session']] = np.sort(CALIB_WINDOWS + (tr[s['session']] - CALIB_WINDOWS + rng.integers(1, T)) % T)
                u[s['session']] = np.sort(rng.choice(np.arange(CALIB_WINDOWS, len(s['y'])), len(tr[s['session']]), replace=False))
            a, f, _, _ = table(q)
            b, _, _, _ = table(u)
            C += a / 200; D += b / 200
            pc.append(a.sum() / n_ev.sum()); pr.append(b.sum() / n_ev.sum()); pcf.append(f.sum() / hours.sum())
        cross = np.zeros(len(subs))                                  # trigger times of the other subjects' sessions, own setting
        for s in S:
            k = int(s['subject'])
            cross[ix[k]] += np.mean([score_session(ev[s['session']], alarm_triggers(o['raw']['Ridge-8'], 'rel', *st[k])[0], None)[0] for o in S if o['subject'] != k])
        rate = det[K] / n_ev[K]
        w = lambda x: dict(rate=float(x[K].sum() / n_ev.sum()), p=paired_wilcoxon(rate, x[K] / n_ev[K]))
        td = time.loc[subs].det.to_numpy(float)
        fh = fa / hours
        lo_hi = lambda a, b: [float(v) for v in np.quantile(a[boot].sum(1) / np.maximum(b[boot].sum(1), 1e-9), [.025, .975])]
        n_first = sum(not f[2] for f in F)
        R[name] = dict(detected=int(det.sum()), det_rate=float(det.sum() / n_ev.sum()), det_ci=lo_hi(det, n_ev), fa=int(fa.sum()), fa_h=float(fa.sum() / hours.sum()), fa_h_ci=lo_hi(fa, hours),
                       within60=float(sum(x <= 60 for x in dl) / n_ev.sum()), before=float(np.mean(np.array(dl) < 0)), delay_median=float(np.median(dl)),
                       subject_mean=float(rate.mean()), subject_median=float(np.median(rate)), subjects_all=int((rate == 1).sum()), subjects_none=int((rate == 0).sum()),
                       n_subjects_fa=int((fa > 0).sum()), fa_h_min_max=[float(fh[fa > 0].min()), float(fh.max())], fa_h_subject_mean=float(fh.mean()), fa_h_subject_median=float(np.median(fh)),
                       fa_by_subject={k: int(v) for k, v in zip(subs, fa) if v}, share_top2=float(np.sort(fa)[-2:].sum() / fa.sum()),
                       fa_first=n_first, fa_h_first=float(n_first / hours.sum()), fa_tired=float(np.mean([f[1] >= .35 for f in F])), fa_tired_chance=float(np.mean([tired[f[0]] for f in F])),
                       settings={k: list(v) for k, v in st.items()}, n_same_as_first=int(sum(st[k] == sets['first'][k] for k in subs)),
                       circular=w(C) | dict(q95=float(np.quantile(pc, .95)), fa_h=float(np.mean(pcf))), random=w(D) | dict(q95=float(np.quantile(pr, .95))), cross_session=w(cross),
                       time_on_task=w(td) | dict(fa_h=float(time.fa.sum() / hours.sum())), vs_first=dict(p_det=paired_wilcoxon(rate, first.loc[subs].det.to_numpy(float)[K] / n_ev[K]),
                                                                                                       p_fa=paired_wilcoxon(fh, first.loc[subs].fa.to_numpy(float) / hours)))
        assert len(F) == fa.sum()
    q = np.array([score_session(ev2[s['session']], alarm_triggers(s['raw']['Ridge-8'], 'rel', *second[int(s['subject'])])[0], None)[:2] for s in S], float).sum(0)
    n2 = sum(len(v) for v in ev2.values())
    R['nested_rel_events'] = dict(n_events=n2, detected=int(q[0]), det_rate=float(q[0] / n2), fa_h=float(q[1] / hours.sum()), settings={k: list(v) for k, v in second.items()})
    o = pd.read_csv(RUNS / 'p8_alarm_subjects.csv')
    R['subject_rates'] = {}
    for n, g in o.groupby('system', sort=False):
        g = g.set_index('subject').loc[subs]
        a, b = g.det.to_numpy(float), g.fa.to_numpy(float)
        R['subject_rates'][n] = dict(mean=float((a[K] / n_ev[K]).mean()), median=float(np.median(a[K] / n_ev[K])), pooled=float(a.sum() / n_ev.sum()), ci=lo_hi(a, n_ev), fa_h_mean=float((b / hours).mean()),
                                     fa_h_median=float(np.median(b / hours)))
    return R


if __name__ == '__main__':
    for part in sys.argv[1:]:
        q = globals()[part]()
        (OUT / f'r7_{part}.json').write_text(json.dumps(q, indent=1, default=float))
        print(part, 'done')
