"""Relative alarm with fully nested settings: for every test subject the settings are chosen on outputs of models trained without that subject and without
the subject that produced them.  Imported by jne_analysis.py (parts `alarm` and `alarm_driving`)."""
import json
import multiprocessing as mp

import numpy as np

from jne_core import CAL, Data, GREEDY8, Gram, LAMS, OUT, add_holm, causal_ema, compare, inner_choice, nested_ridge, paired_wilcoxon, save

DAY = 3600 / 8                                                       # windows per hour


def sessions(D, events):
    """list of (subject, windows in time order, episodes)"""
    S = []
    for u in np.unique(D.sess):
        i = np.where(D.sess == u)[0]
        i = i[np.argsort(D.t[i])]
        S.append((int(D.sub[i[0]]), i, events(i)))
    return S


_JOB = {}


def _without(k):
    """outputs of every other subject j from the ridge trained without k and j"""
    G, D = _JOB['G'], _JOB['D']
    o = np.full(len(D.y), np.nan)
    for j in D.S:
        if j != k:
            tr = np.where((D.sub != k) & (D.sub != j))[0]
            te = np.where(D.sub == j)[0]
            o[te] = G.fit(np.unique(D.sub[tr]), te)[:, inner_choice(G, D, tr)[0]]
    return o


def _settings(n):
    D, S, inner, trigger, grid = (_JOB[q] for q in ('D', 'S', 'inner', 'trigger', 'grid'))
    k = int(D.S[n])
    return choose(np.delete(_sweep(D, S, inner[k], trigger, grid, k), n, 1), grid)


def _sweep(D, S, raw, trigger, grid, skip=None):
    Q = [q for q in S if q[0] != skip]
    return np.array([tally(D, Q, [trigger(raw[q[1]], g) for q in Q])[0] for g in grid])


def pool(f, items, **job):
    """map over forked processes (falls back to a loop where fork does not exist)"""
    _JOB.update(job)
    if 'fork' not in mp.get_all_start_methods():
        return [f(i) for i in items]
    with mp.get_context('fork').Pool() as P:
        return P.map(f, items, chunksize=1)


def nested_raw(X, D):
    """raw outputs of the ridge.  -> (outer model of every subject: [N]; {test subject k: outputs of the others from models without k: [N]})"""
    G = X if isinstance(X, Gram) else Gram(X, D)
    return nested_ridge(G, D)[0]['raw'], dict(zip(map(int, D.S), pool(_without, list(D.S), G=G, D=D)))


def tally(D, S, trains):
    """per subject: episodes, detections, false alarms, monitored hours; and the delays"""
    from vig.alarms import score_session
    ix, T, dl = {int(s): i for i, s in enumerate(D.S)}, np.zeros((len(D.S), 4)), []
    for (s, i, ev), t in zip(S, trains):
        d, f, q = score_session(ev, t, None)
        T[ix[s]] += (len(ev), d, f, (len(i) - CAL) / DAY)
        dl += q
    return T, dl


def choose(T, grid):
    """T [grid, subjects, 4] of the other subjects: most detections at no more than one false alarm per hour; ties: fewer false alarms, then the first"""
    q = T.sum(1)
    rate, fa = q[:, 1] / q[:, 0], q[:, 2] / q[:, 3]
    if not (fa <= 1).any():
        return grid[int(np.argmin(fa))]
    ok = np.where(fa <= 1)[0]
    return grid[ok[np.lexsort((ok, fa[ok], -np.round(rate[ok], 12)))[0]]]


def run(D, S, outer, inner, trigger, grid):
    """-> settings per subject and the trigger trains of every session"""
    if inner is None:                                                # outputs that no training subject has influenced (fixed index, elapsed time)
        A = _sweep(D, S, outer, trigger, grid)
        st = {int(k): choose(np.delete(A, n, 1), grid) for n, k in enumerate(D.S)}
    else:
        st = dict(zip(map(int, D.S), pool(_settings, range(len(D.S)), D=D, S=S, inner=inner, trigger=trigger, grid=grid)))
    return st, [trigger(outer[i], st[s]) for s, i, _ in S]


def report(D, S, trains, st=None):
    T, dl = tally(D, S, trains)
    n, K = len(T), T[:, 0] > 0
    boot = np.random.default_rng(20261228).integers(0, n, (10000, n))
    rate, fh = T[K, 1] / T[K, 0], T[:, 2] / T[:, 3]
    ci = lambda a, b: [float(v) for v in np.quantile(a[boot].sum(1) / np.maximum(b[boot].sum(1), 1e-9), (.025, .975))]
    R = dict(episodes=int(T[:, 0].sum()), detected=int(T[:, 1].sum()), rate=float(T[:, 1].sum() / T[:, 0].sum()), ci=ci(T[:, 1], T[:, 0]), false_alarms=int(T[:, 2].sum()),
             fa_h=float(T[:, 2].sum() / T[:, 3].sum()), fa_ci=ci(T[:, 2], T[:, 3]), subjects_fa=int((T[:, 2] > 0).sum()), max_fa_h=float(fh.max()), median_fa_h=float(np.median(fh)),
             delay=float(np.median(dl)) if dl else None, within60=float(sum(x <= 60 for x in dl) / T[:, 0].sum()), subject_mean=float(rate.mean()), subject_median=float(np.median(rate)),
             all_detected=int((rate == 1).sum()), none_detected=int((rate == 0).sum()), subjects=int(K.sum()))
    if st:
        R['settings'] = {str(k): [float(x) for x in np.atleast_1d(v)] for k, v in st.items()}
    return R, rate, fh


def controls(D, S, trains, seed, draws=1000):
    """the same triggers shifted circularly within the session, or placed at random"""
    rng, C, E = np.random.default_rng(seed), 0, 0
    for _ in range(draws):
        a = [np.sort(CAL + (t - CAL + rng.integers(1, len(i) - CAL)) % (len(i) - CAL)) for (_, i, _), t in zip(S, trains)]
        b = [np.sort(rng.choice(np.arange(CAL, len(i)), min(len(t), len(i) - CAL), replace=False)) for (_, i, _), t in zip(S, trains)]
        C, E = C + tally(D, S, a)[0] / draws, E + tally(D, S, b)[0] / draws
    return C, E


def versus(T, C):
    K = T[:, 0] > 0
    a, b = T[K, 1] / T[K, 0], C[K, 1] / C[K, 0]
    return dict(rate=float(C[:, 1].sum() / C[:, 0].sum()), fa_h=float(C[:, 2].sum() / C[:, 3].sum()), p=float(paired_wilcoxon(a, b)), better=int((a > b).sum()), worse=int((a < b).sum()), n=int(K.sum()))


def alarm():
    from vig.alarms import ALPHAS, KS, MS, TIMES, alarm_triggers, true_events
    from vig.p8 import CUSUM_H, CUSUM_KAPPA, _cusum_triggers
    from vig.alarms import REARM
    D = Data('seed')
    grid = [(a, k, m) for a in ALPHAS for k in KS for m in MS]
    S = sessions(D, lambda i: true_events(D.y[i], 'abs'))
    rel = lambda x, g: alarm_triggers(x, 'rel', *g)[0]
    X = D.de()
    idx = X.sum(1) @ np.array([1., 1., 0., -1.]) / 8
    cus = (lambda x, g: _cusum_triggers(x, g[0], g[1], REARM)[0], [(k, h) for k in CUSUM_KAPPA for h in CUSUM_H])
    systems = {'ridge': (lambda: X, rel, grid), 'cusum': (lambda: X, *cus), 'no_gamma': (lambda: X[:, :, [0, 1, 2]], rel, grid), 'eog': (lambda: D.feat('X_p8_eog'), rel, grid),
               'eeg_eog': (lambda: D.feat('X_p8_eeg8_eog'), rel, grid), 'eog_regressed': (lambda: D.feat('X_p8_eeg8_eogreg', None), rel, grid), 'index': (idx, rel, grid),
               'time': (np.zeros(len(D.y)), lambda x, g: alarm_triggers(x, 'time', 0.0, g[0], 1)[0], [(q,) for q in TIMES])}
    R, P, F, trains = {}, {}, {}, {}
    cache = OUT / 'alarm_settings.json'                              # chosen settings; delete the file to choose them again
    done = json.loads(cache.read_text()) if cache.exists() else {}
    for n, (x, trig, g) in systems.items():
        if n not in done:
            outer, inner = nested_raw(x(), D) if callable(x) else (x, None)
            done[n] = {str(k): [float(q) for q in v] for k, v in run(D, S, outer, inner, trig, g)[0].items()}
            cache.write_text(json.dumps(done, indent=1))
            print('  settings chosen:', n, flush=True)
        outer = nested_ridge(x(), D)[0]['raw'] if callable(x) else x
        fix = lambda v: tuple(int(q) if i == 2 else q for i, q in enumerate(v))
        st = {int(k): fix(v) for k, v in done[n].items()}
        trains[n] = [trig(outer[i], st[s]) for s, i, _ in S]
        R[n], P[n], F[n] = report(D, S, trains[n], st)
        if n == 'ridge':
            main = outer
        print('  alarm', n, R[n]['detected'], round(R[n]['fa_h'], 2), flush=True)
    for n in systems:
        if n != 'ridge':
            R[n]['vs'] = dict(rate=compare(P[n], P['ridge']), fa_h=compare(F[n], F['ridge']))
    for k in ('rate', 'fa_h'):
        add_holm({n: R[n]['vs'][k] for n in systems if n != 'ridge'}, [n for n in systems if n != 'ridge'])
    for n in ('ridge', 'index', 'no_gamma'):
        T = tally(D, S, trains[n])[0]
        C, E = controls(D, S, trains[n], 20261229)
        R[n]['shifted'], R[n]['random'] = versus(T, C), versus(T, E)
    R['ridge'] |= details(D, S, trains['ridge'])
    # episodes defined relative to the user: 0.30 above the mean PERCLOS of the calibration
    # one setting for everybody
    R['one_setting'], _, _ = report(D, S, [rel(main[i], (0.8, 4.0, 8)) for _, i, _ in S])
    save('alarm', R)


def details(D, S, trains, draws=1000, taus=range(0, 605, 10)):
    """detection within a given time after the onset, triggers of another session, and what the false alarms look like"""
    from vig.alarms import score_session
    n, ix = len(D.S), {int(s): i for i, s in enumerate(D.S)}

    def within(tr, tau):
        c = np.zeros(n)
        for (s, i, ev), t in zip(S, tr):
            for d in delays(ev, t):
                c[ix[s]] += d <= tau
        return c

    def delays(ev, t):
        q = []
        for a, b in ev:
            h = t[(t >= a - 8) & (t < b)]
            q.append((h[0] - a) * 8 if len(h) else np.inf)
        return q
    E = np.array([sum(len(ev) for s, _, ev in S if s == k) for k in D.S], float)
    rng, sh = np.random.default_rng(20261231), []
    for _ in range(draws):
        sh.append([np.sort(CAL + (t - CAL + rng.integers(1, len(i) - CAL)) % (len(i) - CAL)) for (_, i, _), t in zip(S, trains)])
    keep = E > 0
    R = dict(taus=list(taus), curve=[float(within(trains, u).sum() / E.sum()) for u in taus])
    Q = np.array([[within(q, u).sum() / E.sum() for u in taus] for q in sh])
    R |= dict(shifted_mean=Q.mean(0).tolist(), shifted_q95=np.quantile(Q, .95, 0).tolist(), windows={})
    for u in (60, 120, 180, 300):
        a, b = within(trains, u), np.mean([within(q, u) for q in sh], 0)
        R['windows'][str(u)] = dict(rate=float(a.sum() / E.sum()), shifted=float(b.sum() / E.sum()), p=float(paired_wilcoxon(a[keep] / E[keep], b[keep] / E[keep])))
    add_holm(R['windows'], ['60', '120', '180'])
    T = [tally(D, S, [trains[(j + k) % len(S)][trains[(j + k) % len(S)] < len(S[j][1])] for j in range(len(S))])[0] for k in range(1, len(S)) if all(S[(j + k) % len(S)][0] != S[j][0] for j in range(len(S)))]
    R['other_session'] = versus(tally(D, S, trains)[0], np.mean(T, 0))
    fa, chance, first, by = [], [], 0, {}
    for (s, i, ev), t in zip(S, trains):
        ok = np.ones(len(i), bool)
        for a, b in ev:
            ok[max(a - 8, 0):b + 8] = False
        f = [x for x in t if ok[x]]
        if f:
            by[s] = by.get(s, []) + [float(D.y[i[x]]) for x in f]
            chance.append((len(f), D.y[i[np.where(ok)[0][np.where(ok)[0] >= CAL]]]))
            first += sum(not any(0 < x - z <= 38 for z in t) for x in f)
            fa += [float(D.y[i[x]]) for x in f]
    hours = sum((len(i) - CAL) / DAY for _, i, _ in S)
    R['false'] = dict(n=len(fa), tired=float(np.mean(np.array(fa) >= .35)), between=int(np.sum((np.array(fa) >= .35) & (np.array(fa) < .7))),
                      tired_chance=float(np.average([np.mean(v >= .35) for _, v in chance], weights=[k for k, _ in chance])), first=int(first), first_h=float(first / hours),
                      by_subject={str(k): len(v) for k, v in by.items()}, before_onset=int(sum(d < 0 for (_, _, ev), t in zip(S, trains) for d in delays(ev, t))),
                      min_fa_h=float(min(len(v) / sum((len(i) - CAL) / DAY for q, i, _ in S if q == k) for k, v in by.items())))
    return R


def alarm_driving():
    """driving dataset, re-tuned within it"""
    from vig.cao_report import A_ALPHAS, A_KS, A_MS, _sessions, _trig
    D = Data('drv')
    ev = {q['session']: q['ev'] for q in _sessions(D.m)}
    S = sessions(D, lambda i: ev[int(D.sess[i[0]])])
    grid = [(a, k, m) for a in A_ALPHAS for k in A_KS for m in A_MS]
    trig = lambda x, g: (lambda t: t[t >= CAL])(_trig(x, *g, rule='rel'))
    A, rates = {}, {}
    f = OUT / 'nested_drv_cbramod_spatial.npz'                       # raw outputs of the frozen CBraMod encoder (scripts/frozen_probes.py nested)
    systems = {'ridge': lambda: nested_raw(D.de(), D)} | ({'CBraMod frozen': lambda: (lambda z: (z['outer'].astype(float), {int(k): v.astype(float) for k, v in zip(z['subjects'], z['inner'])}))(np.load(f))} if f.exists() else {})
    for n, raw in systems.items():
        st, tr = run(D, S, *raw(), trig, grid)
        R, rates[n], _ = report(D, S, tr, st)
        T = tally(D, S, tr)[0]
        C, E = controls(D, S, tr, 20261230)
        R['shifted'], R['random'] = versus(T, C), versus(T, E)
        if n != 'ridge':
            R['vs'] = compare(rates[n], rates['ridge'])
        A[n] = R
    A['episode_median_s'] = float(np.median([(b - a) * 8 for _, _, e in S for a, b in e]))
    save('alarm_driving', A)
