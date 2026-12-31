"""Checks of choices that a reader may doubt (JNE manuscript).  CPU only; each part writes runs/2026-12-28/jne/check_<part>.json.

  python scripts/jne_checks.py trials timing        # driving dataset: the centred reaction-time label against a causal one, lag, and what real time costs
  python scripts/jne_checks.py nesting               # common-scale scores from inner out-of-fold outputs; inner selection with scores within sessions
  python scripts/jne_checks.py loss                  # a squared error without the level of the session (MLP and ridge); needs a C compiler, 10 min
  python scripts/jne_checks.py session_ridge calibration_spread updating
  python scripts/jne_checks.py nets                  # networks with the within-session loss, after scripts/session_loss_nets.py (GPU, one night)
  python scripts/jne_checks.py nets_stored mlp_stored stored_summary   # the same with inner scores within sessions and with strictly nested common-scale scores
  python scripts/jne_checks.py configurations calibration_state power raw_transfer adversarial_within ceiling   # after the parts above; adversarial_within after domain_generalization.py --within
  python scripts/jne_checks.py fast_fit fast_trials    # driving dataset: label without reaction times below 0.2 s (after mlp_stored)
  python scripts/jne_checks.py clean_folds           # EEG-Conformer trained in all folds without the duplicated recording (runs of filtered_label_nets.py)
  python scripts/jne_checks.py classes               # driving dataset: three classes from the rescaled ridge output
  python scripts/jne_checks.py unchanged             # the final SEED-VIG ridge in the driving dataset, adapted thresholds, planned comparison of 13 alarms
  python scripts/jne_checks.py duplicate             # effect of the recording that the release contains twice; needs the runs from before its removal (*_62)
  python scripts/jne_checks.py encoders              # frozen encoders: factory electrodes, input above 4 Hz, frozen against fine-tuned
The frozen encoders need scripts/frozen_probes.py embed_checks fit_checks first."""
import ctypes
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import domain_generalization as dgn
from jne_alarm import controls, nested_raw, report, run, sessions, tally, versus as alarm_versus
from jne_analysis import METRICS, NETS, S3, evaluate, summary, versus
from jne_core import ALPHAS, CAL, Data, Gram, LAMS, OUT, ROOT, add_holm, causal_ema, compare, inner_choice, inner_splits, load, nested_ridge, outer_splits, pearson, save

HALF, WIN = 45.0, 8.0


# ----------------------------------------------------------------------------- driving dataset: timing of the label
def trials():
    """onsets and reaction times of every session -> trials_drv.npz"""
    from vig.cao_data import files
    from vig.external_cao2019 import _events, trials as read
    f = OUT / 'trials_drv.npz'
    Z = dict(np.load(f)) if f.exists() else {}
    for i, p in enumerate(files()):
        if f'on{i}' not in Z:
            T = read(*_events(p), 500.0)
            Z[f'on{i}'], Z[f'rt{i}'] = T.onset_s.values, T.rt_s.values
            np.savez(f, **Z)


def rt_median(D, lo, hi, fastest=0.0):
    """median reaction time of the trials with onset in [end + lo, end + hi) s, end: end of the window; trials faster than `fastest` (s) are left out"""
    Z, y = np.load(OUT / 'trials_drv.npz'), np.full(len(D.y), np.nan)
    for u in np.unique(D.sess):
        on, rt = Z[f'on{u}'], Z[f'rt{u}']
        for i in np.where(D.sess == u)[0]:
            end = (D.t[i] + 1) * WIN
            q = rt[(on >= end + lo) & (on < end + hi) & (rt >= fastest)]
            if np.isfinite(q).any():
                y[i] = np.nanmedian(q)
    return y


def relabel(y):
    """the driving dataset with another target"""
    D = Data('drv')
    D.y, D.valid = y, np.isfinite(y)
    D.mask = D.valid & (D.t >= CAL)
    D.groups['reg'] = [[np.where(D.mask & (D.sess == u))[0] for u in np.unique(D.sess[D.sub == s])] for s in D.S]
    return D


def lagged(D, o, y, lags):
    """[subjects, lags]: r of the output `lag` windows after the label, on the windows for which every lag exists"""
    R = []
    for g in D.groups['reg']:
        q = []
        for i in g:
            n = int((D.sess == D.sess[i[0]]).sum())
            i = i[(D.t[i] + lags[0] >= CAL) & (D.t[i] + lags[-1] < n)]
            q.append([pearson(o[i + k], y[i]) for k in lags])
        R.append(np.mean(q, 0))
    return np.array(R)


def timing():
    from vig.data import zscore_sessions
    from vig.cao_data import CACHE
    from vig.cao_bench import ALL
    from vig.constants import GREEDY8
    D0 = Data('drv')
    c = [ALL.index(k) for k in GREEDY8]
    E = {'window': np.load(CACHE / 'de_causal.npy')[:, c].astype(float), 'centred': np.load(CACHE / 'de_offline.npy')[:, c].astype(float)}
    X = {f'{f}|{n}': zscore_sessions(E[f].copy(), D0.sess, n) for f in E for n in ('full', 'calib')}
    M = {'centred label': rt_median(D0, -HALF - WIN / 2, HALF - WIN / 2), 'past label': rt_median(D0, -90.0, 0.0)}
    y1 = np.log(M['centred label'])                                  # the label of the paper, computed again as a check
    assert np.nanmax(np.abs(y1 - D0.y)) < 1e-4 and (np.isfinite(y1) == D0.valid).all()
    past = relabel(np.log(M['past label']))
    lags, R = list(range(-10, 21)), {}
    for name, D in (('centred label', D0), ('past label', past)):
        A, L, info = {}, {}, {}
        for k, x in X.items():
            o, q = nested_ridge(x, D)
            A[k], L[k] = D.score(pearson, o['out']), lagged(D, o['out'], D.y, lags)
            info[k] = float(np.mean([v['ema'] for v in q.values()]))
        rt, off = 'window|calib', 'centred|full'
        if name == 'centred label':
            assert np.allclose(A[rt], D.score(pearson, D.pred('Ridge-ours8')), atol=2e-4) and np.allclose(A[off], D.score(pearson, D.pred('Ridge-ours8', 'offline')), atol=2e-4)
        best = {k: int(np.argmax(v.mean(0))) for k, v in L.items()}
        z = lags.index(0)
        R[name] = dict(r={k: float(v.mean()) for k, v in A.items()}, ema=info, vs_offline={k: compare(A[k], A[off]) for k in A if k != off}, lag_s={k: lags[b] * 8 for k, b in best.items()},
                       r_common={k: float(v[:, z].mean()) for k, v in L.items()}, r_best={k: float(L[k][:, b].mean()) for k, b in best.items()},
                       at_zero=compare(L[rt][:, z], L[off][:, z]), at_best=compare(L[rt][:, best[rt]], L[off][:, best[off]]), curve={k: v.mean(0).tolist() for k, v in L.items()})
        print(name, json.dumps({k: R[name][k] for k in ('r', 'lag_s', 'r_best')}, indent=0), flush=True)
    R['lags_s'] = [8 * k for k in lags]
    # the fully nested alarm, with models, settings and episodes from the label of the past 90 s
    import pandas as pd
    from vig.alarm_adapt import episodes
    from vig.cao_report import A_ALPHAS, A_KS, A_MS, _trig
    rt0 = pd.read_csv(CACHE / 'sessions.csv').sort_values('session').rt0.to_numpy()
    ev = lambda v: lambda i: episodes(np.nan_to_num(v[i]) > 2.5 * rt0[int(D0.sess[i[0]])], CAL)
    grid = [(a, k, m) for a in A_ALPHAS for k in A_KS for m in A_MS]
    trig = lambda x, g: (lambda t: t[t >= CAL])(_trig(x, *g, rule='rel'))
    for name, D in (('centred label', D0), ('past label', past)):
        S = sessions(D, ev(M[name]))
        st, tr = run(D, S, *nested_raw(X['window|calib'], D), trig, grid)
        q, _, _ = report(D, S, tr, st)
        q['shifted'] = alarm_versus(tally(D, S, tr)[0], controls(D, S, tr, 20261230)[0])
        R[name]['alarm'] = q
        print(name, {k: q[k] for k in ('episodes', 'detected', 'rate', 'fa_h', 'delay')}, q['shifted'], flush=True)
    save('check_timing', R)


# ----------------------------------------------------------------------------- nesting of the common-scale scores and of the selection
def strict_common(D, o, stats):
    """common-scale map with the mean and SD of the inner out-of-fold outputs of the training subjects.  stats: {subject: (mean, SD)}"""
    z = o.copy()
    for s in D.S:
        j = D.mask & (D.sub != s)
        m, sd = stats[int(s)]
        z[D.sub == s] = D.y[j].mean() + D.y[j].std() / sd * (o[D.sub == s] - m)
    return z


def ridge_nesting(D, G=None):
    """-> (statistics of the smoothed inner outputs, output of the ridge selected with scores within sessions, settings selected in every fold)"""
    G, stats, out, chosen = G or Gram(D.de(), D), {}, np.full(len(D.y), np.nan), []
    for s, tr, te in outer_splits(D.sub):
        i, a, oof, _ = inner_choice(G, D, tr)
        u = causal_ema(oof[tr, i], a, D.sess[tr])[D.mask[tr]]
        stats[int(s)] = (float(u.mean()), float(u.std()))
        g = [[w[D.mask[w]] for w in (np.where(D.sess == q)[0] for q in np.unique(D.sess[D.sub == k]))] for k in np.unique(D.sub[tr])]
        best = (0, 0.0, -np.inf)
        for i in range(len(LAMS)):
            for a in ALPHAS:
                v = np.full(len(D.y), np.nan)
                v[tr] = causal_ema(oof[tr, i], a, D.sess[tr])
                sc = np.mean([np.mean([pearson(v[w], D.y[w]) for w in x]) for x in g])
                if sc > best[2]:
                    best = (i, a, sc)
        out[te] = causal_ema(G.fit(np.unique(D.sub[tr]), te)[:, best[0]], best[1], D.sess[te])
        chosen.append((float(LAMS[best[0]]), float(best[1])))
    return stats, out, chosen


def nesting():
    from vig.metrics import ccc
    from jne_core import rmse
    R = {}
    for ds in ('seed', 'drv'):
        D, P, Q = Data(ds), {}, {}
        ref = D.pred({'seed': 'Ridge-8', 'drv': 'Ridge-ours8'}[ds])
        st, o2, _ = ridge_nesting(D)
        P['ridge'] = (ref, st, o2)
        for n, e in (('CBraMod frozen', 'cbramod_spatial'), ('LaBraM frozen', 'labram')):
            q = np.load(OUT / f'check_probe_{ds}_{e}.npz')
            P[n] = (q['out'].astype(float), {int(s): (float(m), float(v)) for s, m, v in zip(q['subjects'], q['oof_mean'], q['oof_sd'])}, q['out_session'].astype(float))
        A = {}
        for n, (o, st, o2) in P.items():
            z = strict_common(D, o, st)
            A[n] = D.reg(o) | dict(ccc_strict=D.score(ccc, z), rmse_strict=D.score(rmse, z), r_session=D.score(pearson, o2), ccc_cs_session=D.reg(o2)['ccc_cs'])
            Q[n] = dict(mean=summary(A[n]), strict_minus_used=dict(ccc=compare(A[n]['ccc_strict'], A[n]['ccc_cs']), rmse=compare(A[n]['rmse_strict'], A[n]['rmse_cs'])),
                        session_minus_pooled=dict(r=compare(A[n]['r_session'], A[n]['r'])))
        for n in ('CBraMod frozen', 'LaBraM frozen'):
            Q[n]['vs_ridge'] = {k: compare(A[n][k], A['ridge'][k]) for k in ('r', 'ccc_cs', 'ccc_strict', 'rmse_cs', 'rmse_strict', 'r_session')}
        R[ds] = Q
        print(ds, {n: {k: round(v, 3) for k, v in q['mean'].items() if k in ('r', 'ccc_cs', 'ccc_strict', 'r_session')} for n, q in Q.items()}, flush=True)
    save('check_nesting', R)


# ----------------------------------------------------------------------------- loss without the level of the session
def _lib():
    src, so = Path(__file__).with_name('session_loss.c'), Path(tempfile.gettempdir()) / 'vig_session_loss.so'
    subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-funroll-loops', '-w', '-shared', '-fPIC', '-o', str(so), str(src), '-lm'], check=True)
    return ctypes.CDLL(str(so))


def _bank(lib, X, y, grp, tr, te, seed, centred):
    """predictions [epochs, learning rates, len(te)] of the MLP; the same start and order of the windows as in domain_generalization.py"""
    f, i = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    I, F, H = lambda a: np.ascontiguousarray(a, np.int32), X.shape[1], dgn.HID
    W, perm = [dgn.weights(seed, *k) for k in ((F, H, 0), (H, H, 1), (H, 1, 2))], I(dgn.draws(seed, len(tr), 38)[0])
    y, grp, tr, te, out = y.astype(np.float32), I(grp), I(tr), I(te), np.zeros((len(dgn.LRS), dgn.EPOCHS, len(te)), np.float32)
    for c, lr in enumerate(dgn.LRS):
        assert lib.train_session(f(X), F, f(y), i(grp), int(grp.max()) + 1, i(tr), len(tr), i(te), len(te), int(centred), ctypes.c_float(lr), dgn.EPOCHS, i(perm), *map(f, W), f(out[c])) == 0
    return out.transpose(1, 0, 2)


def _mlp(job, stored=False):
    name, s, k, centred = job
    from vig.constants import SEED
    X, y, valid, m, mask, _ = dgn.load(name.split('-')[0])
    if name == 'driving-slow':                                       # label without the trials that are too fast for a reaction
        y = np.log(rt_median(Data('drv'), *CENTRED, FASTEST))
        valid = np.isfinite(y)
        mask = valid & (m['t'] >= CAL)
    sub, sess, lib = m['subject'], m['session'], _lib_cached()
    tr, te = np.where(sub != s)[0], np.where(sub == s)[0]
    fit = tr[valid[tr]]
    lo, hi = np.percentile(y[fit], [1, 99]) if name.startswith('driving') else (0.0, 1.0)
    yy, pos, seed = np.clip((np.where(valid, y, lo) - lo) / (hi - lo), 0, 1), np.full(len(y), -1), SEED + 100 * int(s) + 1000 * k
    pos[tr] = np.arange(len(tr))
    oof = np.full((dgn.EPOCHS, len(dgn.LRS), len(tr)), np.nan, np.float32)
    for j, (itr, iva) in enumerate(inner_splits(sub, tr)):
        oof[..., pos[iva]] = _bank(lib, X, yy, sess, itr[valid[itr]], iva, seed + j + 1, centred)
    ph, flat = _bank(lib, X, yy, sess, fit, te, seed, centred), oof.reshape(-1, len(tr)).T.astype(np.float64)
    sc = np.stack([dgn.mean_r(dgn.ema_cols(flat, a, sess[tr]), y[tr], sub[tr], mask[tr]) for a in ALPHAS], -1).reshape(dgn.EPOCHS, len(dgn.LRS), len(ALPHAS))
    e, c, a = np.unravel_index(np.argmax(sc), sc.shape)
    final = lambda e, c, a: causal_ema((ph[e, c] * (hi - lo) + lo).astype(np.float64), ALPHAS[a], sess[te])
    if stored:                                                       # also: selection with scores within sessions, and the statistics of the smoothed inner outputs
        g = [[np.where(mask[tr] & (sess[tr] == u))[0] for u in np.unique(sess[sub == q])] for q in np.unique(sub[tr])]
        w = []
        for al in ALPHAS:
            v = dgn.ema_cols(flat, al, sess[tr])
            w.append(np.mean([np.mean([_col_r(v[i], y[tr][i]) for i in x], 0) for x in g], 0))
        e2, c2, a2 = np.unravel_index(np.argmax(np.stack(w, -1).reshape(sc.shape)), sc.shape)
        u = lo + (hi - lo) * causal_ema(oof[e, c].astype(np.float64), ALPHAS[a], sess[tr])[mask[tr]]
        return te, final(e, c, a), final(e2, c2, a2), float(u.mean()), float(u.std())
    return te, final(e, c, a), (int(e) + 1, dgn.LRS[c], ALPHAS[a])


def _col_r(v, y):
    """correlation of every column with y; 0 for a constant column, as pearson()"""
    v, y = v - v.mean(0), y - y.mean()
    k = np.sqrt((v ** 2).sum(0) * (y ** 2).sum())
    return np.where(k > 1e-12, v.T @ y / np.maximum(k, 1e-12), 0.0)


def _mlp_stored(job):
    te, o, o2, m, sd = _mlp(job, True)
    np.savez_compressed(OUT / 'mlp_stored' / '{}_{}_{}_{:d}.npz'.format(*job), te=te, o=o, o2=o2, m=m, sd=sd)
    return job


def mlp_stored():
    """the MLP with stored inner outputs, both losses (resumes: one file per subject and seed)"""
    from jne_alarm import pool
    _lib()
    (OUT / 'mlp_stored').mkdir(exist_ok=True)
    J = [(n, s, k, c) for ds, n in (('drv', 'driving'), ('seed', 'realtime'), ('drv', 'driving-slow')) for c in (True, False) for s in Data(ds).S for k in range(3)]
    J = [j for j in J if not (OUT / 'mlp_stored' / '{}_{}_{}_{:d}.npz'.format(*j)).exists()]
    print(len(J), 'left', flush=True)
    for i, j in enumerate(pool(_mlp_stored, J)):
        if i % 20 == 0:
            print(i, j, flush=True)


_L = []


def _lib_cached():
    if not _L:
        _L.append(ctypes.CDLL(str(Path(tempfile.gettempdir()) / 'vig_session_loss.so')))
    return _L[0]


def loss():
    from jne_analysis import dg
    from jne_alarm import pool
    _lib()
    R = {}
    for ds, name in (('seed', 'realtime'), ('drv', 'driving')):
        D, f = Data(ds), OUT / f'check_loss_{ds}.npz'
        if not f.exists():
            J = [(name, s, k, True) for s in D.S for k in range(3)]
            P, E = np.full((3, len(D.y)), np.nan), []
            for (_, _, k, _), (te, o, i) in zip(J, pool(_mlp, J)):
                P[k, te] = o
                E.append(i)
            te, o, _ = _mlp((name, D.S[0], 0, False))                # the original loss must reproduce the saved run
            d = np.abs(o - dg(D, 0)[0][te]).max()
            print(ds, 'largest difference from the saved MLP with the original loss:', d, flush=True)
            np.savez_compressed(f, out=P.astype(np.float32), info=np.array(E), check=d)
        q = np.load(f)
        mean = lambda O: (lambda A: {k: np.mean([a[k] for a in A], 0) for k in A[0]})([D.reg(o) for o in O])
        A = {'MLP': mean(dg(D, 0)), 'MLP, session loss': mean(q['out'].astype(float)), 'ridge': D.reg(D.pred({'seed': 'Ridge-8', 'drv': 'Ridge-ours8'}[ds])), 'ridge, session loss': D.reg(_within_ridge(D))}
        K = ('r', 'ccc_cs', 'rmse_cs')
        R[ds] = dict(mean={n: summary(a) for n, a in A.items()}, check=float(q['check']), epochs=float(np.median(q['info'][:, 0])),
                     tests={f'{a}|{b}': {k: compare(A[a][k], A[b][k]) for k in K} for a, b in (('MLP, session loss', 'MLP'), ('MLP, session loss', 'ridge'), ('MLP, session loss', 'ridge, session loss'), ('ridge, session loss', 'ridge'))})
        print(ds, {n: {k: round(float(np.mean(a[k])), 3) for k in K} for n, a in A.items()}, {t: round(v['r']['p'], 3) for t, v in R[ds]['tests'].items()}, flush=True)
    save('check_loss', R)


def within_gram(D, X):
    """ridge on features and labels from which the mean of the (labelled) session was removed: only changes within a session are fitted"""
    X, y = X.reshape(len(D.y), -1), np.where(D.valid, D.y, 0.0)
    Z = X.copy()
    for u in np.unique(D.sess):
        i = np.where((D.sess == u) & D.valid)[0]
        Z[i], y[i] = X[i] - X[i].mean(0), D.y[i] - D.y[i].mean()
    T = Gram(Z, D, y)
    T.X = X                                                          # fitted on the centred data, applied to the features as they are
    return T


def _within_ridge(D):
    return nested_ridge(within_gram(D, D.de()), D)[0]['out']


def session_ridge():
    """the ridge with the session loss (added after its result in the driving dataset was seen): offline, rank correlation, covariances, no gamma, alarm"""
    import pandas as pd
    from scipy.stats import spearmanr
    from vig.alarms import ALPHAS as A_, KS, MS, alarm_triggers, true_events
    from vig.cao_report import A_ALPHAS, A_KS, A_MS, _sessions, _trig
    R = {}
    for ds in ('seed', 'drv'):
        D, Q = Data(ds), {}
        ref = {'seed': 'Ridge-8', 'drv': 'Ridge-ours8'}[ds]
        G = within_gram(D, D.de())
        o = nested_ridge(G, D)[0]['out']
        a, b = D.reg(o), D.reg(D.pred(ref))
        off = D.reg(nested_ridge(within_gram(D, D.de('offline')), D)[0]['out'])
        T = np.load(OUT / f'ts_{ds}.npy').astype(float)
        ts, t0 = D.reg(nested_ridge(within_gram(D, T), D)[0]['out']), D.reg(nested_ridge(T, D)[0]['out'])
        w = [i for g in D.groups['reg'] for i in g]                  # share of the variance of the label that lies between sessions
        n, m = np.array([len(i) for i in w]), np.array([D.y[i].mean() for i in w])
        bv = np.average((m - np.average(m, weights=n)) ** 2, weights=n)
        ix = D.reg(D.pred({'seed': 'Index-8', 'drv': 'Index-ours8'}[ds]))
        rho = lambda v: D.score(lambda x, y: float(spearmanr(x, y)[0]), v)
        Q = dict(mean=summary(a), offline=summary(off), tangent=summary(ts), vs_reference=versus(a, b, ('r', 'ccc', 'ccc_cs', 'rmse')), realtime_minus_offline=versus(a, off, ('r',)), tangent_vs=versus(ts, a, ('r', 'ccc_cs')), tangent_vs_first=versus(ts, t0, ('r', 'ccc_cs')),
                 between_share=float(bv / (bv + np.average([D.y[i].var() for i in w], weights=n))),
                 index_vs=versus(ix, a, ('r', 'ccc_cs')), spearman=compare(rho(o), rho(D.pred(ref))))
        if ds == 'seed':
            S, grid, trig = sessions(D, lambda i: true_events(D.y[i], 'abs')), [(x, k, m) for x in A_ for k in KS for m in MS], lambda x, g: alarm_triggers(x, 'rel', *g)[0]
        else:
            ev = {q['session']: q['ev'] for q in _sessions(D.m)}
            S, grid, trig = sessions(D, lambda i: ev[int(D.sess[i[0]])]), [(x, k, m) for x in A_ALPHAS for k in A_KS for m in A_MS], lambda x, g: (lambda t: t[t >= CAL])(_trig(x, *g, rule='rel'))
        P = {}
        for n, g in (('session loss', G), ('reference', Gram(D.de(), D))):
            st, tr = run(D, S, *nested_raw(g, D), trig, grid)
            q, P[n], _ = report(D, S, tr, st)
            q['shifted'] = alarm_versus(tally(D, S, tr)[0], controls(D, S, tr, 20261230, 300)[0])
            Q['alarm ' + n] = q
        Q['alarm session loss']['vs'] = compare(P['session loss'], P['reference'])
        R[ds] = Q
        print(ds, {k: round(v, 3) for k, v in Q['mean'].items()}, 'offline', round(Q['offline']['r'], 3), 'tangent', round(Q['tangent']['r'], 3), {n: (Q['alarm ' + n]['detected'], round(Q['alarm ' + n]['rate'], 3), round(Q['alarm ' + n]['fa_h'], 2), Q['alarm ' + n]['shifted']['rate'], Q['alarm ' + n]['shifted']['p']) for n in P}, flush=True)
        save('check_session_ridge', R)


def calibration_spread(alpha=0.8):
    """spread of the ridge output during the calibration after smoothing, relative to the unsmoothed spread that sets the alarm threshold"""
    R = {}
    for ds in ('seed', 'drv'):
        D = Data(ds)
        raw = nested_ridge(D.de(), D)[0]['raw']
        a = causal_ema(raw, alpha, D.sess)
        g = [np.where((D.sess == u) & (D.t < CAL))[0] for u in np.unique(D.sess)]
        R[ds] = dict(alpha=alpha, ratio=float(np.median([a[i].std() / raw[i].std() for i in g])))
    R['k4'] = 4 / R['seed']['ratio']
    save('check_spread', R)


def updating():
    """should the normalisation follow the session?  The mean (not the SD) of every feature is an exponential average over the past windows, starting from the
    calibration; scored on the second half of every session.  The adaptation of vig/drift.py with the scores of this paper, in both datasets"""
    from vig.data import zscore_sessions
    from vig.cao_bench import ALL
    from vig.cao_data import CACHE
    from vig.constants import GREEDY8
    R = {}
    for ds in ('seed', 'drv'):
        D = Data(ds)
        if ds == 'seed':
            from vig.data import _load_grid, channel_idx, load_de
            get = lambda n: load_de('causal', n)[:, channel_idx(GREEDY8)]
        else:
            E = np.load(CACHE / 'de_causal.npy')[:, [ALL.index(c) for c in GREEDY8]].astype(float)
            get = lambda n: zscore_sessions(E.copy(), D.sess, n)
        g = []
        for q in D.groups['reg']:
            g.append([i[D.t[i] >= (D.sess == D.sess[i[0]]).sum() // 2] for i in q])
        r = lambda o: np.array([np.mean([pearson(o[i], D.y[i]) for i in q if len(i) > 30]) for q in g])
        V = {k: r(nested_ridge(get(n), D)[0]['out']) for k, n in (('fixed', 'calib'), ('10', 'run:75'), ('20', 'run:150'), ('30', 'run:225'), ('60', 'run:450'))}
        T = {k: compare(v, V['fixed']) for k, v in V.items() if k != 'fixed'}
        add_holm(T, list(T))
        R[ds] = dict(r={k: float(v.mean()) for k, v in V.items()}, vs=T)
        print(ds, {k: round(v, 3) for k, v in R[ds]['r'].items()}, {k: (round(v['p'], 4), round(v['p_holm'], 4), [round(x, 3) for x in v['ci']]) for k, v in T.items()}, flush=True)
    save('check_updating', R)


# ----------------------------------------------------------------------------- frozen encoders
def encoders():
    R, D = {}, Data('drv')
    f = lambda n: np.load(OUT / f'check_probe_{n}.npz')['out'].astype(float)
    fac, ours = D.reg(D.pred('Ridge-unicorn-default')), D.reg(D.pred('Ridge-ours8'))
    E = {'CBraMod frozen': 'drv_cbramod_spatial', 'LaBraM frozen': 'drv_labram'}
    base = {n: D.reg(f(e)) for n, e in E.items()}
    for n, e in E.items():
        assert np.allclose(base[n]['r'], D.reg(np.load(ROOT / 'runs/2026-12-28' / f'r7_probe_{e}_reg.npz')['out'].astype(float))['r'], atol=2e-3), n
    K = ('r', 'ccc_cs', 'rmse')
    R['factory'] = {'ridge': dict(mean=summary(fac))} | {n: dict(mean=summary(a), vs_ridge=versus(a, fac, K), vs_our_positions=versus(a, base[n], K)) for n, e in E.items() for a in [D.reg(f(e + '_factory'))]}
    R['above_4Hz'] = {'ridge': dict(mean=summary(ours))} | {n: dict(mean=summary(a), vs_ridge=versus(a, ours, K), vs_full_band=versus(a, base[n], K)) for n, e in E.items() for a in [D.reg(f(e + '_hp4'))]}
    for q in ('factory', 'above_4Hz'):
        for k in K:
            add_holm({n: R[q][n]['vs_ridge'][k] for n in E}, list(E))
    S = Data('seed')
    # the same comparison with the session loss for both sides, and across the two losses
    R['session_loss'] = {}
    for ds in ('seed', 'drv'):
        T = Data(ds)
        rr, rw = T.reg(T.pred({'seed': 'Ridge-8', 'drv': 'Ridge-ours8'}[ds])), T.reg(_within_ridge(T))
        Q = {'ridge': dict(mean=summary(rw), vs_reference=versus(rw, rr, K))}
        for n, e in (('CBraMod frozen', 'cbramod_spatial'), ('LaBraM frozen', 'labram')):
            a, b = T.reg(f(f'{ds}_{e}_within')), T.reg(f(f'{ds}_{e}'))
            Q[n] = dict(mean=summary(a), vs_ridge=versus(a, rw, K), vs_first_loss=versus(a, b, K), vs_reference=versus(a, rr, K), first_loss_vs_ridge=versus(b, rw, K))
        for v in ('vs_ridge', 'vs_reference', 'first_loss_vs_ridge'):
            for k in K:
                add_holm({n: Q[n][v][k] for n in E}, list(E))
        R['session_loss'][ds] = Q
    from vig.cao_bench import ALL, de_features
    from vig.constants import UNICORN_DEFAULT
    w = D.reg(nested_ridge(within_gram(D, np.asarray(de_features('realtime', D.m))[:, [ALL.index(c) for c in UNICORN_DEFAULT]].astype(float)), D)[0]['out'])
    R['factory_session_loss'] = {'ridge': dict(mean=summary(w), vs_reference=versus(w, fac, K))} | {n: dict(mean=summary(a), vs_ridge=versus(a, w, K)) for n, e in E.items() for a in [D.reg(f(e + '_factory_within'))]}
    R['frozen_vs_finetuned'] = {n: versus(evaluate(S, *NETS['seed'][n + ' frozen']), evaluate(S, *NETS['seed'][n + ' FT']), ('r', 'ccc_cs', 'f1')) for n in ('CBraMod', 'LaBraM')}
    save('check_encoders', R)
    print(json.dumps(R, indent=0, default=float)[:6000])


# ----------------------------------------------------------------------------- networks with the within-session loss (scripts/session_loss_nets.py)
NEWRUNS = ROOT / 'runs' / '2026-12-29' / 'nets'
WS = {'drv': {'VIGNet': ['VIGNet-ours8-reg'], 'GRU': S3('GRU-ours8-reg'), 'InterpretableCNN': ['ICNN-ours8-reg'], 'EEGNet': ['EEGNet-ours8-reg-incEA'], 'EEG-Conformer': ['Conformer-ours8-reg']},
      'seed': {'VIGNet': S3('VIGNet-8-reg'), 'GRU': S3('GRU-8-reg'), 'InterpretableCNN': S3('ICNN-8-reg'), 'ShallowConvNet': S3('Shallow-8-reg'), 'EEGNet': ['EEGNet-8-reg-incEA-E40'],
               'EEG-Conformer': ['Conformer-8-reg-noEA']}}


LINEAR = ('ShallowConvNet', 'EEG-Conformer')                          # sigmoid output at its limits with this loss, so a linear output ('wl')


def from_folds(D, d, within=False):
    """output of a finished run and the mean and SD of its smoothed inner outputs; within: epoch and smoothing selected with scores within sessions"""
    from vig.metrics import select_score
    out, stats = np.full(len(D.y), np.nan), {}
    for s in D.S:
        with np.load(d / f'fold_{s}.npz') as z:
            q = {k: z[k] for k in z.files}
        tr, te, best = q['tr'], q['te'], (0, 0.0, -np.inf)
        g = [[np.where(D.mask[tr] & (D.sess[tr] == u))[0] for u in np.unique(D.sess[D.sub == k])] for k in np.unique(D.sub[tr])]
        for e in range(len(q['oof'])):
            for a in ALPHAS:
                v = causal_ema(q['oof'][e], a, D.sess[tr])
                sc = np.mean([np.mean([pearson(v[w], D.y[tr][w]) for w in x]) for x in g]) if within else select_score(v, 'reg', None, D.y[tr], D.sub[tr], D.mask[tr], 'r')
                if sc > best[2]:
                    best = (e, a, sc)
        k = float(q['hi'] - q['lo'])
        out[te] = causal_ema(float(q['lo']) + k * q['out'][best[0]].astype(float), best[1], D.sess[te])
        u = float(q['lo']) + k * causal_ema(q['oof'][best[0]], best[1], D.sess[tr])[D.mask[tr]]
        stats[int(s)] = (float(u.mean()), float(u.std()))
    return out, stats


def nets():
    from vig.cao_bench import ALL, de_features
    from vig.constants import UNICORN_DEFAULT
    from vig.metrics import ccc
    done = lambda ds, n, l: (NEWRUNS / f'{ds}__{n}__{l}' / 'done.json').exists()
    K, R = ('r', 'ccc_cs', 'rmse_cs'), {}
    for ds in ('drv', 'seed'):
        D, Q = Data(ds), {}
        mean = lambda A: {k: np.mean([a[k] for a in A], 0) for k in A[0]}
        load_ = lambda n, l: D.reg(np.load(NEWRUNS / f'{ds}__{n}__{l}' / 'out.npz')['out'])
        rw, rr = D.reg(_within_ridge(D)), D.reg(D.pred({'seed': 'Ridge-8', 'drv': 'Ridge-ours8'}[ds]))
        kind = lambda n: 'wl' if n in LINEAR else 'ws'
        A = {n: mean([load_(v, kind(n)) for v in runs]) for n, runs in WS[ds].items() if all(done(ds, v, kind(n)) for v in runs)}
        other = {f'{n}|{l}': mean([load_(v, l) for v in runs]) for n, runs in WS[ds].items() for l in ('ws', 'wl') if l != kind(n) and all(done(ds, v, l) for v in runs)}
        first = {n: evaluate(D, NETS[ds][n][0]) for n in A}
        A['MLP'], first['MLP'] = mean([D.reg(o) for o in np.load(OUT / f'check_loss_{ds}.npz')['out'].astype(float)]), evaluate(D, NETS[ds]['MLP'])
        for n, e in (('CBraMod frozen', 'cbramod_spatial'), ('LaBraM frozen', 'labram')):
            A[n], first[n] = D.reg(np.load(OUT / f'check_probe_{ds}_{e}_within.npz')['out'].astype(float)), D.reg(np.load(OUT / f'check_probe_{ds}_{e}.npz')['out'].astype(float))
        for n, a in A.items():
            Q[n] = dict(mean=summary(a), vs_ridge=versus(a, rw, K), vs_first_loss=versus(a, first[n], K), vs_reference=versus(a, rr, K))
        for v in ('vs_ridge', 'vs_reference'):
            for k in K:
                add_holm({n: Q[n][v][k] for n in Q}, list(Q))
        R[ds] = dict(ridge=dict(mean=summary(rw)), nets=Q, missing=[n for n in WS[ds] if n not in A], other_output={n: dict(mean=summary(a), vs_ridge=versus(a, rw, K)) for n, a in other.items()})
        print(ds, 'ridge', round(rw['r'].mean(), 3), {n: (round(q['mean']['r'], 3), round(q['vs_ridge']['r']['diff'], 3), 'p', round(q['vs_ridge']['r']['p'], 4), 'pH', round(q['vs_ridge']['r']['p_holm'], 4)) for n, q in Q.items()}, 'missing', R[ds]['missing'], flush=True)
        if ds == 'drv':
            F, X = {}, np.asarray(de_features('realtime', D.m))[:, [ALL.index(c) for c in UNICORN_DEFAULT]].astype(float)
            ref = {'se': D.reg(D.pred('Ridge-unicorn-default')), 'ws': D.reg(nested_ridge(within_gram(D, X), D)[0]['out'])}
            for n, v in (('EEG-Conformer', 'Conformer-ours8-reg'), ('EEGNet', 'EEGNet-ours8-reg-incEA')):
                for l in ('ws', 'wl', 'se'):
                    w = v.replace('ours8', 'factory8')
                    if done('drv', w, l):
                        a, own = load_(w, l), (A.get(n) if l == kind(n) else other.get(f'{n}|{l}') if l != 'se' else evaluate(D, NETS['drv'][n][0]))
                        F[f'{n}|{l}'] = dict(mean=summary(a), vs_ridge=versus(a, ref['se' if l == 'se' else 'ws'], K)) | (dict(vs_our_positions=versus(a, own, K)) if own is not None else {})
            for q in ([n for n in F if n.endswith('|se')], [n for n in F if n.endswith('|' + kind(n.split('|')[0]))]):
                for k in K:
                    if q:
                        add_holm({n: F[n]['vs_ridge'][k] for n in q}, q)
            R['factory'] = F
            print('factory', {n: (round(q['mean']['r'], 3), {k: (round(q[k]['r']['diff'], 3), round(q[k]['r']['p'], 4)) for k in q if k != 'mean'}) for n, q in F.items()}, flush=True)
    save('check_nets', R)


def _stored(job):
    from vig.metrics import ccc
    ds, v, l = job
    D, d = Data(ds), NEWRUNS / f'{ds}__{v}__{l}'
    (o, st), (o2, _) = from_folds(D, d), from_folds(D, d, True)
    return dict(r=D.score(pearson, o), r_session=D.score(pearson, o2), ccc_strict=D.score(ccc, strict_common(D, o, st)), ccc_cs=D.reg(o)['ccc_cs'])


def nets_stored():
    """for every run with stored inner outputs: selection with scores within sessions, and strictly nested common-scale scores (resumes: one file per run)"""
    from jne_alarm import pool
    f = lambda j: NEWRUNS / f'{j[0]}__{j[1]}__{j[2]}' / 'stored.npz'
    J = [(ds, v, l) for ds in WS for l in ('se', 'ws', 'wl') for n, runs in WS[ds].items() if l != 'ws' or n not in LINEAR for v in runs]
    J = [j for j in J if not f(j).exists()][:28]
    for j, q in zip(J, pool(_stored, J)):
        np.savez(f(j), **q)
        print(j, {k: round(float(v.mean()), 3) for k, v in q.items()}, flush=True)


def stored_summary():
    """every model against the ridge when both are selected with scores within sessions, and on a strictly nested common scale"""
    from vig.metrics import ccc
    R = {}
    for ds, name in (('seed', 'realtime'), ('drv', 'driving')):
        D, R[ds] = Data(ds), {}
        for loss, G, kind in (('se', None, lambda n: 'se'), ('ws', within_gram(D, D.de()), lambda n: 'wl' if n in LINEAR else 'ws')):
            st, o2, chosen = ridge_nesting(D, G)
            o = nested_ridge(G, D)[0]['out'] if loss == 'ws' else D.pred({'seed': 'Ridge-8', 'drv': 'Ridge-ours8'}[ds])
            score = lambda o, o2, st: dict(r=D.score(pearson, o), r_session=D.score(pearson, o2), ccc_strict=D.score(ccc, strict_common(D, o, st)), ccc_cs=D.reg(o)['ccc_cs'])
            mean = lambda A: {k: np.mean([x[k] for x in A], 0) for k in ('r', 'r_session', 'ccc_strict', 'ccc_cs')}
            ref, A = score(o, o2, st), {}
            for n, runs in WS[ds].items():
                A[n] = mean([dict(np.load(NEWRUNS / f'{ds}__{v}__{kind(n)}' / 'stored.npz')) for v in runs])
            M = []
            for k in range(3):
                p, p2, t = np.full(len(D.y), np.nan), np.full(len(D.y), np.nan), {}
                for s in D.S:
                    q = np.load(OUT / 'mlp_stored' / f'{name}_{s}_{k}_{int(loss == "ws")}.npz')
                    p[q['te']], p2[q['te']], t[int(s)] = q['o'], q['o2'], (float(q['m']), float(q['sd']))
                M.append(score(p, p2, t))
            A['MLP'] = mean(M)
            for n, e in (('CBraMod frozen', 'cbramod_spatial'), ('LaBraM frozen', 'labram')):
                q = np.load(OUT / f"check_probe_{ds}_{e}{'_within' if loss == 'ws' else ''}.npz")
                A[n] = score(q['out'].astype(float), q['out_session'].astype(float), {int(s): (float(m), float(v)) for s, m, v in zip(q['subjects'], q['oof_mean'], q['oof_sd'])})
            Q = {n: dict(mean=summary(a), session_minus_pooled=compare(a['r_session'], a['r']), strict_minus_used=compare(a['ccc_strict'], a['ccc_cs']), vs_ridge={k: compare(a[k], ref[k]) for k in ref}, session_vs_ridge_pooled=compare(a['r_session'], ref['r'])) for n, a in A.items()}
            for k in ref:
                add_holm({n: q['vs_ridge'][k] for n, q in Q.items()}, list(Q))
            add_holm({n: q['session_vs_ridge_pooled'] for n, q in Q.items()}, list(Q))
            R[ds][loss] = dict(ridge=summary(ref) | dict(session_minus_pooled=compare(ref['r_session'], ref['r']), lam_min=min(c[0] for c in chosen), lam_max=max(c[0] for c in chosen), ema=sorted({c[1] for c in chosen})), nets=Q)
            if loss == 'ws':                                         # the ridge with one fixed setting: how flat the score is
                T = np.full((len(D.y), len(LAMS)), np.nan)
                for s, tr, te in outer_splits(D.sub):
                    T[te] = G.fit(np.unique(D.sub[tr]), te)
                R[ds]['fixed'] = [float(D.score(pearson, causal_ema(T[:, i], 0.8, D.sess)).mean()) for i in range(len(LAMS))]
                print(ds, 'fixed', R[ds]['fixed'])
            print(ds, loss, 'ridge', {k: round(float(v.mean()), 3) for k, v in ref.items()}, round(R[ds][loss]['ridge']['session_minus_pooled']['p'], 3), flush=True)
            for n, q in Q.items():
                print('  ', n, {k: (round(v['a'], 3), round(v['p'], 4), round(v['p_holm'], 3)) for k, v in (q['vs_ridge'] | dict(x=q['session_vs_ridge_pooled'])).items()}, 'own', round(q['session_minus_pooled']['diff'], 3), round(q['session_minus_pooled']['p'], 3), flush=True)
    save('check_stored', R)


# ----------------------------------------------------------------------------- R-11: configurations, state at the calibration, power, raw recordings
def configurations():
    """SEED-VIG: the training configuration of every network chosen by the inner cross-validation (in every fold, or once by the mean) instead of the test results"""
    from jne_analysis import CONFIGS
    D, Q = Data('seed'), {}
    base = D.reg(D.pred('Ridge-8'))['r']
    ref = {n: evaluate(D, v if v[0] == 'dg' else v[0])['r'] for n, v in NETS['seed'].items()}
    use = {'EEGNet': 'EEGNet', 'EEG-Conformer': 'EEG-Conformer', 'CBraMod FT': 'CBraMod', 'LaBraM FT': 'LaBraM'}
    for n, k in use.items():
        C = [(lab, runs) for lab, runs, _ in CONFIGS[k] if 'frozen' not in lab]
        I, P = [], []
        for lab, runs in C:                                          # inner score and output, averaged over the seeds
            f = [json.loads((D.runs(r) / 'exp.json').read_text())['folds'] for r in runs]
            I.append([np.mean([x[str(s)]['inner_score'] for x in f]) for s in D.S])
            P.append(evaluate(D, runs)['r'])
        I, P = np.array(I), np.array(P)
        w = I.argmax(0)
        g = int(I.mean(1).argmax())
        a = P[w, np.arange(len(D.S))]
        Q[n] = dict(configurations=[lab for lab, _ in C], inner=I.mean(1).tolist(), outer=P.mean(1).tolist(), chosen_by_fold=[int((w == i).sum()) for i in range(len(C))], chosen_by_mean=C[g][0],
                    used=float(ref[n].mean()), by_fold=compare(a, base), by_mean=compare(P[g], base))
    for v in ('by_fold', 'by_mean'):                                 # the family of the main comparison with these networks replaced
        F = {n: Q[n][v] if n in Q else compare(ref[n], base) for n in ref}
        add_holm(F, list(F))
        Q['family ' + v] = {n: dict(r=q['a'], diff=q['diff'], p=q['p'], p_holm=q['p_holm']) for n, q in F.items()}
    save('check_configurations', Q)
    print(json.dumps(Q, indent=0)[:5000])


def calibration_state():
    """SEED-VIG: mean PERCLOS during the calibration against the alarm of the same subject"""
    from scipy.stats import spearmanr
    from vig.alarms import alarm_triggers, true_events
    D = Data('seed')
    S = sessions(D, lambda i: true_events(D.y[i], 'abs'))
    A = json.loads((OUT / 'alarm.json').read_text())['ridge']
    st = {int(k): (v[0], v[1], int(v[2])) for k, v in A['settings'].items()}
    o = nested_ridge(D.de(), D)[0]['raw']
    T = tally(D, S, [alarm_triggers(o[i], 'rel', *st[s])[0] for s, i, _ in S])[0]
    assert int(T[:, 1].sum()) == A['detected'] and int(T[:, 2].sum()) == A['false_alarms']
    c = np.array([D.y[(D.sub == s) & (D.t < CAL)].mean() for s in D.S])
    top = np.array([np.quantile(D.y[(D.sub == s) & (D.t < CAL)], .9) for s in D.S])
    k, f = T[:, 0] > 0, T[:, 2] / T[:, 3]
    d = T[k, 1] / T[k, 0]
    q = lambda a, b: dict(zip(('rho', 'p'), map(float, spearmanr(a, b))))
    r = D.score(pearson, D.pred('Ridge-8'))
    R = dict(subjects=[int(s) for s in D.S], calibration=c.tolist(), episodes=T[:, 0].astype(int).tolist(), detected=T[:, 1].astype(int).tolist(), fa_h=f.tolist(), detection=q(c[k], d), false_alarms=q(c, f),
             tracking=q(c, r), detection_without_drowsiest=q(c[k & (c < c.max())], T[k & (c < c.max()), 1] / T[k & (c < c.max()), 0]), tired=int((c >= .35).sum()), rate_tired=float(T[c >= .35, 1].sum() / T[c >= .35, 0].sum()),
             rate_awake=float(T[c < .35, 1].sum() / T[c < .35, 0].sum()), episodes_tired=int(T[c >= .35, 0].sum()), maximum=float(c.max()), upper_decile_max=float(top.max()))
    save('check_calibration_state', R)
    print({a: b for a, b in R.items() if not isinstance(b, list)}, [(s, round(x, 2), e, dd, round(g, 2)) for s, x, e, dd, g in zip(R['subjects'], c, R['episodes'], R['detected'], f)])


def power():
    """smallest true difference in r that a paired comparison detects with a probability of 80% (two-sided 5%; Wilcoxon: efficiency 0.955 of the t test)"""
    from scipy.stats import nct, t as tdist
    from scipy.optimize import brentq

    def mde(sd, n, alpha=.05):
        m = n * .955
        crit = tdist.ppf(1 - alpha / 2, m - 1)
        return float(brentq(lambda d: nct.sf(crit, m - 1, d / sd * m ** .5) - .8, .1 * sd, 1.5 * sd))
    R, st = {}, json.loads((OUT / 'check_nets.json').read_text())
    per = np.load(OUT / 'per_subject_r.npz')
    for ds in ('seed', 'drv'):
        D = Data(ds)
        n = len(D.S)
        sd = {k: float(np.std(per[f'{ds}|{k}'] - per[f'{ds}|ridge'], ddof=1)) for k in NETS[ds]}
        rw = D.score(pearson, _within_ridge(D))
        W = {}
        for k, runs in WS[ds].items():
            q = np.mean([np.load(NEWRUNS / f"{ds}__{v}__{'wl' if k in LINEAR else 'ws'}" / 'stored.npz')['r'] for v in runs], 0)
            W[k] = float(np.std(q - rw, ddof=1))
        for k, e in (('CBraMod frozen', 'cbramod_spatial'), ('LaBraM frozen', 'labram')):
            W[k] = float(np.std(D.score(pearson, np.load(OUT / f'check_probe_{ds}_{e}_within.npz')['out'].astype(float)) - rw, ddof=1))
        ridge = {'se': float(per[f'{ds}|ridge'].mean()), 'ws': float(rw.mean())}
        R[ds] = {l: dict(ridge=ridge[l], sd=v, mde={k: mde(s, n) for k, s in v.items()}, median=float(np.median([mde(s, n) for s in v.values()])), median_holm=float(np.median([mde(s, n, .05 / len(v)) for s in v.values()])))
                 for l, v in (('se', sd), ('ws', W))}
        for l in R[ds]:
            R[ds][l]['relative'] = R[ds][l]['median'] / R[ds][l]['ridge']
            print(ds, l, {k: round(v, 3) for k, v in R[ds][l].items() if not isinstance(v, dict)}, {k: round(v, 3) for k, v in R[ds][l]['mde'].items()})
    save('check_power', R)


def raw_transfer():
    """the unchanged SEED-VIG ridge on the driving dataset, cleaned and raw recordings (mastoid reference): is the better tracking of the raw recordings ocular or muscular?"""
    from scipy.stats import rankdata, spearmanr
    from vig.cao_data import ALL, CACHE
    from vig.cao_bench import zscore
    S, D, R = Data('seed'), Data('drv'), {}
    X, sets = S.de().reshape(len(S.y), 8, 4), {'all bands': (slice(None), [0, 1, 2, 3]), 'without gamma': (slice(None), [0, 1, 2]), 'theta and alpha': (slice(None), [0, 1]), 'gamma alone': (slice(None), [3]),
                                               'parieto-occipital': ([i for i, c in enumerate(_G8()) if c not in ('T7', 'TP7', 'TP8')], [0, 1, 2, 3]),
                                               'parieto-occipital without gamma': ([i for i, c in enumerate(_G8()) if c not in ('T7', 'TP7', 'TP8')], [0, 1, 2])}
    part = lambda a, b, c: (lambda r: (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2)))(np.corrcoef([rankdata(a), rankdata(b), rankdata(c)]))
    per = {}
    for kind, cache in (('cleaned', CACHE), ('raw', CACHE.with_name('cao_cache_raw'))):
        E, P = zscore(np.load(cache / 'de_causal.npy'), D.sess, 'calib')[:, [ALL.index(c) for c in _G8()]], np.load(cache / 'pow.npy')
        eye = P[:, [ALL.index('FP1'), ALL.index('FP2')], 0].mean(1)  # 1-4 Hz at the frontopolar sites: blinks and eye movements
        emg = P[:, [ALL.index('T7' if 'T7' in ALL else 'T3'), ALL.index('T8' if 'T8' in ALL else 'T4')], 3].mean(1)
        for n, (c, b) in sets.items():
            A, F = X[:, c][:, :, b].reshape(len(S.y), -1), E[:, c][:, :, b].reshape(len(D.y), -1)
            mu = A.mean(0)
            w = np.linalg.solve((A - mu).T @ (A - mu) + 1e6 * np.eye(A.shape[1]), (A - mu).T @ (S.y - S.y.mean()))
            o = causal_ema((F - mu) @ w, .9, D.sess)
            per[kind, n] = D.score(lambda x, y: float(spearmanr(x, y)[0]), o)
            if n == 'all bands':
                for m, z in (('eye', eye), ('emg', emg)):
                    v = []
                    for s in D.S:
                        q = [np.where(D.mask & (D.sess == u))[0] for u in np.unique(D.sess[D.sub == s])]
                        v.append(np.mean([part(o[i], D.y[i], causal_ema(z.astype(float), .9, D.sess)[i]) for i in q]))
                    per[kind, 'given ' + m] = np.array(v)
    for n in [k[1] for k in per if k[0] == 'raw']:
        R[n] = compare(per['raw', n], per['cleaned', n])
        print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R[n].items()})
    save('check_raw_transfer', R)


def _G8():
    from vig.constants import GREEDY8
    return list(GREEDY8)


def adversarial_within():
    """adversarial networks with the within-session loss (domain_generalization.py --within): against the same network without the adversarial part and against the ridge"""
    from jne_analysis import dg
    R = {}
    for ds, name in (('seed', 'realtime'), ('drv', 'driving')):
        D = Data(ds)
        rw = D.reg(_within_ridge(D))
        f = sorted((ROOT / 'runs' / '2026-12-28' / f'dg_{name}_within').glob('fold_*_*.npz'))
        assert len(f) == 3 * len(D.S), (ds, len(f))
        mean = lambda O: (lambda A: {k: np.mean([a[k] for a in A], 0) for k in A[0]})([D.reg(o) for o in O])
        A = {n: mean(dg(D, i, f'{name}_within')) for i, n in enumerate(dgn.MODELS)}
        old = {n: mean(dg(D, i)) for i, n in enumerate(dgn.MODELS)}
        saved = np.load(OUT / f'check_loss_{ds}.npz')['out'].astype(float)      # the MLP of the other program: must agree up to rounding
        Q = {n: dict(mean=summary(a), vs_mlp=versus(a, A['MLP'], ('r', 'ccc_cs')), vs_ridge=versus(a, rw, ('r', 'ccc_cs')), vs_first_loss=versus(a, old[n], ('r', 'ccc_cs'))) for n, a in A.items()}
        for v in ('vs_mlp', 'vs_ridge'):
            for k in ('r', 'ccc_cs'):
                add_holm({n: Q[n][v][k] for n in dgn.MODELS[1:]}, list(dgn.MODELS[1:]))
        R[ds] = dict(ridge=summary(rw), nets=Q, mlp_other_program=float(mean(saved)['r'].mean()), at_limit=float(np.mean([json.loads(str(np.load(q)['info']))['at_limit'] for q in f])))
        print(ds, 'ridge', round(rw['r'].mean(), 3), 'MLP', round(R[ds]['mlp_other_program'], 3), 'at limit', round(R[ds]['at_limit'], 4),
              {n: (round(q['mean']['r'], 3), *[(v, round(q[v]['r']['diff'], 3), round(q[v]['r']['p'], 3), round(q[v]['r'].get('p_holm', 1), 3)) for v in ('vs_mlp', 'vs_ridge', 'vs_first_loss')]) for n, q in Q.items()}, flush=True)
    save('check_adversarial', R)


def ceiling():
    """driving dataset: how well could any output follow the label?  Medians of alternate trials within +-45 s, their correlation within sessions, and from it (Spearman-Brown) the
    correlation that a perfect estimate of the state would reach with the label"""
    D, Z = Data('drv'), np.load(OUT / 'trials_drv.npz')
    h = np.full((2, len(D.y)), np.nan)
    for u in np.unique(D.sess):
        on, rt = Z[f'on{u}'], Z[f'rt{u}']
        ok = np.isfinite(rt)
        on, rt = on[ok], rt[ok]
        for i in np.where(D.sess == u)[0]:
            c = (D.t[i] + .5) * WIN
            q = np.where((on >= c - HALF) & (on < c + HALF))[0]
            for k in (0, 1):
                if (q % 2 == k).any():
                    h[k, i] = np.log(np.median(rt[q[q % 2 == k]]))
    ok = D.mask & np.isfinite(h).all(0)
    R, C = [], []
    for s in D.S:
        v = [pearson(h[0, i], h[1, i]) for u in np.unique(D.sess[D.sub == s]) for i in [np.where(ok & (D.sess == u))[0]] if len(i) > 20]
        v = np.clip(v, 0, 1)
        R.append(np.mean(v))
        C.append(np.mean(np.sqrt(2 * v / (1 + v))))
    r = D.score(pearson, _within_ridge(D))
    from scipy.stats import spearmanr
    Q = dict(half=float(np.mean(R)), ceiling=float(np.mean(C)), ceiling_min=float(np.min(C)), below_01=int((np.array(C) < .1).sum()), from_08=int((np.array(C) >= .795).sum()), windows=float(ok.sum() / D.mask.sum()), ridge=float(r.mean()), share=float(r.mean() / np.mean(C)), rho=float(spearmanr(C, r)[0]), p=float(spearmanr(C, r)[1]))
    save('check_ceiling', Q)
    print(Q, np.round(np.sort(C), 2))


# ----------------------------------------------------------------------------- driving dataset: reaction times that are too fast, the duplicated recording, the unchanged model
FILTERED, CLEAN = ROOT / 'runs' / '2026-12-30' / 'nets_filtered', ROOT / 'runs' / '2026-12-30' / 'nets_main'
FASTEST = 0.2                                                        # s; steering responses to a lane departure take longer
CENTRED = (-HALF - WIN / 2, HALF - WIN / 2)                          # the label of the paper: trials within 45 s of the centre of the window


def fast_fit(limit=150):
    """frozen encoders read out with the label without trials below 0.2 s (needs the embeddings of frozen_probes.py; resumes)"""
    import frozen_probes as fp
    m = dict(fp.load('drv'))
    m['perclos'] = np.log(rt_median(Data('drv'), *CENTRED, FASTEST))
    for e in ('cbramod_spatial', 'labram'):
        for w in (False, True):
            p = OUT / f"check_probe_drv_{e}_slow{'_within' if w else ''}.npz"
            if not p.exists():
                x = {}
                o, _ = fp.ridge(fp.features(f'drv_{e}', m), m, x, w)
                np.savez_compressed(p, out=o.astype(np.float32), out_session=x['out_session'].astype(np.float32))


def fast_trials():
    """main comparison with the label without trials below 0.2 s: every saved model scored on it, and the models that need no GPU trained on it again"""
    from jne_analysis import NETS, evaluate
    Z, D = np.load(OUT / 'trials_drv.npz'), Data('drv')
    rt = np.concatenate([Z[k] for k in Z.files if k.startswith('rt')])
    y = np.log(rt_median(D, *CENTRED, FASTEST))
    T = relabel(y)
    K = ('r', 'ccc_cs')
    both = D.mask & T.mask
    R = dict(trials=int(len(rt)), fast=int((rt < FASTEST).sum()), at_first_samples=int((rt <= .0205).sum()), windows=int(D.mask.sum()), windows_fast=int((np.exp(D.y[D.mask]) < FASTEST).sum()),
             windows_lost=int((D.mask & ~T.mask).sum()), label_r=float(np.mean([pearson(D.y[i], y[i]) for g in D.groups['reg'] for i in [g_[both[g_]] for g_ in g]])))
    ref, rw = T.reg(D.pred('Ridge-ours8')), T.reg(_within_ridge(D))
    Q = {n: evaluate(T, v if v[0] == 'dg' else v[0]) for n, v in NETS['drv'].items()}
    R['scored'] = dict(ridge=summary(ref), ridge_within=summary(rw), nets={n: dict(mean=summary(a), vs={k: compare(a[k], ref[k]) for k in K}) for n, a in Q.items()})
    for k in K:
        add_holm({n: q['vs'][k] for n, q in R['scored']['nets'].items()}, list(Q))
    mean = lambda A: {k: np.mean([a[k] for a in A], 0) for k in A[0]}
    R['trained'] = {}
    for loss, w in (('se', False), ('ws', True)):
        base = T.reg(_within_ridge(T) if w else nested_ridge(T.de(), T)[0]['out'])
        A = {}
        for n, e in (('CBraMod frozen', 'cbramod_spatial'), ('LaBraM frozen', 'labram')):
            A[n] = T.reg(np.load(OUT / f"check_probe_drv_{e}_slow{'_within' if w else ''}.npz")['out'].astype(float))
        P = np.full((3, len(D.y)), np.nan)
        for s in D.S:
            for k in range(3):
                q = np.load(OUT / 'mlp_stored' / f'driving-slow_{s}_{k}_{int(w)}.npz')
                P[k, q['te']] = q['o']
        A['MLP'] = mean([T.reg(o) for o in P])
        for n, runs in WS['drv'].items():                            # trained on a GPU, scripts/filtered_label_nets.py
            A[n] = mean([T.reg(np.load(FILTERED / f"drv__{v}__{'se' if not w else 'wl' if n in LINEAR else 'ws'}" / 'out.npz')['out']) for v in runs])
        N = {n: dict(mean=summary(a), vs={k: compare(a[k], base[k]) for k in K}) for n, a in A.items()}
        for k in K:
            add_holm({n: q['vs'][k] for n, q in N.items()}, list(N))
        R['trained'][loss] = dict(ridge=summary(base), ridge_vs_used={k: compare(base[k], (rw if w else ref)[k]) for k in K}, nets=N, conformer_vs={n: compare(A['EEG-Conformer']['r'], A[n]['r']) for n in ('CBraMod frozen', 'LaBraM frozen')})
    R['trained']['ws']['ridge_vs_se'] = compare(T.reg(_within_ridge(T))['r'], T.reg(nested_ridge(T.de(), T)[0]['out'])['r'])
    # when do they happen?  median of the other trials within 45 s, relative to the median of the first 10 min
    import pandas as pd
    from scipy.stats import spearmanr
    from vig.alarm_adapt import episodes
    from vig.cao_data import CACHE
    from vig.cao_report import A_ALPHAS, A_KS, A_MS, _trig
    from jne_core import RUNS
    rt0, V = pd.read_csv(CACHE / 'sessions.csv').sort_values('session').rt0.to_numpy(), {True: [], False: []}
    for u in np.unique(D.sess):
        on, q = Z[f'on{u}'], Z[f'rt{u}']
        for i in range(len(q)):
            w = q[(np.abs(on - on[i]) <= HALF) & (np.arange(len(q)) != i) & (q >= FASTEST)]
            if len(w):
                V[bool(q[i] < FASTEST)].append(np.median(w) / rt0[u])
    R['around_fast'], R['around_other'] = float(np.median(V[True])), float(np.median(V[False]))
    R['drowsy_around_fast'], R['drowsy_around_other'] = (float((np.array(V[k]) >= 2.5).mean()) for k in (True, False))
    # the unchanged SEED-VIG ridge against the same label
    M, names = np.load(RUNS / 'cao2019_traces.npz'), pd.read_csv(CACHE / 'sessions.csv').sort_values('session').name.to_numpy()
    o = np.concatenate([causal_ema(M[f'A_cpz|{names[u]}|raw'].astype(float), .9, np.zeros((D.sess == u).sum())) for u in np.unique(D.sess)])
    rho = lambda S: S.score(lambda x, z: float(spearmanr(x, z)[0]), o)
    R['unchanged'] = compare(rho(T), rho(D))
    # the alarm of the ridge, trained and scored on the label without them
    ev = lambda i: episodes(np.nan_to_num(np.exp(y[i])) > 2.5 * rt0[int(D.sess[i[0]])], CAL)
    S = sessions(T, ev)
    st, tr = run(T, S, *nested_raw(T.de(), T), lambda x, g: (lambda t: t[t >= CAL])(_trig(x, *g, rule='rel')), [(a, k, m) for a in A_ALPHAS for k in A_KS for m in A_MS])
    q, _, _ = report(T, S, tr, st)
    R['alarm'] = {k: q[k] for k in ('episodes', 'detected', 'rate', 'fa_h', 'delay')} | dict(shifted=alarm_versus(tally(T, S, tr)[0], controls(T, S, tr, 20261230)[0]))
    print(json.dumps({k: R[k] for k in ('around_fast', 'around_other', 'drowsy_around_fast', 'drowsy_around_other', 'unchanged', 'alarm')}))
    print({k: v for k, v in R.items() if not isinstance(v, dict)})
    for a in ('se', 'ws'):
        q = R['trained'][a]
        print(a, 'ridge', round(q['ridge']['r'], 3), {n: (round(v['mean']['r'], 3), round(v['vs']['r']['diff'], 3), round(v['vs']['r']['p'], 3), round(v['vs']['r']['p_holm'], 3)) for n, v in q['nets'].items()})
    save('check_fast', R)


def clean_folds():
    """EEG-Conformer trained on the main label in all folds without the duplicated recording (the runs of the paper were trained again for participant 5 only), and against the frozen encoders"""
    D, R = Data('drv'), {}
    base = {'se': D.reg(D.pred('Ridge-ours8')), 'ws': D.reg(_within_ridge(D))}
    r = lambda d, l: D.reg(np.load(d / f"drv__Conformer-ours8-reg__{'wl' if l == 'ws' else l}" / 'out.npz')['out'])
    for l in ('se', 'ws'):
        a, b, i = r(CLEAN, l), r(NEWRUNS, l), D.S != 5
        R[l] = dict(vs_ridge=compare(a['r'], base[l]['r']), used_vs_ridge=compare(b['r'], base[l]['r']), vs_used=compare(a['r'], b['r']), median_abs=float(np.median(np.abs(a['r'] - b['r'])[i])),
                    ccc_cs=compare(a['ccc_cs'], base[l]['ccc_cs']))
        for n, e in (('CBraMod frozen', 'cbramod_spatial'), ('LaBraM frozen', 'labram')):
            q = D.reg(np.load(OUT / f"check_probe_drv_{e}{'_within' if l == 'ws' else ''}.npz")['out'].astype(float))['r']
            R[l] |= {n: compare(a['r'], q), n + ', used': compare(b['r'], q)}
        print(l, {k: (round(v['diff'], 3), [round(c, 3) for c in v['ci']], round(v['p'], 3)) if isinstance(v, dict) else round(v, 3) for k, v in R[l].items()})
    q = [[D.score(pearson, np.load(NEWRUNS / f'drv__{v}__{l}' / 'out.npz')['out']) for v in WS['drv']['GRU']] for l in ('se', 'ws')]
    R['seeds'] = float(np.median([np.abs(x[i] - x[j]) for x in q for i in range(3) for j in range(i)]))        # for comparison: three seeds of the GRU
    print('GRU, median difference between two seeds', round(R['seeds'], 3))
    save('check_clean', R)


def duplicate():
    """effect of the recording that the release contains twice (saved runs before and after its removal, folders ending in _62; scripts/drop_duplicate.py).  In the runs with
    the copy, participants 4 and 5 had the same recording in the training and in the test data; for the other 25 one training recording counted twice."""
    import pandas as pd                                              # noqa: F401
    old = np.load(ROOT / 'data' / 'cao_cache_62' / 'meta.npz')
    keep, D, R = old['session'] != 7, Data('drv'), {}
    clean = D.S != 5
    r = lambda o: D.score(pearson, np.asarray(o, float))
    P = {}
    f = lambda d, n: np.load(d / f'realtime__{n}' / 'predictions.npz')['out'].astype(float).ravel()
    from jne_core import RUNS
    P['Ridge'] = f(RUNS / 'cao_62', 'Ridge-ours8')[keep], D.pred('Ridge-ours8')
    J62 = OUT.with_name('jne_62')
    for n, e in (('CBraMod frozen', 'cbramod_spatial'), ('LaBraM frozen', 'labram')):
        P[n] = np.load(J62 / f'check_probe_drv_{e}.npz')['out'][keep], np.load(OUT / f'check_probe_drv_{e}.npz')['out']
        P[n + ', within'] = np.load(J62 / f'check_probe_drv_{e}_within.npz')['out'][keep], np.load(OUT / f'check_probe_drv_{e}_within.npz')['out']
    for n, (a, b) in P.items():
        a, b = r(a), r(b)
        d = (b - a)[clean]
        R[n] = dict(before=float(a.mean()), after=float(b.mean()), mean_change=float(d.mean()), median_abs=float(np.median(np.abs(d))), largest=float(np.abs(d).max()), participant5=[float(a[~clean][0]), float(b[~clean][0])])
        print(n, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 4)) for k, v in R[n].items()}, flush=True)
    save('check_duplicate', R)


def unchanged():
    """the final SEED-VIG ridge in the driving dataset (session tables of vig/external_cao2019.py, vig/p7.py and vig/cao_raw.py), its adapted thresholds, bands by region, and the planned alarm comparison"""
    import pandas as pd
    import vig.cao_report as cr
    from scipy.stats import spearmanr
    from vig.cao_data import CACHE, load_meta
    from vig.external_cao2019 import _one
    from jne_core import RUNS
    S = pd.read_csv(RUNS / 'external_cao2019_sessions.csv')
    A, W, R = pd.read_csv(RUNS / 'external_cao2019_posthoc_auc.csv'), pd.read_csv(CACHE.with_name('cao_cache_raw') / 'tracking_modelA.csv'), {}
    V = pd.read_csv(RUNS / 'p7_cao_variants_sessions.csv')
    by = lambda T, v, k='rho': T[T.variant == v].groupby('subject')[k].mean()
    q = S[S.variant == 'A_cpz']
    R['data'] = dict(subjects=int(q.subject.nunique()), sessions=int(len(q)), trials=int(q.n_trials.sum()), rt0=float(q.rt0.median()), static=int((q.platform == 'static').sum()))
    R['cpz'] = _one(by(S, 'A_cpz'), 'greater') | dict(partial=float(by(S, 'A_cpz', 'rho_partial').mean()), positive=int((by(S, 'A_cpz') > 0).sum()))
    R['mastoid'] = float(by(S, 'A_mastoid').mean())
    R['nearest'] = float(by(V, 'cpz_nearest').mean())
    raw, pre = by(W, 'A_cpz'), by(S, 'A_cpz')
    raw.index, pre.index = [int(str(i).lstrip('s')) for i in raw.index], [int(str(i).lstrip('s')) for i in pre.index]
    R['raw'] = compare(raw.sort_index().to_numpy(), pre.sort_index().to_numpy())
    a = q.groupby('subject')[['n_events', 'detected', 'fa', 'hours', 'rand_det']].sum()
    R['alarm'] = dict(rate=float(a.detected.sum() / a.n_events.sum()), fa_h=float(a.fa.sum() / a.hours.sum()), random=float(a.rand_det.sum() / a.n_events.sum()), auc=float(by(A, 'A_cpz', 'auc').mean()))
    T = {(t['period'], t['method']): t for t in json.loads((RUNS / 'alarm_adapt.json').read_text())['summary'] if t['variant'] == 'A_cpz'}
    R['adapted'] = {m: dict(rate=T[p, m]['pooled_det'], fa_h=T[p, m]['pooled_fa_h'], random=T[p, m + '-rand']['pooled_det'], p_holm=T[p, m]['pholm_det_vs_rand']) for p, m in (('calib', 'M1'), ('calib', 'M2'), ('calib', 'M3'), ('t30', 'M4'))}
    R['bands'] = {}
    old = cr.CACHE
    for k, c in (('cleaned', CACHE), ('raw', CACHE.with_name('cao_cache_raw'))):
        cr.CACHE = c
        F = cr.frontal_checks(load_meta(c))
        R['bands'][k] = {f'{x.region}|{x.band}': x.mean_rho for x in F.itertuples()}
        E = np.load(c / 'de_causal.npy')[:, [cr.ALL.index(i) for i in cr.REGIONS['posterior']]].mean(1)
        for b, n in ((0, 'theta'), (1, 'alpha')):
            R['bands'][k][f'posterior|{n}'] = float(Data('drv').score(lambda x, y: float(spearmanr(x, y)[0]), E[:, b].astype(float)).mean())
    cr.CACHE = old
    D = Data('drv')
    raw_ = lambda n: np.load(D.runs(n) / 'predictions.npz')['raw'].astype(float).ravel()      # the alarm has its own smoothing
    runs = {f'realtime__Ridge-{m}': raw_(f'Ridge-{m}') for m in cr.MT_ORDER} | {f'realtime__{n}-{m}-reg': raw_(v) for n, m, v in (
        ('EEGNet', 'ours8', 'EEGNet-ours8-reg-incEA'), ('EEGNet', 'all30', 'EEGNet-all30-reg'), ('Conformer', 'ours8', 'Conformer-ours8-reg'), ('Conformer', 'all30', 'Conformer-all30-reg'), ('Probe', 'all30', 'Probe-all30-reg'))}
    runs['realtime__Probe-ours8-reg'] = np.load(OUT / 'nested_drv_cbramod_spatial.npz')['outer'].astype(float)
    B, _, X = cr.alarms(D.m, {n: (None, None, o) for n, o in runs.items()})
    b, x = B.set_index('system').loc['Ridge-ours8'], X[(X.metric == 'det_rate vs random')].set_index('A')
    R['planned'] = dict(systems=int(len(x)), rate=float(b.det_rate), random=float(b.rand_det_rate), p=float(x.loc['Ridge-ours8', 'p']), p_holm=float(x.loc['Ridge-ours8', 'p_holm']), significant=[n for n in x.index if x.loc[n, 'p_holm'] < .05])
    lab = D.lab >= 0                                                 # EEGNet with held-out participants and with random windows (offline, all windows)
    R['random_split'] = {k: float(100 * (D.pred(f'EEGNet-ours8-{k}', 'offline')[lab].argmax(1) == D.lab[lab]).mean()) for k in ('LOSubO', 'random10fold')}
    print(json.dumps({k: v for k, v in R.items() if k != 'bands'}, indent=0, default=float))
    save('unchanged', R)


def _classes_given(D):
    """a constant answer, and the frozen encoders against LR in the sessions in which all three classes occur (macro-F1 leaves out a class that neither occurs nor is predicted,
    so a constant answer is perfect in a session with one class)"""
    from jne_analysis import outputs
    L = D.lab.copy()
    U = np.unique(D.sess)
    kinds = {u: set(np.unique(L[D.cmask & (D.sess == u)])) for u in U}
    P = {'LR': D.pred('LR-ours8' if D.name == 'drv' else 'LR-8')} | {n: outputs(D, NETS[D.name][n][1], 'realtime', 'cls')[0] for n in ('CBraMod frozen', 'LaBraM frozen')}
    P |= {f'always {c}': np.tile(np.eye(3)[c], (len(L), 1)) for c in range(3)}
    R = dict(sessions=len(U), one_class=sum(len(v) == 1 for v in kinds.values()), three=sum(len(v) == 3 for v in kinds.values()), all={n: summary(D.cls(o)) for n, o in P.items()})
    keep = D.groups['cls']
    D.groups['cls'] = [[i for i in g if len(kinds[D.sess[i[0]]]) == 3] for g in keep]
    D.groups['cls'] = [g for g in D.groups['cls'] if g]
    A = {n: D.cls(o) for n, o in P.items()}
    D.groups['cls'] = keep
    R['subjects'], R['mean'] = len(A['LR']['f1']), {n: summary(a) for n, a in A.items()}
    R['vs_LR'] = {n: {k: compare(A[n][k], A['LR'][k]) for k in ('f1', 'bacc')} for n in ('CBraMod frozen', 'LaBraM frozen')}
    print(D.name, R['sessions'], R['one_class'], R['three'], R['subjects'], {n: round(v['f1'], 3) for n, v in R['all'].items()}, {n: round(v['f1'], 3) for n, v in R['mean'].items()},
          {n: {k: (round(q['diff'], 3), [round(x, 3) for x in q['ci']], round(q['p'], 4)) for k, q in v.items()} for n, v in R['vs_LR'].items()})
    return R


def classes():
    """driving dataset: three classes from the rescaled ridge output, divided at 1.5 and 2.5 times the median baseline reaction time of the training participants (no label of the user)"""
    import pandas as pd
    from jne_analysis import outputs
    from vig.cao_data import CACHE
    D = Data('drv')
    rt0 = pd.read_csv(CACHE / 'sessions.csv').sort_values('session').rt0.to_numpy()
    who = np.array([D.sub[D.sess == u][0] for u in np.unique(D.sess)])
    r = nested_ridge(D.de(), D)[0]
    R, A = {}, {'LR': D.cls(D.pred('LR-ours8'))}
    for n, o in (('ridge, variance matching', r['vm_n']), ('ridge, least squares', r['ls'])):
        c = np.zeros((len(D.y), 3))
        for s in D.S:
            i, e = D.sub == s, np.log(np.median(rt0[who != s]) * np.array([1.5, 2.5]))
            c[i] = np.eye(3)[np.digitize(o[i], e)]
        A[n] = D.cls(c)
    for n in ('CBraMod frozen', 'LaBraM frozen'):
        A[n] = D.cls(outputs(D, NETS['drv'][n][1], 'realtime', 'cls')[0])
    K = ('f1', 'bacc')
    R['mean'] = {n: summary(a) for n, a in A.items()}
    R['given'] = {ds: _classes_given(Data(ds)) for ds in ('seed', 'drv')}
    R['vs_LR'] = {n: {k: compare(a[k], A['LR'][k]) for k in K} for n, a in A.items() if n != 'LR'}
    R['vs_vm'] = {n: {k: compare(A[n][k], A['ridge, variance matching'][k]) for k in K} for n in ('CBraMod frozen', 'LaBraM frozen')}
    print({n: {k: round(v, 3) for k, v in a.items()} for n, a in R['mean'].items()})
    for t in ('vs_LR', 'vs_vm'):
        print(t, {n: {k: (round(v['diff'], 3), [round(x, 3) for x in v['ci']], round(v['p'], 4)) for k, v in q.items()} for n, q in R[t].items()})
    save('check_classes', R)


if __name__ == '__main__':
    for part in sys.argv[1:]:
        globals()[part]()
        print(part, 'done', flush=True)
