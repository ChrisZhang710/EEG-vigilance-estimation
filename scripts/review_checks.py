"""Post hoc checks added after a review of 2026-12-27 (CPU only, a few minutes). Reads existing runs; trains only ridge models.

  python scripts/review_checks.py      -> runs/2026-12-27/review_checks.json

1. delta band: Ridge-8 with 1-4 Hz added to the four DE bands, real time, nested leave-one-subject-out, both datasets.
   SEED-VIG: all five bands from data/raw_cache/raw200_causal.npy (0.3-75 Hz + 50 Hz notch, causal), since the released
   four-band features have no delta. Driving dataset: delta = 0.5 * log power 1-4 Hz of data/cao_cache/pow.npy.
2. drowsy episodes: duration (median, IQR) in both datasets and detection of the re-tuned alarm by duration.
3. false alarms that are 5-min re-triggers of an alarm that was already active; per-subject means of the alarm.
4. label alignment in the driving dataset: tracking of the deployed output against the centred +-45-s RT, against the RT of the
   past 90 s, and against the centred RT with the output shifted by a lag.
5. one Holm family for all 14 deep models of main-text Table 4 instead of two.
6. lagged ridge: ridge on the DE of the last 38 windows (as the GRU), nested leave-one-subject-out, both datasets.
7. gamma band and transfer: the SEED-VIG ridge and index with and without gamma applied unchanged to the driving dataset
   (cleaned and raw release, mastoid reference), and the ridge retrained there without gamma.
8. alarm threshold in units of the SD of the smoothed instead of the unsmoothed calibration output.
9. EEGNet with incremental alignment against the ridge in the driving dataset.
10. greedy electrode selection with the subject instead of the session as the unit that is held out (21 folds).
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vig import alarms as al                                                  # noqa: E402
from vig import cao_data as cd                                                # noqa: E402
from vig.constants import ALL_CHANNELS, GREEDY8                               # noqa: E402
from vig.data import load_meta                                                # noqa: E402
from vig.external_cao2019 import _events, trials                              # noqa: E402
from vig.metrics import (ALPHAS, bootstrap_ci, causal_ema, holm, macro_f1, paired_wilcoxon, pearson,   # noqa: E402
                         reg_scores, varmatch_params)
from vig.splits import inner_splits, outer_splits                             # noqa: E402

RUNS = ROOT / 'runs' / '2026-11-23'
BANDS5 = ((1, 4), (4, 8), (8, 14), (14, 31), (31, 50))
CAL = 38


def zcal(X, session):
    X = X.reshape(len(X), -1).astype(float)
    for s in np.unique(session):
        m = np.flatnonzero(session == s)
        r = X[m[:CAL]]
        X[m] = (X[m] - r.mean(0)) / (r.std(0) + 1e-6)
    return X


def nested_ridge(X, y, subject, session, mask, vm=False):
    """The protocol of vig/experiment.py for a ridge model (lambda and EMA by r, group 4-fold), closed form."""
    ok, out = np.isfinite(y), np.full(len(y), np.nan)
    fit = lambda A, b, lam: np.linalg.solve(A + lam * np.eye(len(b)), b)
    for s, tr, te in outer_splits(subject):
        parts = []
        for itr, iva in inner_splits(subject, tr):
            f = itr[ok[itr]]
            mu, yb = X[f].mean(0), y[f].mean()
            C = X[f] - mu
            parts.append((iva, mu, yb, C.T @ C, C.T @ (y[f] - yb)))
        best = (-np.inf,)
        for lam in 10.0 ** np.arange(8):
            o = np.full(len(y), np.nan)
            for iva, mu, yb, A, b in parts:
                o[iva] = (X[iva] - mu) @ fit(A, b, lam) + yb
            for a in ALPHAS:
                e = causal_ema(o[tr], a, session[tr])
                q = np.mean([pearson(e[i], y[tr][i]) for i in
                             ((subject[tr] == k) & mask[tr] for k in np.unique(subject[tr]))])
                if q > best[0]:
                    best = (q, lam, a, o[tr])
        _, lam, a, oof = best
        f = tr[ok[tr]]
        mu, yb = X[f].mean(0), y[f].mean()
        C = X[f] - mu
        p = causal_ema((X[te] - mu) @ fit(C.T @ C, C.T @ (y[f] - yb), lam) + yb, a, session[te])
        if vm:
            v = varmatch_params(oof, a, session[tr], y[tr], mask[tr], subject[tr])
            p = v['true_mean'] + v['scale'] * (p - v['pred_mean'])
        out[te] = p
    return out


def per_subject(p, y, subject, mask):
    return pd.DataFrame([reg_scores(p[i], y[i]) for i in ((subject == s) & mask for s in np.unique(subject))])


def compare(a, b):
    d = (b.r - a.r).values
    return dict(four={m: a[m].mean() for m in ('r', 'ccc', 'rmse', 'sdratio')},
                five={m: b[m].mean() for m in ('r', 'ccc', 'rmse', 'sdratio')},
                diff_r=d.mean(), ci=bootstrap_ci(d, 10000), p={m: paired_wilcoxon(a[m], b[m]) for m in ('r', 'ccc', 'rmse')})


def delta():
    out = {}
    m = load_meta()
    y, sub, ses, mask = m['perclos'], m['subject'], m['session'], m['t'] >= CAL
    raw = np.load(ROOT / 'data/raw_cache/raw200_causal.npy', mmap_mode='r')
    ch, w, f = [ALL_CHANNELS.index(c) for c in GREEDY8], np.hanning(1600), np.fft.rfftfreq(1600, 1 / 200)
    D = np.zeros((len(raw), 8, 5))
    for i in range(0, len(raw), 885):
        x = np.asarray(raw[i:i + 885][:, ch], float)
        P = np.abs(np.fft.rfft((x - x.mean(2, keepdims=True)) * w)) ** 2
        D[i:i + 885] = np.stack([0.5 * np.log(P[:, :, (f >= lo) & (f < hi)].mean(2) + 1e-12) for lo, hi in BANDS5], -1)
    X4, X5 = zcal(D[:, :, 1:], ses), zcal(D, ses)
    sc = lambda X, vm=False: per_subject(nested_ridge(X, y, sub, ses, mask, vm), y, sub, mask)
    out['seedvig'] = compare(sc(X4), sc(X5))
    out['seedvig']['ccc_vm'] = [sc(X4, True).ccc.mean(), sc(X5, True).ccc.mean()]
    m = cd.load_meta()
    y, sub, ses = m['perclos'], m['subject'], m['session']
    mask = np.isfinite(y) & (m['t'] >= CAL)
    ch = [cd.ALL.index(c) for c in GREEDY8]
    E = np.load(cd.CACHE / 'de_causal.npy', mmap_mode='r')[:, ch].astype(float)
    d = 0.5 * np.load(cd.CACHE / 'pow.npy', mmap_mode='r')[:, ch, :1].astype(float)
    sc = lambda X: per_subject(nested_ridge(X, y, sub, ses, mask), y, sub, mask)
    out['driving'] = compare(sc(zcal(E, ses)), sc(zcal(np.concatenate([d, E], 2), ses)))
    return out


def by_duration(rows):
    r = np.array(rows, float)
    q = lambda v: dict(n=len(v), median=np.median(v), q1=np.percentile(v, 25), q3=np.percentile(v, 75))
    return dict(q(r[:, 0]), detected=r[:, 1].mean(),
                bins={f'{lo}-{hi} min': dict(n=int(i.sum()), detected=r[i, 1].mean())
                      for lo, hi in ((0, 2), (2, 5), (5, 'inf')) for i in [(r[:, 0] > lo) & (r[:, 0] <= float(hi))]})


def episodes():
    m = load_meta()
    info = json.loads((RUNS / 'realtime__Ridge-8/exp.json').read_text())
    S = al.sessions(m, {'Ridge-8': np.load(RUNS / 'realtime__Ridge-8/predictions.npz')['out']}, {'Ridge-8': info})
    op = pd.read_csv(RUNS / 'alarm_operating_points.csv')
    op = op[(op.system == 'Ridge-8, relative') & (op.events == 'abs')].set_index('subject')
    rows, first, again = [], 0, 0
    for s in S:
        o, ev = op.loc[s['subject']], al.true_events(s['y'], 'abs')
        trig, act = al.alarm_triggers(s['raw']['Ridge-8'], 'rel', o.alpha, o.level, int(o.m))
        rows += [((b - a) * 8 / 60, ((trig >= a - al.TOL) & (trig < b)).any()) for a, b in ev]
        for t in trig:
            if not any(a - al.TOL <= t < b + al.TOL for a, b in ev):
                again += bool(act[t - 1]); first += not act[t - 1]
    out = dict(seedvig=by_duration(rows), false_alarms=dict(first=first, retrigger=again),
               per_subject_mean=dict(detected=op.det_rate.mean(), fa_h=op.fa_h.mean()))
    m = cd.load_meta()
    raw = np.load(RUNS / 'cao/realtime__Ridge-ours8/predictions.npz')['raw'].astype(float)
    op = pd.read_csv(RUNS / 'cao/cao_alarm_subjects.csv')
    op = op[op.system == 'Ridge-ours8'].set_index('subject')
    rows = []
    for s in np.unique(m['session']):
        i = np.flatnonzero(m['session'] == s)
        e = m['event'][i].astype(bool).copy()
        e[:CAL] = False
        ev = [r for r in al.merge(al.runs_of(e)) if r[1] - r[0] >= al.MIN_LEN]
        a, k, mm = ast.literal_eval(op.loc[m['subject'][i[0]]].setting)
        trig, _ = al.alarm_triggers(raw[i], 'rel', a, k, int(mm))
        rows += [((b - c) * 8 / 60, ((trig >= c - al.TOL) & (trig < b)).any()) for c, b in ev]
    out['driving'] = by_duration(rows)
    w = {k: v['n'] / out['driving']['n'] for k, v in out['driving']['bins'].items()}
    out['seedvig_rate_at_driving_durations'] = sum(w[k] * out['seedvig']['bins'][k]['detected'] for k in w)
    return out


def alignment():
    m = cd.load_meta()
    Z = np.load(RUNS / 'cao2019_traces.npz')
    rows = []
    for si, f in enumerate(cd.files()):
        i = np.flatnonzero(m['session'] == si)
        typ, lat = _events(f)
        T = trials(typ, lat, cd.FS)
        on, rt, end = T.onset_s.values, T.rt_s.values, (np.arange(len(i)) + 1) * 8.0
        past = np.array([np.median(rt[s]) if s.any() else np.nan for s in
                         ((on >= e - 90) & (on + rt < e) for e in end)])
        o, y = causal_ema(Z[f'A_cpz|{f.stem}|raw'], 0.9, np.zeros(len(i))), m['perclos'][i]
        t = np.arange(len(i))
        g = lambda L, k=0: (lambda q: spearmanr(o[k:][q], L[:len(L) - k][q])[0])(
            np.isfinite(L[:len(L) - k]) & (t[:len(L) - k] >= CAL))
        rows.append(dict(subject=m['subject'][i[0]], centred=g(y), past=g(past), **{f'lag{k}': g(y, k) for k in range(13)}))
    D = pd.DataFrame(rows).groupby('subject').mean()
    lag = {8 * k: D[f'lag{k}'].mean() for k in range(13)}
    return dict(centred=D.centred.mean(), past_90s=D.past.mean(), p=paired_wilcoxon(D.centred, D.past), lag_s=lag,
                best_lag_s=max(lag, key=lag.get))


def lagged(which):
    if which == 'seedvig':
        from vig.data import channel_idx, load_de
        m = load_meta()
        X, y = load_de('causal', 'calib')[:, channel_idx(GREEDY8)], m['perclos']
        ref = RUNS / 'realtime__Ridge-8'
    else:
        m = cd.load_meta()
        X, y = np.load(cd.CACHE / 'de_causal.npy', mmap_mode='r')[:, [cd.ALL.index(c) for c in GREEDY8]], m['perclos']
        X = zcal(np.asarray(X), m['session'])
        ref = RUNS / 'cao/realtime__Ridge-ours8'
    X = np.clip(np.asarray(X).reshape(len(y), -1), -10, 10).astype(np.float32)
    ses, sub, ok = m['session'], m['subject'], np.isfinite(y)
    mask, n, d = ok & (m['t'] >= CAL), len(y), X.shape[1]
    first = np.arange(n) - m['t']
    Z = np.empty((n, 38 * d), np.float32)
    for k in range(38):
        Z[:, k * d:(k + 1) * d] = X[np.maximum(np.arange(n) - k, first)]
    P = {}
    for s in np.unique(sub):
        A, b = Z[(sub == s) & ok], y[(sub == s) & ok]
        P[s] = (len(b), A.sum(0, dtype=float), (A.T @ A).astype(float), b.sum(), (A.T @ b.astype(np.float32)).astype(float))
    lams = 10.0 ** np.arange(9)

    def solve(S, L):
        N, sx, A, sy, b = (sum(P[s][i] for s in S) for i in range(5))
        w, V = np.linalg.eigh(A - np.outer(sx, sx) / N)
        c = V.T @ (b - sx * sy / N)
        return [(V @ (c / (np.maximum(w, 0) + lam)), sx / N, sy / N) for lam in L]
    out = np.full(n, np.nan)
    for s, tr, te in outer_splits(sub):
        O = np.full((len(lams), n), np.nan)
        for itr, iva in inner_splits(sub, tr):
            for j, (w, mu, c) in enumerate(solve(np.unique(sub[itr]), lams)):
                O[j, iva] = (Z[iva] - mu) @ w + c
        best = (-np.inf,)
        for j in range(len(lams)):
            for a in ALPHAS:
                e = causal_ema(O[j][tr], a, ses[tr])
                q = np.mean([pearson(e[i], y[tr][i]) for i in ((sub[tr] == k) & mask[tr] for k in np.unique(sub[tr]))])
                if q > best[0]:
                    best = (q, j, a)
        w, mu, c = solve(np.unique(sub[tr]), [lams[best[1]]])[0]
        out[te] = causal_ema((Z[te] - mu) @ w + c, best[2], ses[te])
    a, b = per_subject(out, y, sub, mask), per_subject(np.load(ref / 'predictions.npz')['out'].astype(float), y, sub, mask)
    dr = (a.r - b.r).values
    return dict(lagged={k: a[k].mean() for k in ('r', 'ccc', 'rmse')}, ridge={k: b[k].mean() for k in ('r', 'ccc', 'rmse')},
                diff_r=dr.mean(), ci=bootstrap_ci(dr, 10000), p=paired_wilcoxon(a.r, b.r))


def gamma_transfer():
    from vig.data import channel_idx, load_de
    m = load_meta()
    X, y = load_de('causal', 'calib')[:, channel_idx(GREEDY8)], m['perclos']

    def fit(A):
        mu = A.mean(0)
        return np.linalg.solve((A - mu).T @ (A - mu) + 1e6 * np.eye(A.shape[1]), (A - mu).T @ (y - y.mean()))
    w4, w3 = fit(X.reshape(len(X), -1)), fit(X[:, :, :3].reshape(len(X), -1))
    res = {}
    for name, cache in (('cleaned', cd.CACHE), ('raw', cd.CACHE.parent / 'cao_cache_raw')):
        c = cd.load_meta(cache)
        ses, sub, L = c['session'], c['subject'], c['perclos']
        Z = zcal(np.load(cache / 'de_causal.npy', mmap_mode='r')[:, [cd.ALL.index(k) for k in GREEDY8]], ses).reshape(-1, 8, 4)
        outs = dict(ridge=Z.reshape(len(Z), -1) @ w4, ridge_no_gamma=Z[:, :, :3].reshape(len(Z), -1) @ w3,
                    index=(Z * [1, 1, 0, -1]).sum(2).mean(1), index_no_gamma=(Z * [1, 1, 0, 0]).sum(2).mean(1),
                    minus_gamma=-Z[:, :, 3].mean(1))
        R = {}
        for k, o in outs.items():
            o = causal_ema(o, 0.9, ses)
            r = pd.Series({s: spearmanr(o[i], L[i])[0] for s in np.unique(ses)
                           for i in [(ses == s) & np.isfinite(L) & (c['t'] >= CAL)]})
            R[k] = r.groupby([sub[ses == s][0] for s in r.index]).mean()
        res[name] = {k: v.mean() for k, v in R.items()}
        res[name]['p_ridge'] = paired_wilcoxon(R['ridge'], R['ridge_no_gamma'])
        res[name]['p_index'] = paired_wilcoxon(R['index'], R['index_no_gamma'])
        if name == 'cleaned':
            mask = np.isfinite(L) & (c['t'] >= CAL)
            a, b = (per_subject(nested_ridge(Z[:, :, :k].reshape(len(Z), -1), L, sub, ses, mask), L, sub, mask).r for k in (4, 3))
            res['retrained'] = dict(ridge=a.mean(), ridge_no_gamma=b.mean(), p=paired_wilcoxon(a, b))
    return res


def smoothed_threshold():
    """relative rule with mean and SD of the smoothed calibration output; operating points chosen as in vig/alarms.py"""
    def trig(raw, a, k, mm):
        s = al.ema(raw, a)
        act = al.sustained(s > s[:CAL].mean() + k * s[:CAL].std(), mm)
        act[:CAL] = False
        out, last = [], -10 ** 9
        for t in np.flatnonzero(act):
            if not act[t - 1] or t - last >= al.REARM:
                out.append(t); last = t
        return np.array(out, int), act
    import itertools
    m = load_meta()
    info = json.loads((RUNS / 'realtime__Ridge-8/exp.json').read_text())
    S = al.sessions(m, {'x': np.load(RUNS / 'realtime__Ridge-8/predictions.npz')['out']}, {'x': info})
    ev, rows = [al.true_events(s['y'], 'abs') for s in S], []
    for a, k, mm in itertools.product(al.ALPHAS, al.KS, al.MS):
        for s, e in zip(S, ev):
            d, f, dl = al.score_session(e, *trig(s['raw']['x'], a, k, mm))
            rows.append(dict(alpha=a, level=k, m=mm, subject=s['subject'], n_ev=len(e), det=d, fa=f,
                             hours=(len(s['y']) - CAL) * 8 / 3600, on=0, delays=dl))
    D = pd.DataFrame(rows).groupby(['alpha', 'level', 'm', 'subject']).agg(
        dict(n_ev='sum', det='sum', fa='sum', hours='sum', on='sum', delays='sum')).reset_index()
    op = al.nested_operating_point(D)
    best = op.groupby(['alpha', 'level', 'm']).size().idxmax()
    c, Zt, d, n, f, h, rd, rng = cd.load_meta(), np.load(RUNS / 'cao2019_traces.npz'), 0, 0, 0, 0.0, 0.0, np.random.default_rng(0)
    for si, p in enumerate(cd.files()):
        raw = Zt[f'A_cpz|{p.stem}|raw']
        e = c['event'][c['session'] == si].astype(bool).copy()
        e[:CAL] = False
        E = [r for r in al.merge(al.runs_of(e)) if r[1] - r[0] >= al.MIN_LEN]
        T, act = trig(raw, best[0], best[1], int(best[2]))
        x = al.score_session(E, T, act)
        d += x[0]; f += x[1]; n += len(E); h += (len(raw) - CAL) * 8 / 3600
        if len(T):
            rd += np.mean([al.score_session(E, np.sort(rng.choice(np.arange(CAL, len(raw)), len(T), replace=False)), act)[0]
                           for _ in range(200)])
    return dict(seedvig=dict(detected=op.det.sum() / op.n_ev.sum(), fa_h=op.fa.sum() / op.hours.sum(), setting=[float(v) for v in best]),
                driving=dict(detected=d / n, random=rd / n, fa_h=f / h))


def eegnet_driving():
    m = cd.load_meta()
    y, sub = m['perclos'], m['subject']
    mask = np.isfinite(y) & (m['t'] >= CAL)
    from vig.paper import same_correction_ccc
    L = lambda k: np.load(RUNS / f'cao/realtime__{k}/predictions.npz')['out'].astype(float)
    a, b = (per_subject(L(k), y, sub, mask) for k in ('Ridge-ours8', 'EEGNet-ours8-reg-incEA'))
    d = (b.r - a.r).values
    lab, ml = m['label'], (m['label'] >= 0) & (m['t'] >= CAL)
    f1 = lambda k: np.array([macro_f1(L(k)[i].argmax(1), lab[i]) for i in ((sub == s) & ml for s in np.unique(sub))])
    f, g = f1('LR-ours8'), f1('EEGNet-ours8-cls-incEA')
    return dict(r=b.r.mean(), diff=d.mean(), ci=bootstrap_ci(d, 10000), p_r=paired_wilcoxon(a.r, b.r), macroF1=g.mean(), lr=f.mean(),
                p_macroF1=paired_wilcoxon(f, g), ccc_same=same_correction_ccc(L('EEGNet-ours8-reg-incEA'), y, sub, mask))


def greedy_by_subject():
    from joblib import Parallel, delayed
    from vig.channels import _inner_f1
    from vig.data import load_de
    m = load_meta()
    E, lab, res = load_de('lds', 'full'), m['label'], {}
    for unit in ('session', 'subject'):
        folds = [(np.flatnonzero(m[unit] != s), np.flatnonzero(m[unit] == s)) for s in np.unique(m[unit])]
        chosen = []
        for _ in range(8):
            left = [i for i in range(len(ALL_CHANNELS)) if i not in chosen]
            chosen.append(left[int(np.argmax(Parallel(n_jobs=4)(delayed(_inner_f1)(E, lab, m['subject'], folds, chosen + [i])
                                                                for i in left)))])
        res[unit] = [ALL_CHANNELS[i] for i in chosen]
    return res


def one_family():
    m = load_meta()
    mask, y, sub, lab = m['t'] >= CAL, m['perclos'], m['subject'], m['label']
    base = ['EEGNet-8', 'Shallow-8', 'Conformer-8', 'CBraMod-8', 'LaBraM-8', 'CBraModLP-8', 'EEGNet-17', 'Shallow-17',
            'Conformer-17', 'CBraMod-17', 'LaBraM-17', 'CBraModLP-17', 'VIGNet-8', 'ICNN-8']
    L = lambda n: np.load(RUNS / f'realtime__{n}/predictions.npz')['out'].astype(float)
    R = {n: per_subject(L(f'{n}-reg'), y, sub, mask) for n in base}
    ref, out = per_subject(L('Ridge-8'), y, sub, mask), {}
    for k in ('r', 'ccc', 'rmse'):
        out[k] = dict(zip(base, holm([paired_wilcoxon(ref[k], R[n][k]) for n in base])))
    f1 = lambda n: np.array([macro_f1(L(n)[i].argmax(1), lab[i]) for i in ((sub == s) & mask for s in np.unique(sub))])
    out['macroF1'] = dict(zip(base, holm([paired_wilcoxon(f1('LR-8'), f1(f'{n}-cls')) for n in base])))
    return out


if __name__ == '__main__':
    parts = dict(delta=delta, episodes=episodes, alignment=alignment, one_holm_family=one_family, gamma_transfer=gamma_transfer,
                 smoothed_threshold=smoothed_threshold, eegnet_driving=eegnet_driving, greedy_by_subject=greedy_by_subject,
                 lagged_seedvig=lambda: lagged('seedvig'), lagged_driving=lambda: lagged('driving'))
    out = ROOT / 'runs' / '2026-12-27' / 'review_checks.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    for k in sys.argv[1:] or parts:                                # python scripts/review_checks.py [part ...]
        res[k] = parts[k]()
        out.write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))
