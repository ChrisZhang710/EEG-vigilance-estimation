"""
P7 (2026-11-27): analyses answering the simulated review (TODO P7). CPU parts; the GPU runs are blocks p7_ea / p7_fm in
configs/experiments.yaml and vig/fm_curves.py.

  python run_all.py p7 --date 2026-11-23     -> runs/<date>/p7_*.csv (tables / macros are written by `paper`)

All choices below were fixed before running:
P7-3  robust calibration statistics: z-score and alarm centre / spread from the median and MAD x 1.4826 of the 38
      calibration windows (runs realtime__Ridge-8-rob, -rob-VM, LR-8-rob; alarm rule 'relrob').
      Artefact injection: for every test person, a share p in {5, 10, 20 %} of the calibration windows (numpy seed
      20261127 + p) gets, on each of the 8 electrodes, a 0.3-Hz sine of 100 uV amplitude (200 uV peak-to-peak,
      random phase, gain 0.5-1.5 per electrode) plus white noise band-passed 20-90 Hz with 30 uV RMS. The leave-one-
      subject-out Ridge-8 of each fold (lambda as chosen in the run) is refitted on the training people and applied
      with mean / SD vs. median / MAD calibration; deployed alarm rule (alpha 0.8, k 4, m 8, re-arm 38).
      Calibration PERCLOS: mean PERCLOS of the 38 calibration windows vs. the person's detection rate and misses
      (P1-7 nested operating points, Ridge-8 relative, PERCLOS >= 0.70 events).
P7-4  alarm timing of Ridge-8 relative (P1-7 nested operating points): first trigger relative to the event start
      (first window with PERCLOS >= 0.70); detection definitions: [start - 64 s, end), [start - 64 s, start + 60 s],
      [start - 64 s, start + half the event). Overlapping windows: 8-s windows every 2 s from the raw EEG, Ridge-8 of
      each fold refitted on the 8-s training features, PERCLOS linearly interpolated to the window centres, EMA
      alpha_2s = alpha^(1/4), m x 4, re-arm, event length / gap / tolerance x 4, calibration = the windows inside the
      first 304 s; operating point chosen on the other 20 people as in P1-7. The 8-s step is recomputed by the same code.
P7-6  external validation (Cao 2019, deployed model A): missing electrodes by the nearest single electrode
      (POZ -> PZ, PO4 -> O2, P2 -> PZ) instead of the mean of neighbours, and the average of the 30 electrodes as
      reference; per-person tracking rho compared with the primary variant (CPz, neighbour means).
P7-7  how often each electrode was chosen by the nested greedy selection.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .constants import ALL_CHANNELS, CALIB_WINDOWS, GREEDY8, ROOT
from .metrics import causal_ema, ccc, holm, pearson

WIN_S = 8
SEED7 = 20261127


# ----------------------------------------------------------------------------- shared
def _raw_sessions():
    """{npy_session: (file, subject)} of the SEED-VIG recordings."""
    from .prepare import find_dataset
    raw_dir, _, _ = find_dataset(None)
    sm = pd.read_csv(ROOT / 'data' / 'session_map.csv')
    return {int(r.npy_session): (raw_dir / r.session_name, int(r.subject)) for r in sm.itertuples()}


def _fold_info(out_dir, run):
    return json.loads((Path(out_dir) / run / 'exp.json').read_text())['folds']


def _ridge_fold(Xtr, ytr, lam):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=lam).fit(Xtr.reshape(len(Xtr), -1), ytr)


def _norm(F, calib_idx, robust):
    ref = F[calib_idx]
    if robust:
        med = np.median(ref, 0)
        return (F - med) / (1.4826 * np.median(np.abs(ref - med), 0) + 1e-6)
    return (F - ref.mean(0)) / (ref.std(0) + 1e-6)


# ----------------------------------------------------------------------------- P7-3
def calib_robust(out_dir):
    from .alarms import alarm_triggers, score_session, true_events
    from .data import _load_grid, channel_idx, load_meta, zscore_sessions
    from .prepare import read_raw
    from .deploy import window_de
    from scipy.signal import butter, sosfilt
    meta = load_meta()
    ch = channel_idx(GREEDY8)
    E_raw = _load_grid('causal')[:, ch, :]                                  # un-normalised per-window DE
    y = meta['perclos'].astype(float)
    sess, subj, t = meta['session'], meta['subject'], meta['t']
    Xs = zscore_sessions(E_raw.copy(), sess, 'calib'); Xr = zscore_sessions(E_raw.copy(), sess, 'calibrob')
    fi_s, fi_r = _fold_info(out_dir, 'realtime__Ridge-8'), _fold_info(out_dir, 'realtime__Ridge-8-rob')
    files = _raw_sessions()
    rows = []
    sos = butter(4, [20, 90], btype='band', fs=200, output='sos')
    for p in (0.0, 0.05, 0.10, 0.20):
        rng = np.random.default_rng(SEED7 + int(round(100 * p)))
        res = {('std', s): None for s in np.unique(subj)}
        for s in np.unique(subj):
            tr = subj != s
            models = {}
            for kind, X, fi in (('std', Xs, fi_s), ('rob', Xr, fi_r)):
                models[kind] = (_ridge_fold(X[tr], y[tr], fi[str(s)]['hp']['alpha']), fi[str(s)]['alpha'])
            for ss in np.unique(sess[subj == s]):
                m = np.where(sess == ss)[0]
                F = E_raw[m].copy()
                n_bad = int(round(p * CALIB_WINDOWS))
                if n_bad:
                    data, fs = read_raw(files[int(ss)][0])
                    data = data[:, [ALL_CHANNELS.index(c) for c in GREEDY8]]
                    for w in rng.choice(CALIB_WINDOWS, n_bad, replace=False):
                        seg = data[w * WIN_S * fs:(w + 1) * WIN_S * fs].copy()
                        tt = np.arange(len(seg)) / fs
                        drift = 100.0 * np.sin(2 * np.pi * 0.3 * tt[:, None] + rng.uniform(0, 2 * np.pi))
                        drift = drift * rng.uniform(0.5, 1.5, len(GREEDY8))[None, :]
                        emg = sosfilt(sos, rng.normal(0, 1, seg.shape), axis=0)
                        emg = emg / emg.std(0, keepdims=True) * 30.0
                        F[w] = window_de(seg + drift + emg, fs)
                for kind in ('std', 'rob'):
                    mdl, a = models[kind]
                    Z = _norm(F, np.arange(CALIB_WINDOWS), kind == 'rob')
                    raw = mdl.predict(Z.reshape(len(Z), -1))
                    disp = causal_ema(raw, a, np.zeros(len(raw), int))
                    k = t[m] >= CALIB_WINDOWS
                    ev = true_events(y[m], 'abs')
                    trig, act = alarm_triggers(raw, 'rel' if kind == 'std' else 'relrob', 0.8, 4.0, 8)
                    d, fa, _ = score_session(ev, trig, act)
                    rows.append(dict(p=p, kind=kind, subject=int(s), session=int(ss), r=pearson(disp[k], y[m][k]),
                                     ccc=ccc(disp[k], y[m][k]), n_ev=len(ev), det=d, fa=fa,
                                     hours=(len(m) - CALIB_WINDOWS) * WIN_S / 3600))
    D = pd.DataFrame(rows)
    D.to_csv(Path(out_dir) / 'p7_artefact_sessions.csv', index=False)
    per = D.groupby(['p', 'kind', 'subject']).agg(r=('r', 'mean'), ccc=('ccc', 'mean'), n_ev=('n_ev', 'sum'),
                                                   det=('det', 'sum'), fa=('fa', 'sum'), hours=('hours', 'sum')).reset_index()
    summ = []
    for (p, kind), g in per.groupby(['p', 'kind']):
        summ.append(dict(p=p, kind=kind, r=g.r.mean(), ccc=g.ccc.mean(), det_rate=g.det.sum() / g.n_ev.sum(),
                         fa_h=g.fa.sum() / g.hours.sum()))
    S = pd.DataFrame(summ)
    tests = []
    for p, g in per.groupby('p'):
        a, b = g[g.kind == 'std'].set_index('subject'), g[g.kind == 'rob'].set_index('subject')
        for mtr in ('r', 'ccc'):
            tests.append(dict(p=p, metric=mtr, std=a[mtr].mean(), rob=b[mtr].mean(),
                              p_value=float(stats.wilcoxon(a[mtr], b[mtr]).pvalue)))
    S.to_csv(Path(out_dir) / 'p7_artefact_summary.csv', index=False)
    pd.DataFrame(tests).to_csv(Path(out_dir) / 'p7_artefact_tests.csv', index=False)
    return S


def robust_alarms(out_dir):
    """Nested alarm operating points (as P1-7) for Ridge-8 with mean / SD and Ridge-8-rob with median / MAD."""
    from .alarms import nested_operating_point, sessions, sweep
    from .data import load_meta
    meta = load_meta()
    outs, infos = {}, {}
    for n in ('Ridge-8', 'Ridge-8-rob'):
        outs[n] = np.load(Path(out_dir) / f'realtime__{n}' / 'predictions.npz')['out']
        infos[n] = json.loads((Path(out_dir) / f'realtime__{n}' / 'exp.json').read_text())
    S = sessions(meta, outs, infos)
    rows = []
    for n, rule in (('Ridge-8', 'rel'), ('Ridge-8-rob', 'relrob')):
        op = nested_operating_point(sweep(S, n, rule, 'abs'))
        op['system'] = n
        rows.append(op)
    O = pd.concat(rows)
    O.to_csv(Path(out_dir) / 'p7_robust_alarm_subjects.csv', index=False)
    a, b = O[O.system == 'Ridge-8'].set_index('subject'), O[O.system == 'Ridge-8-rob'].set_index('subject')
    k = [s for s in a.index if a.loc[s, 'n_ev'] > 0]
    res = dict(std_det=a.det.sum() / a.n_ev.sum(), std_fa=a.fa.sum() / a.hours.sum(),
               rob_det=b.det.sum() / b.n_ev.sum(), rob_fa=b.fa.sum() / b.hours.sum(),
               p_det=float(stats.wilcoxon(a.loc[k, 'det_rate'], b.loc[k, 'det_rate']).pvalue)
               if np.any(a.loc[k, 'det_rate'].values != b.loc[k, 'det_rate'].values) else 1.0,
               p_fa=float(stats.wilcoxon(a.fa_h, b.fa_h).pvalue) if np.any(a.fa_h.values != b.fa_h.values) else 1.0)
    return res


def calib_perclos(out_dir):
    from .data import load_meta
    meta = load_meta()
    op = pd.read_csv(Path(out_dir) / 'alarm_operating_points.csv')
    op = op[(op.system == 'Ridge-8, relative') & (op.events == 'abs')].set_index('subject')
    cp = {int(s): float(meta['perclos'][(meta['subject'] == s) & (meta['t'] < CALIB_WINDOWS)].mean())
          for s in np.unique(meta['subject'])}
    D = pd.DataFrame([dict(subject=s, calib_perclos=cp[s], n_ev=int(op.loc[s, 'n_ev']), det=int(op.loc[s, 'det']),
                           misses=int(op.loc[s, 'n_ev'] - op.loc[s, 'det']), fa=int(op.loc[s, 'fa'])) for s in cp])
    D['det_rate'] = D.det / D.n_ev.replace(0, np.nan)
    ev = D[D.n_ev > 0]
    rho_det, p_det = stats.spearmanr(ev.calib_perclos, ev.det_rate)
    rho_miss, p_miss = stats.spearmanr(D.calib_perclos, D.misses)
    D.to_csv(Path(out_dir) / 'p7_calib_perclos.csv', index=False)
    hi = D[D.calib_perclos > 0.35]
    return dict(rho_det=float(rho_det), p_det=float(p_det), rho_miss=float(rho_miss), p_miss=float(p_miss),
                n_hi=len(hi), hi_misses=int(hi.misses.sum()), all_misses=int(D.misses.sum()),
                hi_subjects=';'.join(f'{r.subject}:{r.calib_perclos:.2f}:{r.det}/{r.n_ev}' for r in hi.itertuples()))


def cross_session_baseline(out_dir):
    """Subjects 4 and 5 (two sessions each): calibration statistics from the OTHER session's first 5 min."""
    from .data import _load_grid, channel_idx, load_meta, zscore_sessions
    meta = load_meta()
    E = _load_grid('causal')[:, channel_idx(GREEDY8), :]
    y = meta['perclos'].astype(float); sess, subj, t = meta['session'], meta['subject'], meta['t']
    X = zscore_sessions(E.copy(), sess, 'calib')
    fi = _fold_info(out_dir, 'realtime__Ridge-8')
    rows = []
    for s in (4, 5):
        tr = subj != s
        mdl = _ridge_fold(X[tr], y[tr], fi[str(s)]['hp']['alpha']); a = fi[str(s)]['alpha']
        ss = np.unique(sess[subj == s])
        for i, cur in enumerate(ss):
            other = ss[1 - i]
            m = np.where(sess == cur)[0]; mo = np.where(sess == other)[0]
            k = t[m] >= CALIB_WINDOWS
            for base, ref in (('own', E[m[:CALIB_WINDOWS]]), ('other session', E[mo[:CALIB_WINDOWS]])):
                Z = (E[m] - ref.mean(0)) / (ref.std(0) + 1e-6)
                d = causal_ema(mdl.predict(Z.reshape(len(Z), -1)), a, np.zeros(len(m), int))
                rows.append(dict(subject=s, session=int(cur), baseline=base, r=pearson(d[k], y[m][k]),
                                 ccc=ccc(d[k], y[m][k]), bias=float(np.mean(d[k] - y[m][k]))))
    D = pd.DataFrame(rows)
    D.to_csv(Path(out_dir) / 'p7_cross_session.csv', index=False)
    return D


# ----------------------------------------------------------------------------- P7-4
def _events_scaled(y, start, min_len, gap, thr=0.70):
    from .alarms import runs_of
    mask = y >= thr
    mask[:start] = False
    rs = runs_of(mask)
    out = []
    for s, e in rs:
        if out and s - out[-1][1] < gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return [r for r in out if r[1] - r[0] >= min_len]


def _triggers(raw, alpha, k, m, calib, rearm):
    from .alarms import ema, sustained
    sig = ema(raw, alpha)
    c = raw[:calib]
    act = sustained(sig > c.mean() + k * (c.std() + 1e-12), m)
    act[:calib] = False
    trig, last = [], -10 ** 9
    for i in np.where(act)[0]:
        if not act[i - 1] or i - last >= rearm:
            trig.append(i); last = i
    return np.array(trig, int)


def _score(ev, trig, tol, end_fn):
    det, delays = 0, []
    for s, e in ev:
        w = trig[(trig >= s - tol) & (trig < end_fn(s, e))]
        if len(w):
            det += 1; delays.append(w[0] - s)
    fa = sum(1 for t_ in trig if not any(s - tol <= t_ < e + tol for s, e in ev))
    return det, fa, delays


def alarm_timing(out_dir):
    """Trigger time relative to the event start, and three detection definitions (8-s windows, P1-7 settings)."""
    from .alarms import TOL, sessions, true_events, alarm_triggers
    from .data import load_meta
    meta = load_meta()
    out = np.load(Path(out_dir) / 'realtime__Ridge-8' / 'predictions.npz')['out']
    info = json.loads((Path(out_dir) / 'realtime__Ridge-8' / 'exp.json').read_text())
    S = sessions(meta, {'Ridge-8': out}, {'Ridge-8': info})
    op = pd.read_csv(Path(out_dir) / 'alarm_operating_points.csv')
    op = op[(op.system == 'Ridge-8, relative') & (op.events == 'abs')].set_index('subject')
    defs = {'start-64 s .. end': lambda s, e: e, 'start-64 s .. start+60 s': lambda s, e: s + 8,
            'start-64 s .. middle': lambda s, e: s + max((e - s) // 2, 1)}
    tot = {k: [0, 0] for k in defs}
    lead = []
    for s in S:
        o = op.loc[s['subject']]
        trig, act = alarm_triggers(s['raw']['Ridge-8'], 'rel', o.alpha, o.level, int(o.m))
        ev = true_events(s['y'], 'abs')
        for k, fn in defs.items():
            d, _, _ = _score(ev, trig, TOL, fn)
            tot[k][0] += d; tot[k][1] += len(ev)
        _, _, dl = _score(ev, trig, TOL, defs['start-64 s .. end'])
        lead += [x * WIN_S for x in dl]
    lead = np.array(lead, float)
    res = dict(n_detected=len(lead), before=float(np.mean(lead < 0)), within30=float(np.mean((lead >= 0) & (lead <= 30))),
               median=float(np.median(lead)), q1=float(np.percentile(lead, 25)), q3=float(np.percentile(lead, 75)))
    for k, (d, n) in tot.items():
        res[f'det@{k}'] = d / n
    return res


def _de_step(data, fs, step_s):
    n, st = WIN_S * fs, int(step_s * fs)
    k = (len(data) - n) // st + 1
    from .deploy import window_de
    return np.stack([window_de(data[i * st:i * st + n], fs) for i in range(k)])


def overlap_windows(out_dir, steps=(8, 2)):
    """Ridge-8 relative alarm with 8-s windows every `step` seconds (nested operating point as P1-7)."""
    from .data import _load_grid, channel_idx, load_meta, zscore_sessions
    from .prepare import read_raw
    meta = load_meta()
    ch = channel_idx(GREEDY8)
    E8 = _load_grid('causal')[:, ch, :]
    X8 = zscore_sessions(E8.copy(), meta['session'], 'calib')
    y8 = meta['perclos'].astype(float)
    fi = _fold_info(out_dir, 'realtime__Ridge-8')
    files = _raw_sessions()
    from .alarms import ALPHAS, FA_BUDGET, KS, MS, REARM, MIN_LEN, GAP, TOL
    res = {}
    for step in steps:
        q = WIN_S // step                                                         # windows per 8 s
        calib = int((CALIB_WINDOWS * WIN_S - WIN_S) / step) + 1                   # windows inside the first 304 s
        sess_data = []
        for ss, (f, s) in files.items():
            data, fs = read_raw(f)
            data = data[:, [ALL_CHANNELS.index(c) for c in GREEDY8]][:885 * WIN_S * fs]
            F = _de_step(data, fs, step)
            m = np.where(meta['session'] == ss)[0]
            centres8 = (np.arange(len(m)) + 0.5) * WIN_S
            centres = np.arange(len(F)) * step + WIN_S / 2
            yy = np.interp(centres, centres8, y8[m])
            mdl = _ridge_fold(X8[meta['subject'] != s], y8[meta['subject'] != s], fi[str(s)]['hp']['alpha'])
            Z = _norm(F, np.arange(calib), False)
            sess_data.append(dict(subject=s, raw=mdl.predict(Z.reshape(len(Z), -1)), y=yy))
        grid = [(a ** (1 / q) if a else 0.0, k, m * q) for a in ALPHAS for k in KS for m in MS]
        tab = {}
        for g in grid:
            per = {}
            for sd in sess_data:
                ev = _events_scaled(sd['y'], calib, MIN_LEN * q, GAP * q)
                trig = _triggers(sd['raw'], g[0], g[1], g[2], calib, REARM * q)
                d, fa, dl = _score(ev, trig, TOL * q, lambda s_, e_: e_)
                p = per.setdefault(sd['subject'], dict(n_ev=0, det=0, fa=0, hours=0.0, delays=[]))
                p['n_ev'] += len(ev); p['det'] += d; p['fa'] += fa; p['delays'] += [x * step for x in dl]
            tab[g] = per
        subs = sorted({sd['subject'] for sd in sess_data})
        hrs_s = {s: sum(len(sd['raw']) - calib for sd in sess_data if sd['subject'] == s) * step / 3600 for s in subs}
        out_rows = []
        for s in subs:
            cand = []                                                             # as alarms.choose: max detection
            for g in grid:                                                        # with FA/h <= budget, ties -> fewer FA
                oth = [o for o in subs if o != s]
                n_ev = sum(tab[g][o]['n_ev'] for o in oth); det = sum(tab[g][o]['det'] for o in oth)
                fa_h = sum(tab[g][o]['fa'] for o in oth) / sum(hrs_s[o] for o in oth)
                cand.append((fa_h, det / max(n_ev, 1), g))
            ok = [c for c in cand if c[0] <= FA_BUDGET] or [min(cand, key=lambda c: c[0])]
            best = (None, max(ok, key=lambda c: (c[1], -c[0]))[2])
            p = tab[best[1]][s]
            out_rows.append(dict(subject=s, setting=str(best[1]), n_ev=p['n_ev'], det=p['det'], fa=p['fa'],
                                 delays=p['delays'],
                                 hours=hrs_s[s]))
        O = pd.DataFrame(out_rows)
        dl = [d for x in O.delays for d in x]
        res[step] = dict(det_rate=O.det.sum() / O.n_ev.sum(), fa_h=O.fa.sum() / O.hours.sum(),
                         delay_median=float(np.median(dl)) if dl else np.nan, n_events=int(O.n_ev.sum()))
        O.drop(columns='delays').to_csv(Path(out_dir) / f'p7_overlap_step{step}.csv', index=False)
    return res


# ----------------------------------------------------------------------------- P7-6
def cao_variants(out_dir):
    from .deploy import MODEL_PATH, window_de
    from .external_cao2019 import (ALIAS, ROOT_DATA, _events, analyse_session, trials)
    from .external_ds004902 import read_set
    model = json.loads(Path(MODEL_PATH).read_text(encoding='utf-8'))
    near = {'POZ': 'PZ', 'PO4': 'O2', 'P2': 'PZ'}
    nb = {'POZ': ('PZ', 'OZ'), 'PO4': ('P4', 'O2'), 'P2': ('PZ', 'P4')}
    rows = []
    from .cao_data import files as recordings
    for f in recordings(ROOT_DATA):
        data, labels, fs = read_set(f)
        up = [ALIAS.get(l.upper(), l.upper()) for l in labels]
        typ, lat = _events(f)
        T = trials(typ, lat, fs)
        for var in ('cpz_nearest', 'avg_neighbours'):
            x = data - data[:, [up.index('CPZ')]] if var.startswith('cpz') else data - data.mean(1, keepdims=True)
            cols = []
            for c in model['channels']:
                if c in up:
                    cols.append(x[:, up.index(c)])
                elif var == 'cpz_nearest':
                    cols.append(x[:, up.index(near[c])])
                else:
                    a, b = nb[c]; cols.append(0.5 * (x[:, up.index(a)] + x[:, up.index(b)]))
            xx = np.stack(cols, 1)
            n = int(round(8 * fs)); k = len(xx) // n
            F = np.stack([window_de(xx[i * n:(i + 1) * n], fs) for i in range(k)])
            r = analyse_session(F, T, model, np.random.default_rng(0))
            rows.append(dict(variant=var, session=f.stem, subject=f.stem.split('_')[0], rho=r['rho'],
                             rho_partial=r['rho_partial']))
        print(f'{f.stem} done', flush=True)
    D = pd.DataFrame(rows)
    base = pd.read_csv(Path(out_dir) / 'external_cao2019_sessions.csv')
    base = base[base.variant == 'A_cpz'][['session', 'subject', 'rho', 'rho_partial']].assign(variant='cpz_neighbours')
    D = pd.concat([base, D], ignore_index=True)
    D.to_csv(Path(out_dir) / 'p7_cao_variants_sessions.csv', index=False)
    per = D.groupby(['variant', 'subject']).agg(rho=('rho', 'mean'), rho_partial=('rho_partial', 'mean')).reset_index()
    ref = per[per.variant == 'cpz_neighbours'].set_index('subject')
    out = []
    for v, g in per.groupby('variant'):
        g = g.set_index('subject')
        k = sorted(set(g.index) & set(ref.index))
        out.append(dict(variant=v, n=len(g), rho=g.rho.mean(), rho_partial=g.rho_partial.mean(),
                        n_pos=int((g.rho > 0).sum()), p_vs_primary=float(stats.wilcoxon(ref.loc[k, 'rho'], g.loc[k, 'rho']).pvalue)
                        if v != 'cpz_neighbours' else np.nan))
    O = pd.DataFrame(out)
    O.to_csv(Path(out_dir) / 'p7_cao_variants.csv', index=False)
    return O


# ----------------------------------------------------------------------------- P7-7
def nested_freq(out_dir):
    js = json.loads((Path(out_dir) / 'nested_channels.json').read_text())
    cnt = pd.Series([c for v in js.values() for c in v['channels']]).value_counts()
    D = pd.DataFrame(dict(electrode=cnt.index, folds=cnt.values, greedy8=[c in GREEDY8 for c in cnt.index]))
    D.to_csv(Path(out_dir) / 'p7_nested_freq.csv', index=False)
    return D


# ----------------------------------------------------------------------------- driver
def p7_all(out_dir, parts=('nested', 'robust', 'timing', 'overlap', 'cao')):
    out_dir = Path(out_dir)
    R = {}
    path = out_dir / 'p7_results.json'
    if path.exists():
        R = json.loads(path.read_text())

    def save():
        path.write_text(json.dumps(R, indent=1, default=float))
    if 'nested' in parts:
        nested_freq(out_dir)
    if 'robust' in parts:
        R['artefact'] = calib_robust(out_dir).to_dict('records'); save()
        R['robust_alarm'] = robust_alarms(out_dir); save()
        R['calib_perclos'] = calib_perclos(out_dir); save()
        R['cross_session'] = cross_session_baseline(out_dir).to_dict('records'); save()
    if 'timing' in parts:
        R['timing'] = alarm_timing(out_dir); save()
    if 'overlap' in parts:
        R['overlap'] = {str(k): v for k, v in overlap_windows(out_dir).items()}; save()
    if 'cao' in parts:
        R['cao_variants'] = cao_variants(out_dir).to_dict('records'); save()
    return R
