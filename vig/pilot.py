"""
P5-4: analysis of the Unicorn pilot, written to the pre-registered plan (report/pilot_analysis_plan.md) BEFORE any
pilot data exist. Tested on simulated sessions only (SEED-VIG replay + labels derived from its PERCLOS; see
`simulate_sessions`); those numbers test the software, they are not results.

  python run_all.py pilot --pilot-dir data/pilot              # analyse every session folder in data/pilot
  python run_all.py pilot --simulate 6                         # write 6 simulated sessions to data/pilot_sim, analyse

Session folder (written by scripts/pilot_record.py; every time stamp is on the LSL clock, seconds):
  session.json      subject, date, model file + SHA-256, EEG rate and channels, schedule settings, notes
  eeg.csv           lsl_time, then one column per electrode (uV), model channel order
  camera.csv        lsl_time, ear, face (1 = face found)             camera_calib.json  ear_open, ear_closed
  kss.csv           prompt_time, response_time, kss (1-9)
  pvt.csv           block, stim_time, response_time, rt_ms, kind (hit | lapse | false_start | miss)
  markers.csv       lsl_time, label, duration_s   (talk, eat, electrodes, other; anchor_drowsy_start / _end)
  schedule.csv      lsl_time, event   (calibration_start, anchor_awake_start / _end, task_start, pvt_start / _end, end)
  monitor.csv       the live monitor's log (not used here: the analysis recomputes the outputs offline)

Implementation details fixed here (the plan leaves them open; decided before any data, not deviations):
  * 8-s windows start at the first EEG sample at or after 'calibration_start' (the camera calibration comes first);
    window i covers samples [i n, (i+1) n).
  * Bad-window amplitude rules on the causally 1-40 Hz filtered EEG (the raw Unicorn signal carries DC offsets).
  * Event markers without a duration count as 8 s; a window is bad if it overlaps a marker interval.
  * Camera: a frame is "closed" if EAR <= closed + 0.2 (open - closed) (eyelid >= 80 % closed, from the 30-s
    calibration); window PERCLOS = fraction of closed frames among frames with a face; a window with a face in
    < 50 % of its frames counts as a face-detection failure (NaN).
  * H2: each KSS rating is paired with the mean EMA output of the 2 min before its prompt (no PVT inside).
  * PVT (secondary): output mean of the 2 min before each block vs. the block's mean RT / lapses.
  * Anchors (secondary): awake = the 5-8 min anchor period; drowsy = experimenter's anchor_drowsy markers.
  * Time-only alarm control: alarm from a fixed time, the operating point P1-7 chose for "Time on task" on
    SEED-VIG (alarm_operating_points.csv), else 30 min.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .constants import CALIB_WINDOWS, ROOT

WIN_S = 8
POSTERIOR = ('PO4', 'O2', 'POZ', 'P2', 'OZ')
TEMPORAL = ('T7', 'TP7', 'TP8')
P2P_UV, FLAT_UV = 200.0, 0.5
BAD_SESSION, BAD_CAMERA = 0.30, 0.30
MIN_PERCLOS_SD = 0.05
KSS_HI, KSS_LO, PRE_S = 7, 3, 120
N_RAND = 1000
EAR_CLOSED_FRAC = 0.2                     # EAR threshold at 20 % of the open-closed range = eyelid >= 80 % closed
SIM_DIR = ROOT / 'data' / 'pilot_sim'


# ----------------------------------------------------------------------------- loading
def _csv(d, name, cols):
    p = Path(d) / name
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 0 else pd.DataFrame(columns=cols)


def load_session(d):
    d = Path(d)
    meta = json.loads((d / 'session.json').read_text(encoding='utf-8'))
    eeg = pd.read_csv(d / 'eeg.csv')
    S = dict(dir=d, meta=meta, t=eeg['lsl_time'].to_numpy(float), X=eeg[meta['channels']].to_numpy(float),
             fs=float(meta['eeg_fs']),
             camera=_csv(d, 'camera.csv', ['lsl_time', 'ear', 'face']),
             kss=_csv(d, 'kss.csv', ['prompt_time', 'response_time', 'kss']),
             pvt=_csv(d, 'pvt.csv', ['block', 'stim_time', 'response_time', 'rt_ms', 'kind']),
             markers=_csv(d, 'markers.csv', ['lsl_time', 'label', 'duration_s']),
             schedule=_csv(d, 'schedule.csv', ['lsl_time', 'event']))
    sc = S['schedule']
    if len(sc) and (sc.event == 'calibration_start').any():      # EEG before the 5-min calibration is not analysed
        keep = S['t'] >= float(sc[sc.event == 'calibration_start'].lsl_time.iloc[0])
        S['t'], S['X'] = S['t'][keep], S['X'][keep]
    cc = d / 'camera_calib.json'
    S['cam_calib'] = json.loads(cc.read_text(encoding='utf-8')) if cc.exists() else None
    return S


# ----------------------------------------------------------------------------- windows, quality, camera PERCLOS
def window_edges(t, fs):
    n = int(round(WIN_S * fs))
    k = len(t) // n
    return np.array([[t[i * n], t[i * n] + WIN_S] for i in range(k)]), n


def bandpass(X, fs, lo=1.0, hi=40.0):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(4, [lo, hi], btype='band', fs=fs, output='sos'), X, axis=0)


def quality(X, fs, n, k, channels):
    """Per window and channel: peak-to-peak and SD (1-40 Hz), log power 31-50 Hz."""
    Y = bandpass(X, fs)[:k * n].reshape(k, n, -1)
    p2p = Y.max(1) - Y.min(1)
    sd = Y.std(1)
    f = np.fft.rfftfreq(n, 1 / fs)
    psd = np.abs(np.fft.rfft((Y - Y.mean(1, keepdims=True)) * np.hanning(n)[None, :, None], axis=1)) ** 2
    bands = {'theta': (4, 8), 'alpha': (8, 14), 'beta': (14, 31), 'gamma': (31, 50)}
    bp = {b: 10 * np.log10(psd[:, (f >= lo) & (f < hi)].mean(1) + 1e-20) for b, (lo, hi) in bands.items()}
    return dict(p2p=p2p, sd=sd, bad_ch=(p2p > P2P_UV) | (sd < FLAT_UV), band_db=bp, channels=list(channels))


def marker_mask(edges, markers):
    bad = np.zeros(len(edges), bool)
    if markers is None or not len(markers):
        return bad
    for r in markers.itertuples():
        if str(r.label).startswith('anchor'):
            continue
        dur = float(r.duration_s) if pd.notna(getattr(r, 'duration_s', np.nan)) else WIN_S
        s, e = float(r.lsl_time), float(r.lsl_time) + max(dur, 0.0)
        bad |= (edges[:, 0] < max(e, s + 1e-6)) & (edges[:, 1] > s)
    return bad


def ear_threshold(cal):
    return cal['ear_closed'] + EAR_CLOSED_FRAC * (cal['ear_open'] - cal['ear_closed'])


def camera_perclos(cam, cal, edges, fps_min=None):
    """-> perclos [k] (NaN where the face was found in < 50 % of the frames), face fraction [k]."""
    k = len(edges)
    if cam is None or not len(cam) or cal is None:
        return np.full(k, np.nan), np.zeros(k)
    t = cam['lsl_time'].to_numpy(float)
    closed = cam['ear'].to_numpy(float) <= ear_threshold(cal)
    face = cam['face'].to_numpy(int) == 1
    i0 = np.searchsorted(t, edges[:, 0]); i1 = np.searchsorted(t, edges[:, 1])
    p, ff = np.full(k, np.nan), np.zeros(k)
    for w in range(k):
        n_all = i1[w] - i0[w]
        if n_all == 0:
            continue
        fc = face[i0[w]:i1[w]]
        ff[w] = fc.mean()
        if ff[w] >= 0.5:
            p[w] = closed[i0[w]:i1[w]][fc].mean()
    return p, ff


# ----------------------------------------------------------------------------- frozen model, offline
def ema_hold(x, alpha, valid):
    """Causal EMA; invalid windows keep the previous value (plan section 3)."""
    y = np.full(len(x), np.nan)
    prev = None
    for t in range(len(x)):
        if valid[t]:
            prev = x[t] if prev is None or not alpha else alpha * prev + (1 - alpha) * x[t]
        y[t] = prev if prev is not None else np.nan
    return y


def model_outputs(S, model, k, n, valid):
    """The deployed front end applied window by window (same code as the live monitor), calibration statistics from
    the valid calibration windows, bad windows held. -> dict of [k] arrays."""
    from .deploy import front_end, load_model
    m = load_model(model)
    fe = front_end(m, S['fs'])
    F = np.stack([fe.features(S['X'][i * n:(i + 1) * n]) for i in range(k)])
    cal = np.where(valid[:CALIB_WINDOWS])[0]
    fe.calibrate(F[cal])
    raw = np.asarray(fe.predict(F), float)
    disp = ema_hold(raw, m['display']['ema_alpha'], valid)
    vm = m['display']['variance_matching']
    sig = ema_hold(raw, m['alarm']['alpha'], valid)
    return dict(raw=raw, disp=disp, perclos_vm=np.clip(vm['true_mean'] + vm['scale'] * (disp - vm['pred_mean']), 0, 1),
                alarm_sig=sig, mu_out=float(raw[cal].mean()), sd_out=float(raw[cal].std() + 1e-12),
                model=m['name'], alarm=m['alarm'])


# ----------------------------------------------------------------------------- statistics helpers
def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(stats.spearmanr(a[ok], b[ok])[0])


def partial_time(a, b, t):
    """Spearman of a and b after removing a linear time trend from each (as in the Cao 2019 analysis)."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    T = np.c_[np.ones(ok.sum()), t[ok]]
    ra = a[ok] - T @ np.linalg.lstsq(T, a[ok], rcond=None)[0]
    rb = b[ok] - T @ np.linalg.lstsq(T, b[ok], rcond=None)[0]
    return float(stats.spearmanr(ra, rb)[0])


def ccc(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    return float(2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def boot_ci(v, n=10000, seed=0):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if len(v) < 2:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    m = rng.choice(v, (n, len(v))).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def wilcoxon_greater(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if len(v) < 2 or np.all(v == 0):
        return np.nan
    return float(stats.wilcoxon(v, alternative='greater').pvalue)


# ----------------------------------------------------------------------------- alarms
def events_from(p, kind):
    from .alarms import MIN_LEN, merge, runs_of
    y = np.nan_to_num(p, nan=-1.0)
    base = np.nanmean(p[:CALIB_WINDOWS]) if np.isfinite(p[:CALIB_WINDOWS]).any() else np.nan
    thr = 0.70 if kind == 'abs' else base + 0.30
    mask = y >= thr
    mask[:CALIB_WINDOWS] = False
    return [r for r in merge(runs_of(mask)) if r[1] - r[0] >= MIN_LEN]


def rel_triggers(sig, mu, sd, k, m, rearm, events=None, delta=0.0):
    """Relative rule on the held EMA signal; with delta > 0 every trigger outside an event (a false alarm) counts as
    an 'I am not drowsy' press and raises k (offline version of the live feedback mode)."""
    from .alarms import TOL
    run, last, prev, trig = 0, -10 ** 9, False, []
    for t in range(len(sig)):
        run = run + 1 if np.isfinite(sig[t]) and sig[t] > mu + k * sd else 0
        act = run >= m and t >= CALIB_WINDOWS
        if act and (not prev or t - last >= rearm):
            trig.append(t)
            last = t
            if delta and not any(s - TOL <= t < e + TOL for s, e in events):
                k += delta
        prev = act
    return np.array(trig, int)


def score_alarm(ev, trig, k, rng):
    from .alarms import score_session
    d, fa, dl = score_session(ev, trig, None)
    hours = (k - CALIB_WINDOWS) * WIN_S / 3600
    pool = np.arange(CALIB_WINDOWS, k)
    r = [score_session(ev, np.sort(rng.choice(pool, min(len(trig), len(pool)), replace=False)), None)[:2]
         for _ in range(N_RAND)] if len(trig) else [(0, 0)]
    rd, rf = np.mean(r, 0)
    return dict(n_ev=len(ev), det=int(d), fa=int(fa), fa_h=fa / hours, det_rate=d / len(ev) if ev else np.nan,
                delay_med=float(np.median(dl)) if dl else np.nan, n_trig=int(len(trig)),
                rand_det_rate=rd / len(ev) if ev else np.nan, rand_fa_h=rf / hours)


def time_only_window(out_dir=None):
    p = Path(out_dir or ROOT / 'runs' / '2026-11-23') / 'alarm_operating_points.csv'
    if p.exists():
        op = pd.read_csv(p)
        op = op[(op.system == 'Time on task (no EEG)') & (op.events == 'abs')]
        if len(op):
            return int(op.level.mode().iloc[0])
    return int(30 * 60 / WIN_S)


# ----------------------------------------------------------------------------- one session
def phase_windows(S, edges, start_ev, end_ev):
    sc = S['schedule']
    a = sc[sc.event == start_ev].lsl_time
    b = sc[sc.event == end_ev].lsl_time
    if not len(a) or not len(b):
        return np.zeros(len(edges), bool)
    return (edges[:, 0] >= float(a.iloc[0])) & (edges[:, 1] <= float(b.iloc[0]))


def pre_mean(x, edges, t0, secs=PRE_S):
    w = (edges[:, 1] <= t0) & (edges[:, 0] >= t0 - secs)
    v = x[w]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def analyse_session(d, model='ridge8', fallback='ridge8-nogamma', rng=None):
    rng = rng or np.random.default_rng(0)
    S = load_session(d)
    edges, n = window_edges(S['t'], S['fs'])
    k = len(edges)
    ch = S['meta']['channels']
    Q = quality(S['X'], S['fs'], n, k, ch)
    bad = Q['bad_ch'].any(1) | marker_mask(edges, S['markers'])
    valid = ~bad
    p_cam, face = camera_perclos(S['camera'], S['cam_calib'], edges)
    cam_fail = float(np.mean(~np.isfinite(p_cam[CALIB_WINDOWS:]))) if k > CALIB_WINDOWS else 1.0
    kss_ok = len(S['kss'].dropna(subset=['kss'])) >= 4
    R = dict(subject=S['meta']['subject'], session=Path(d).name, windows=k, minutes=k * WIN_S / 60)
    R['bad_calib'] = float(bad[:CALIB_WINDOWS].mean())
    R['bad_all'] = float(bad.mean())
    R['camera_fail'] = cam_fail
    R['camera_usable'] = cam_fail <= BAD_CAMERA
    R['primary_label'] = 'camera PERCLOS' if R['camera_usable'] else ('KSS' if kss_ok else 'none')
    R['excluded'] = bool(R['bad_calib'] > BAD_SESSION or R['bad_all'] > BAD_SESSION
                         or (not R['camera_usable'] and not kss_ok))
    # gamma fallback trigger (plan section 3)
    ti = [ch.index(c) for c in TEMPORAL if c in ch]; pi = [ch.index(c) for c in POSTERIOR if c in ch]
    g = Q['band_db']['gamma'][:CALIB_WINDOWS]
    R['gamma_temporal_minus_posterior_db'] = float(np.median(g[:, ti]) - np.median(g[:, pi]))
    over = Q['p2p'][:CALIB_WINDOWS] > P2P_UV
    rt, rp = over[:, ti].mean(), over[:, pi].mean()
    R['p2p_ratio_temporal_posterior'] = float(rt / rp) if rp > 0 else (np.inf if rt > 0 else 1.0)
    R['gamma_fallback'] = bool(R['gamma_temporal_minus_posterior_db'] > 10 or R['p2p_ratio_temporal_posterior'] > 2)
    # signal quality per electrode (secondary 6)
    R['quality'] = {c: dict(bad_frac=float(Q['bad_ch'][:, j].mean()), sd_uv=float(np.median(Q['sd'][:, j])),
                            **{b + '_db': float(np.median(Q['band_db'][b][:, j])) for b in Q['band_db']})
                    for j, c in enumerate(ch)}
    O = model_outputs(S, model, k, n, valid)
    tmin = (edges[:, 0] - edges[0, 0]) / 60
    after = np.arange(k) >= CALIB_WINDOWS
    sc = after & valid
    R['perclos_sd'] = float(np.nanstd(p_cam[sc])) if np.isfinite(p_cam[sc]).any() else np.nan
    R['h1_eligible'] = bool(not R['excluded'] and R['camera_usable'] and R['perclos_sd'] >= MIN_PERCLOS_SD)
    R['rho'] = spearman(O['disp'][sc], p_cam[sc])
    R['rho_time'] = spearman(tmin[sc], p_cam[sc])
    R['rho_partial_time'] = partial_time(O['disp'][sc], p_cam[sc], tmin[sc])
    # secondary 1: numeric accuracy of the VM display
    ok = sc & np.isfinite(p_cam)
    if ok.sum() > 10:
        R['vm_r'] = float(np.corrcoef(O['perclos_vm'][ok], p_cam[ok])[0, 1])
        R['vm_ccc'] = ccc(O['perclos_vm'][ok], p_cam[ok])
        R['vm_rmse'] = float(np.sqrt(np.mean((O['perclos_vm'][ok] - p_cam[ok]) ** 2)))
    # H2: KSS
    kss = S['kss'].dropna(subset=['kss'])
    vals = [(float(r.kss), pre_mean(O['disp'], edges, float(r.prompt_time))) for r in kss.itertuples()]
    hi = [v for s, v in vals if s >= KSS_HI and np.isfinite(v)]
    lo = [v for s, v in vals if s <= KSS_LO and np.isfinite(v)]
    R['kss_n_hi'], R['kss_n_lo'] = len(hi), len(lo)
    R['h2_dz'] = float((np.mean(hi) - np.mean(lo)) / O['sd_out']) if len(hi) >= 2 and len(lo) >= 2 else np.nan
    R['rho_kss'] = spearman(np.array([s for s, v in vals]), np.array([v for s, v in vals])) if len(vals) >= 10 else np.nan
    # secondary 2: PVT
    pv = S['pvt']
    if len(pv):
        blocks = []
        for b, g_ in pv.groupby('block'):
            hits = g_[g_.kind.isin(['hit', 'lapse'])]
            blocks.append((pre_mean(O['disp'], edges, float(g_.stim_time.min())), float(hits.rt_ms.mean()),
                           int((g_.kind == 'lapse').sum())))
        B = np.array(blocks, float)
        R['pvt_blocks'] = len(B)
        if len(B) >= 4:
            R['rho_pvt_rt'] = float(stats.spearmanr(B[:, 0], B[:, 1])[0]) if np.std(B[:, 1]) > 0 else np.nan
            R['rho_pvt_lapses'] = float(stats.spearmanr(B[:, 0], B[:, 2])[0]) if np.std(B[:, 2]) > 0 else np.nan
    # secondary 3: alarms (not shown to the subject), deployed k and the feedback rule
    al = O['alarm']
    R['alarms'] = {}
    t_time = time_only_window()
    for kind in ('abs', 'rel'):
        ev = events_from(p_cam, kind)
        fixed = rel_triggers(O['alarm_sig'], O['mu_out'], O['sd_out'], al['k'], al['m'], al['rearm_windows'])
        res = {'deployed_k': score_alarm(ev, fixed, k, rng)}
        if al.get('feedback'):
            fb = rel_triggers(O['alarm_sig'], O['mu_out'], O['sd_out'], al['feedback']['k0'], al['m'],
                              al['rearm_windows'], ev, al['feedback']['delta'])
            res['feedback'] = score_alarm(ev, fb, k, rng)
        tt = np.array([t_time], int) if t_time < k else np.array([], int)
        res['time_only'] = score_alarm(ev, tt, k, rng)
        R['alarms'][kind] = res
    # secondary 4: anchors (awake = 5-8 min anchor period, drowsy = experimenter's markers)
    aw = phase_windows(S, edges, 'anchor_awake_start', 'anchor_awake_end') & valid
    mk = S['markers']
    dr = np.zeros(k, bool)
    if len(mk):
        a_ = mk[mk.label == 'anchor_drowsy_start'].lsl_time; b_ = mk[mk.label == 'anchor_drowsy_end'].lsl_time
        for s_, e_ in zip(a_, b_):
            dr |= (edges[:, 0] >= s_) & (edges[:, 1] <= e_)
    dr &= valid
    if aw.sum() >= 3 and dr.sum() >= 3 and np.isfinite(p_cam[aw]).any() and np.isfinite(p_cam[dr]).any():
        x0, x1 = np.nanmean(O['disp'][aw]), np.nanmean(O['disp'][dr])
        y0, y1 = np.nanmean(p_cam[aw]), np.nanmean(p_cam[dr])
        if abs(x1 - x0) > 1e-9:
            pa = np.clip(y0 + (O['disp'] - x0) * (y1 - y0) / (x1 - x0), 0, 1)
            rest = ok & ~aw & ~dr
            if rest.sum() > 10:
                R['anchor_ccc'], R['anchor_rmse'] = ccc(pa[rest], p_cam[rest]), \
                    float(np.sqrt(np.mean((pa[rest] - p_cam[rest]) ** 2)))
                R['vm_ccc_rest'] = ccc(O['perclos_vm'][rest], p_cam[rest])
                R['vm_rmse_rest'] = float(np.sqrt(np.mean((O['perclos_vm'][rest] - p_cam[rest]) ** 2)))
    # the no-gamma fallback, reported next to the main model when triggered
    if R['gamma_fallback'] and fallback:
        Og = model_outputs(S, fallback, k, n, valid)
        R['rho_nogamma'] = spearman(Og['disp'][sc], p_cam[sc])
    trace = pd.DataFrame(dict(t_min=tmin, valid=valid, perclos_camera=p_cam, face_frac=face, raw=O['raw'],
                              ema=O['disp'], perclos_vm=O['perclos_vm']))
    return R, trace, S


# ----------------------------------------------------------------------------- own-data re-calibration (>= 6 subjects)
def own_data_loso(traces):
    """Secondary 5: leave one pilot subject out; (a) SEED-VIG only (deployed VM), (b) VM parameters re-estimated on the
    other pilot subjects (their output and PERCLOS mean / SD), (c) intercept and scale by least squares on the others."""
    rows = []
    subs = list(traces)
    for s in subs:
        oth = pd.concat([traces[o] for o in subs if o != s])
        oth = oth[oth.valid & np.isfinite(oth.perclos_camera) & (oth.index >= CALIB_WINDOWS)]
        te = traces[s]
        te = te[te.valid & np.isfinite(te.perclos_camera) & (te.index >= CALIB_WINDOWS)]
        if len(oth) < 50 or len(te) < 10:
            continue
        b = np.polyfit(oth.ema, oth.perclos_camera, 1)
        pred = dict(a_seedvig=te.perclos_vm.to_numpy(),
                    b_vm_pilot=oth.perclos_camera.mean() + oth.perclos_camera.std() / oth.ema.std()
                    * (te.ema.to_numpy() - oth.ema.mean()),
                    c_affine_pilot=np.polyval(b, te.ema.to_numpy()))
        y = te.perclos_camera.to_numpy()
        for k_, p in pred.items():
            p = np.clip(p, 0, 1)
            rows.append(dict(subject=s, method=k_, ccc=ccc(p, y), rmse=float(np.sqrt(np.mean((p - y) ** 2)))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- all sessions
def analyse(dirs, out_dir, model='ridge8', simulated=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261126)
    rows, traces, quality_rows = [], {}, []
    for d in dirs:
        R, tr, S = analyse_session(d, model, rng=rng)
        rows.append(R)
        traces[R['subject']] = tr
        tr.to_csv(out_dir / f'trace_{R["subject"]}.csv', index=False)
        for c, q in R['quality'].items():
            quality_rows.append(dict(subject=R['subject'], electrode=c, **q))
    flat = pd.DataFrame([{k: v for k, v in r.items() if k not in ('alarms', 'quality')} for r in rows])
    flat.to_csv(out_dir / 'pilot_subjects.csv', index=False)
    pd.DataFrame(quality_rows).to_csv(out_dir / 'pilot_quality.csv', index=False)
    inc = flat[flat.h1_eligible]
    rho = inc.rho.to_numpy(float)
    G = dict(simulated=simulated, n_sessions=len(flat), n_excluded=int(flat.excluded.sum()),
             n_h1=len(inc), h1_mean_rho=float(np.nanmean(rho)) if len(rho) else np.nan, h1_ci=boot_ci(rho),
             h1_n_positive=int((rho > 0).sum()), h1_p=wilcoxon_greater(rho),
             h1_rho_time_mean=float(np.nanmean(inc.rho_time)) if len(inc) else np.nan,
             h1_rho_partial_mean=float(np.nanmean(inc.rho_partial_time)) if len(inc) else np.nan)
    G['h1_success'] = bool(np.isfinite(G['h1_p']) and G['h1_p'] < 0.05 and len(rho) and (rho > 0).mean() >= 0.8)
    h2 = flat.loc[~flat.excluded, 'h2_dz'].dropna().to_numpy(float)
    G.update(h2_n=len(h2), h2_mean_dz=float(np.mean(h2)) if len(h2) else np.nan, h2_p=wilcoxon_greater(h2))
    al = []
    for r in rows:
        if r['excluded']:
            continue
        for kind, res in r['alarms'].items():
            for rule, s in res.items():
                al.append(dict(subject=r['subject'], events=kind, rule=rule, **s))
    A = pd.DataFrame(al)
    A.to_csv(out_dir / 'pilot_alarms.csv', index=False)
    own = own_data_loso({s: t for s, t in traces.items() if s in set(inc.subject)}) if len(inc) >= 6 else pd.DataFrame()
    if len(own):
        own.to_csv(out_dir / 'pilot_own_data.csv', index=False)
    (out_dir / 'pilot_results.json').write_text(json.dumps(dict(group=G, sessions=rows), indent=1, default=float),
                                                encoding='utf-8')
    _figures(traces, rows, out_dir)
    _report(G, flat, A, own, out_dir, simulated)
    return G


def _figures(traces, rows, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for r in rows:
        tr = traces[r['subject']]
        fig, ax = plt.subplots(figsize=(7, 2.4))
        ax.plot(tr.t_min, tr.perclos_camera, color='0.6', lw=0.8, label='camera PERCLOS')
        ax.plot(tr.t_min, tr.perclos_vm, color='C0', lw=1.2, label='model (VM)')
        ax.axvspan(0, CALIB_WINDOWS * WIN_S / 60, color='0.92', lw=0)
        ax.set_ylim(0, 1); ax.set_xlabel('min'); ax.set_ylabel('PERCLOS')
        ax.set_title(f'{r["subject"]}: rho {r["rho"]:.2f}' + (' (excluded)' if r['excluded'] else ''), fontsize=9)
        ax.legend(frameon=False, fontsize=7, loc='upper left')
        fig.tight_layout(); fig.savefig(out_dir / f'trace_{r["subject"]}.png', dpi=120); plt.close(fig)


def _report(G, flat, A, own, out_dir, simulated):
    f = lambda x: '--' if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f'{x:.3g}' if isinstance(x, float) else str(x))
    L = ['# Unicorn pilot: analysis (report/pilot_analysis_plan.md)', '']
    if simulated:
        L += ['> **SIMULATED DATA** (SEED-VIG replay + labels derived from its PERCLOS). This only tests the software;',
              '> SEED-VIG was used to train the model, so these numbers say nothing about the pilot.', '']
    L += [f'Sessions {G["n_sessions"]}, excluded {G["n_excluded"]}, eligible for H1 {G["n_h1"]}.', '',
          '## H1 (tracking: Spearman rho of the EMA output with camera PERCLOS, per subject)', '',
          f'- mean rho {f(G["h1_mean_rho"])} [{f(G["h1_ci"][0])}, {f(G["h1_ci"][1])}], rho > 0 in '
          f'{G["h1_n_positive"]} / {G["n_h1"]}, one-sided Wilcoxon p = {f(G["h1_p"])}; '
          f'success criterion met: {G["h1_success"]}',
          f'- controls: time only mean rho {f(G["h1_rho_time_mean"])}; partial (linear time removed) {f(G["h1_rho_partial_mean"])}',
          '', '## H2 (KSS >= 7 vs. <= 3, output difference in calibration SDs)', '',
          f'- n {G["h2_n"]}, mean dz {f(G["h2_mean_dz"])}, one-sided Wilcoxon p = {f(G["h2_p"])}', '',
          '## Per subject', '', '| subject | min | bad calib | bad all | camera fail | excluded | PERCLOS SD | rho | rho time | '
          'rho partial | VM r | VM CCC | H2 dz | gamma fallback |', '|' + '---|' * 14]
    for r in flat.itertuples():
        L.append(f'| {r.subject} | {r.minutes:.0f} | {r.bad_calib:.2f} | {r.bad_all:.2f} | {r.camera_fail:.2f} | '
                 f'{r.excluded} | {f(r.perclos_sd)} | {f(r.rho)} | {f(r.rho_time)} | {f(r.rho_partial_time)} | '
                 f'{f(getattr(r, "vm_r", np.nan))} | {f(getattr(r, "vm_ccc", np.nan))} | {f(r.h2_dz)} | {r.gamma_fallback} |')
    if len(A):
        L += ['', '## Alarms (not shown to the subjects; random = same trigger count, 1000 draws)', '',
              '| events | rule | detected / events | false alarms (mean /h) | random: detection, FA/h |',
              '|---|---|---|---|---|']
        for (ev, rule), g in A.groupby(['events', 'rule']):
            L.append(f'| {ev} | {rule} | {g.det.sum()} / {g.n_ev.sum()} | {g.fa.sum()} ({g.fa_h.mean():.2f}) | '
                     f'{np.nanmean(g.rand_det_rate):.2f}, {g.rand_fa_h.mean():.2f} |')
    if len(own):
        L += ['', '## Own-data re-calibration (leave one pilot subject out)', '',
              '| method | CCC | RMSE |', '|---|---|---|']
        for mth, g in own.groupby('method'):
            L.append(f'| {mth} | {g.ccc.mean():.3f} | {g.rmse.mean():.3f} |')
    (out_dir / 'pilot_report.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


# ----------------------------------------------------------------------------- simulated sessions (software test)
def simulate_sessions(out_root=SIM_DIR, n=6, minutes=90, fs=250, seed=20261126, fps=30):
    """Session folders in the recorder's format from SEED-VIG: EEG = the model's 8 electrodes resampled to 250 Hz;
    camera EAR frames whose closed fraction per 8 s follows the SEED-VIG PERCLOS label; KSS and PVT generated from the
    same PERCLOS with noise; a few 'talk' markers; anchors at 5-8 min and at the most drowsy 3 min."""
    from fractions import Fraction
    from scipy.signal import resample_poly
    from .constants import ALL_CHANNELS, GREEDY8
    from .data import load_meta
    from .deploy import MODEL_PATH, sha256
    from .prepare import find_dataset, read_raw
    rng = np.random.default_rng(seed)
    meta = load_meta()
    raw_dir, _, _ = find_dataset(None)
    files = sorted(raw_dir.glob('*.mat'))
    smap = pd.read_csv(ROOT / 'data' / 'session_map.csv')
    first = smap.drop_duplicates('subject').sort_values('subject')
    picks = first.session_name.tolist()[:n]
    out_root = Path(out_root)
    dirs = []
    k = int(minutes * 60 / WIN_S)
    for j, name in enumerate(picks):
        d = out_root / f'sim{j + 1:02d}'
        d.mkdir(parents=True, exist_ok=True)
        rows = np.where(meta['session_name'] == name)[0]
        y = meta['perclos'][rows[np.argsort(meta['t'][rows])]][:k]
        data, fs0 = read_raw(raw_dir / name)
        X = data[:k * WIN_S * fs0, [ALL_CHANNELS.index(c) for c in GREEDY8]]
        r = Fraction(fs, fs0)
        X = resample_poly(X, r.numerator, r.denominator, axis=0)
        t0 = 1000.0 + 37.0 * j
        t = t0 + np.arange(len(X)) / fs
        pd.DataFrame(np.c_[t, X], columns=['lsl_time'] + list(GREEDY8)).to_csv(d / 'eeg.csv', index=False,
                                                                                 float_format='%.4f')
        # camera
        ear_open, ear_closed = 0.30, 0.08
        ft = t0 + np.arange(int(k * WIN_S * fps)) / fps
        ear = np.full(len(ft), ear_open) + rng.normal(0, 0.015, len(ft))
        per_w = int(WIN_S * fps)
        for w in range(k):
            nc = int(round(y[w] * per_w))
            if nc:
                s = rng.integers(0, per_w - nc + 1)
                ear[w * per_w + s:w * per_w + s + nc] = ear_closed + rng.normal(0, 0.01, nc)
        face = (rng.random(len(ft)) > 0.02).astype(int)
        pd.DataFrame(dict(lsl_time=ft, ear=ear.round(4), face=face)).to_csv(d / 'camera.csv', index=False)
        (d / 'camera_calib.json').write_text(json.dumps(dict(ear_open=ear_open, ear_closed=ear_closed)), encoding='utf-8')
        # schedule, KSS (every 5 min from 5 min), PVT (5 min, then every 15 min from 8 min; 3 min each)
        sc = [(t0, 'calibration_start'), (t0 + 300, 'anchor_awake_start'), (t0 + 480, 'anchor_awake_end'),
              (t0 + 480, 'task_start')]
        pv_starts = [300] + list(range(480 + 15 * 60 - 180, int(minutes * 60) - 180, 15 * 60))
        pv_rows = []
        for b, s in enumerate(pv_starts):
            sc += [(t0 + s, 'pvt_start'), (t0 + s + 180, 'pvt_end')]
            ts = s + 2.0
            while ts < s + 178:
                p = y[min(int(ts / WIN_S), k - 1)]
                rt = 250 + 450 * p + rng.lognormal(3.5, 0.5)
                kind = 'lapse' if rt > 500 else 'hit'
                pv_rows.append(dict(block=b, stim_time=t0 + ts, response_time=t0 + ts + rt / 1000, rt_ms=round(rt, 1),
                                    kind=kind))
                ts += rng.uniform(2, 10) + rt / 1000
        sc.append((t0 + minutes * 60, 'end'))
        pd.DataFrame(sc, columns=['lsl_time', 'event']).to_csv(d / 'schedule.csv', index=False)
        pd.DataFrame(pv_rows).to_csv(d / 'pvt.csv', index=False)
        ks = []
        for s in range(300, int(minutes * 60), 300):
            p = y[max(int(s / WIN_S) - 15, 0):int(s / WIN_S)].mean()
            ks.append(dict(prompt_time=t0 + s, response_time=t0 + s + 3.0,
                           kss=int(np.clip(round(1 + 8 * p + rng.normal(0, 1)), 1, 9))))
        pd.DataFrame(ks).to_csv(d / 'kss.csv', index=False)
        mk = [dict(lsl_time=t0 + s, label='talk', duration_s=20.0) for s in rng.uniform(600, minutes * 60 - 60, 3)]
        top = int(np.argmax(np.convolve(y, np.ones(22) / 22, mode='valid')))
        mk += [dict(lsl_time=t0 + top * WIN_S, label='anchor_drowsy_start', duration_s=0.0),
               dict(lsl_time=t0 + (top + 22) * WIN_S, label='anchor_drowsy_end', duration_s=0.0)]
        pd.DataFrame(mk).to_csv(d / 'markers.csv', index=False)
        (d / 'session.json').write_text(json.dumps(dict(
            subject=f'sim{j + 1:02d}', date='simulated', simulated_from=name, eeg_fs=fs, channels=list(GREEDY8),
            model=MODEL_PATH.name, model_sha256=sha256(MODEL_PATH), schedule=dict(minutes=minutes),
            notes='simulated session for the software test (vig.pilot.simulate_sessions)'), indent=1), encoding='utf-8')
        dirs.append(d)
    return dirs
