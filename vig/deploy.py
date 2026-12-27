"""
P3 / P5: deployable real-time vigilance monitor (Ridge-8 + causal EMA, relative alarm, optional VM display),
plus the comparison models exported for the pilot (P5-2, vig/export.py).

  python run_all.py export          # train the final models on all 21 subjects -> models/*.json (+ .pt) + checks
  python scripts/unicorn_realtime.py --model ridge8 --source file --file <SEED-VIG .mat>   # replay test
  python scripts/unicorn_realtime.py --model ridge8 --source lsl                           # Unicorn via LSL (pylsl)

The model file holds everything an edge device needs (no numpy pickles):
  channels / bands / window / calibration length, Ridge weights and intercept (on calibration-z-scored DE),
  the display EMA factor, the variance-matching affine map, and the alarm rule (alpha, k, m, re-arm).
Comparison models (`kind` in the JSON) use the same streaming monitor with another front end:
  ridge_de       DE features of the bands in `bands_hz` -> calibration z-score -> Ridge          (default)
  deep_raw       causal 1-40 Hz band-pass -> 128 Hz -> Euclidean alignment from the calibration -> network (.pt)
  cbramod_probe  causal 0.3-75 Hz band-pass + mains notch -> 200 Hz -> frozen CBraMod embedding -> calibration
                 z-score -> Ridge (the backbone weights stay in models/pretrained/, not in the JSON)

Pipeline per 8-s window for ridge_de (identical to the evaluated real-time protocol):
  raw window [n_samples, 8]  -> remove the window mean, Hann window, FFT band power (theta, alpha, beta, gamma)
  -> DE = 0.5 log(2 pi e P)   -> z-score with the mean / SD of the first 38 windows (5-min calibration)
  -> Ridge output             -> (a) display: causal EMA, then VM affine map to PERCLOS units
                              -> (b) alarm:   causal EMA (alarm alpha) > mu + k sd of the calibration output,
                                              for m consecutive windows; trigger, re-arm every 38 windows
Sampling rate: bands are defined in Hz and every feature is z-scored per session, so any constant offset
(sampling rate, FFT length, amplifier gain, units) cancels; checked by `check_sampling_rate`.
"""
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from .constants import BANDS, CALIB_WINDOWS, GREEDY8, ROOT

MODEL_DIR = ROOT / 'models'
MODEL_PATH = MODEL_DIR / 'vigilance_ridge8.json'
WIN_S = 8
ALARM = dict(alpha=0.8, k=4.0, m=8, rearm_windows=CALIB_WINDOWS)   # P1-7: chosen in 18 of 21 folds
ALARM_RULE = ('EMA_alpha(raw output) > mean + k*SD of the raw output in the calibration, '
              'for m consecutive windows; trigger, re-trigger every rearm_windows while active')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_model(model):
    """model: dict, a path to a model JSON, or a short name from vig.export.PILOT_MODELS."""
    if isinstance(model, dict):
        return model
    p = Path(model)
    if not p.exists():
        from .export import PILOT_MODELS
        if str(model) in PILOT_MODELS:
            p = MODEL_DIR / PILOT_MODELS[str(model)]
    m = json.loads(p.read_text(encoding='utf-8'))
    m['_dir'] = str(p.parent)
    return m


# ----------------------------------------------------------------------------- features
def window_de(x, fs, bands=None):
    """x [n_samples, C] (one 8-s window) -> DE [C, n_bands]. Same maths as vig.prepare.window_de."""
    bands = BANDS if bands is None else bands
    x = np.asarray(x, float)
    x = (x - x.mean(0, keepdims=True)) * np.hanning(len(x))[:, None]
    psd = np.abs(np.fft.rfft(x, axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return np.stack([0.5 * np.log(2 * np.pi * np.e * psd[(f >= lo) & (f < hi)].mean(0) + 1e-12)
                     for lo, hi in bands.values()], axis=-1)


# ----------------------------------------------------------------------------- final model
def train_final(path=MODEL_PATH, seed=20261124, channels=GREEDY8, bands=None, name='vigilance_ridge8',
                description=None):
    """Ridge-8 on all 21 subjects, real-time features; lambda and the display EMA chosen by group 4-fold
    CV over the 21 subjects (criterion r, as in the main protocol); VM map from the out-of-fold output.
    bands: subset of BANDS names (P5-2: without gamma as a fallback against temporal muscle artefacts)."""
    from .data import channel_idx, load_de, load_meta
    meta = load_meta()
    bands = list(BANDS) if bands is None else list(bands)
    X = load_de('causal', 'calib')[:, channel_idx(channels), :][:, :, [list(BANDS).index(b) for b in bands]]
    hp, a, sc, oof = _cv_ridge(X, meta, seed)
    from sklearn.linear_model import Ridge
    m = Ridge(alpha=hp['alpha']).fit(X.reshape(len(X), -1), meta['perclos'].astype(float))
    channels = list(channels)
    model = dict(
        name=name, kind='ridge_de', created=dt.datetime.now().isoformat(timespec='seconds'),
        description=description or ('Ridge-8 PERCLOS regressor on per-window DE, trained on all 21 SEED-VIG subjects '
                                    '(real-time features, 5-min calibration z-score). See vig/deploy.py.'),
        channels=channels, bands_hz={k: list(BANDS[k]) for k in bands}, window_s=WIN_S,
        calibration_windows=CALIB_WINDOWS,
        feature_order='channel-major: for each channel, ' + ' '.join(bands),
        ridge=dict(lam=hp['alpha'], coef=m.coef_.reshape(len(channels), len(bands)).round(10).tolist(),
                   intercept=float(m.intercept_)),
        display=dict(ema_alpha=float(a), variance_matching=_vm(oof, a, meta), inner_cv_r=float(sc)),
        alarm=dict(ALARM, rule=ALARM_RULE),
        training=dict(subjects=21, sessions=23, fs_hz=200, protocol='see report/report.pdf'))
    return _save(model, path, f'lambda {hp["alpha"]:g}, display EMA {a:g}, inner r {sc:.3f}')


def _cv_ridge(X, meta, seed):
    """Lambda and display EMA by group 4-fold CV over the 21 subjects (criterion r). -> hp, alpha, score, oof."""
    from .experiment import _choose_alpha
    from .models import LINEAR_GRID, linear_fit_predict
    from .splits import inner_splits
    y = meta['perclos'].astype(float)
    mask = meta['t'] >= CALIB_WINDOWS
    idx = np.arange(len(y))
    folds = inner_splits(meta['subject'], idx, seed=seed)
    best = (None, None, -np.inf, None)
    for hp in LINEAR_GRID['reg']:
        oof = np.full(len(y), np.nan)
        for tr, va in folds:
            oof[va] = linear_fit_predict(X[tr], y[tr], [X[va]], 'reg', hp)[0]
        a, sc = _choose_alpha(oof, idx, 'reg', meta, mask, None)
        if sc > best[2]:
            best = (hp, a, sc, oof)
    return best


def _vm(out, alpha, meta, smoothed=False):
    """Variance-matching map from held-out output (out-of-fold or leave-one-subject-out), after the display EMA."""
    from .metrics import causal_ema
    mask = meta['t'] >= CALIB_WINDOWS
    y = meta['perclos'].astype(float)
    sm = out if smoothed else causal_ema(out, alpha, meta['session'])
    return dict(pred_mean=float(sm[mask].mean()), true_mean=float(y[mask].mean()),
                scale=float(y[mask].std() / sm[mask].std()))


def _save(model, path, msg=''):
    if path is None:
        return model
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=1), encoding='utf-8')
    print(f'final model -> {path}  ({msg})')
    return model


# ----------------------------------------------------------------------------- front ends
class _RidgeDE:
    """Per-window DE -> calibration z-score -> Ridge."""

    def __init__(self, m, fs):
        self.fs, self.bands = fs, {k: tuple(v) for k, v in m['bands_hz'].items()}
        self.W = np.asarray(m['ridge']['coef'], float)
        self.b0 = float(m['ridge']['intercept'])

    def features(self, win):
        return window_de(win, self.fs, self.bands)

    def calibrate(self, F):
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-6

    def predict(self, F):
        return ((F - self.mu) / self.sd * self.W).sum(axis=tuple(range(1, F.ndim))) + self.b0


class _Resampler:
    """Per-window polyphase resampling fs -> target with 1 s of left context (the evaluated pipeline resampled the
    whole session; with left context only the last few output samples can differ)."""

    def __init__(self, fs, target):
        from fractions import Fraction
        r = Fraction(int(round(target)), int(round(fs)))
        self.up, self.down, self.fs, self.target = r.numerator, r.denominator, int(round(fs)), int(round(target))
        self.prev = None

    def __call__(self, x):
        if self.up == self.down:
            return x
        from scipy.signal import resample_poly
        n_out = len(x) * self.up // self.down
        seg = x if self.prev is None else np.vstack([self.prev, x])
        self.prev = x[-self.fs:]
        return resample_poly(seg, self.up, self.down, axis=0)[-n_out:]


class _DeepRaw:
    """Causal 1-40 Hz band-pass (state kept across windows) -> 128 Hz -> EA from the calibration -> network."""

    def __init__(self, m, fs):
        import torch
        from scipy.signal import butter
        from .models import build_deep
        self.sos = butter(4, [1, 40], btype='band', fs=fs, output='sos')
        self.zi = None
        self.rs = _Resampler(fs, m['input']['fs_hz'])
        n_t = int(m['input']['fs_hz'] * m['window_s'])
        self.net = build_deep(m['arch'], len(m['channels']), n_t, 1, drop=0.5)
        sd = torch.load(Path(m['_dir']) / m['weights'], map_location='cpu', weights_only=True)
        self.net.load_state_dict(sd)
        self.net.eval()
        self.torch = torch

    def features(self, win):
        from scipy.signal import sosfilt, sosfilt_zi
        if self.zi is None:
            self.zi = np.zeros((self.sos.shape[0], 2, win.shape[1]))
        y, self.zi = sosfilt(self.sos, win, axis=0, zi=self.zi)
        return self.rs(y).T.astype(np.float32)                         # [C, T]

    def calibrate(self, F):
        x = F - F.mean(axis=2, keepdims=True)
        R = np.einsum('nct,ndt->cd', x, x) / (x.shape[0] * x.shape[2])
        from .data import ea_whitener            # same rule as in training: null directions are ignored (2026-12-22)
        self.Rinv = ea_whitener(R)

    def predict(self, F):
        x = F - F.mean(axis=2, keepdims=True)
        x = np.einsum('cd,ndt->nct', self.Rinv, x).astype(np.float32)
        with self.torch.no_grad():
            o = self.net(self.torch.from_numpy(np.ascontiguousarray(x)))
        return self.torch.sigmoid(o.squeeze(1)).numpy().astype(float)


class _CBraModProbe:
    """Causal 0.3-75 Hz band-pass + mains notch -> 200 Hz, units of 100 uV -> frozen CBraMod -> per-channel embedding
    averaged over the 8 patches -> calibration z-score -> Ridge."""

    def __init__(self, m, fs, mains_hz=None):
        import torch
        from scipy.signal import butter, iirnotch, tf2sos
        from .cbramod import PATCH, CBraModNet
        mains = float(mains_hz or m['input']['mains_hz'])
        self.sos = np.vstack([butter(4, [0.3, 75], btype='band', fs=fs, output='sos'),
                              tf2sos(*iirnotch(mains, 30, fs=fs))])
        self.zi = None
        self.rs = _Resampler(fs, 200)
        self.net = CBraModNet(1, pretrained=True).eval()
        self.patch = PATCH
        self.W = np.asarray(m['ridge']['coef'], float)
        self.b0 = float(m['ridge']['intercept'])
        self.torch = torch

    def features(self, win):
        from scipy.signal import sosfilt
        if self.zi is None:
            self.zi = np.zeros((self.sos.shape[0], 2, win.shape[1]))
        y, self.zi = sosfilt(self.sos, win, axis=0, zi=self.zi)
        x = (self.rs(y) / 100.0).T.astype(np.float32)[None]            # [1, C, 1600]
        b, c, t = x.shape
        with self.torch.no_grad():
            e = self.net.backbone(self.torch.from_numpy(x).view(b, c, t // self.patch, self.patch)).mean(2)
        return e[0].numpy().astype(float)                                # [C, 200]

    def calibrate(self, F):
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-6

    def predict(self, F):
        return ((F - self.mu) / self.sd * self.W).sum(axis=(1, 2)) + self.b0


def front_end(m, fs, mains_hz=None):
    kind = m.get('kind', 'ridge_de')
    if kind == 'ridge_de':
        return _RidgeDE(m, fs)
    if kind == 'deep_raw':
        return _DeepRaw(m, fs)
    if kind == 'cbramod_probe':
        return _CBraModProbe(m, fs, mains_hz)
    raise ValueError(kind)


# ----------------------------------------------------------------------------- streaming monitor
class VigilanceMonitor:
    """Feed raw EEG samples (any chunk size); get one result per completed 8-s window.

    alarm_mode (P5-3): 'fixed' uses the model's k; 'feedback' starts at the model's feedback k0 and raises k by delta
    every time the user reports a false alarm (`not_drowsy()`, the "I am not drowsy" key)."""

    def __init__(self, model, fs, alarm_mode='fixed', mains_hz=None):
        self.m = load_model(model)
        self.fs = float(fs)
        self.n_win = int(round(self.m['window_s'] * self.fs))
        self.fe = front_end(self.m, self.fs, mains_hz)
        self.calib = int(self.m['calibration_windows'])
        self.buf = np.empty((0, len(self.m['channels'])))
        self.feats, self.t = [], 0
        self.state = {}
        self.alarm_mode = alarm_mode
        fb = self.m['alarm'].get('feedback', {})
        if alarm_mode == 'feedback' and not fb:
            raise ValueError('this model file has no alarm.feedback settings (run `python run_all.py export`)')
        self.k = float(fb['k0']) if alarm_mode == 'feedback' else float(self.m['alarm']['k'])
        self.delta = float(fb.get('delta', 0.0))
        self.feedback_log = []

    def push(self, samples):
        """samples [n, C] in the model's channel order (any unit). Returns a list of window results."""
        self.buf = np.vstack([self.buf, np.asarray(samples, float)])
        out = []
        while len(self.buf) >= self.n_win:
            win, self.buf = self.buf[:self.n_win], self.buf[self.n_win:]
            out += self._window(self.fe.features(win))
        return out

    def not_drowsy(self, when=None):
        """The user pressed "I am not drowsy" (feedback mode): raise the alarm threshold by delta."""
        self.feedback_log.append(dict(t=self.t - 1, k_before=self.k, when=when))
        if self.alarm_mode == 'feedback':
            self.k += self.delta
        return self.k

    def _window(self, f):
        self.feats.append(f)
        self.t += 1
        if self.t < self.calib:
            return [dict(t=self.t - 1, phase='calibration')]
        if self.t == self.calib:                     # calibration complete: statistics + replay of its outputs
            F = np.stack(self.feats)
            self.fe.calibrate(F)
            raw = np.asarray(self.fe.predict(F), float)
            self.calib_raw = raw
            self.feats = []                          # nothing else is needed from the calibration windows
            self.state = dict(disp=raw[0], alarm=raw[0], run=0, last=-10 ** 9, prev_active=False,
                              mu_out=float(raw.mean()), sd_out=float(raw.std() + 1e-12))
            for r in raw:                            # warm the EMAs and the persistence count (no alarms yet)
                self._smooth(r)
                z = (self.state['alarm'] - self.state['mu_out']) / self.state['sd_out']
                self.state['run'] = self.state['run'] + 1 if z > self.k else 0
            return [dict(t=self.t - 1, phase='calibration', calibration_done=True)]
        self.feats = []
        return [self._monitor(float(self.fe.predict(f[None])[0]))]

    def _smooth(self, r):
        a_d, a_a = self.m['display']['ema_alpha'], self.m['alarm']['alpha']
        self.state['disp'] = a_d * self.state['disp'] + (1 - a_d) * r
        self.state['alarm'] = a_a * self.state['alarm'] + (1 - a_a) * r

    def _monitor(self, r):
        s, al, vm = self.state, self.m['alarm'], self.m['display']['variance_matching']
        self._smooth(r)
        z = (s['alarm'] - s['mu_out']) / s['sd_out']
        s['run'] = s['run'] + 1 if z > self.k else 0
        active = s['run'] >= al['m']
        t = self.t - 1
        trigger = active and (not s['prev_active'] or t - s['last'] >= al['rearm_windows'])
        if trigger:
            s['last'] = t
        s['prev_active'] = active
        perclos = vm['true_mean'] + vm['scale'] * (s['disp'] - vm['pred_mean'])
        level = 'drowsy' if perclos >= 0.70 else ('tired' if perclos >= 0.35 else 'awake')
        return dict(t=t, phase='monitoring', raw=r, alarm_z=z, alarm_k=self.k, alarm_active=bool(active),
                    trigger=bool(trigger), perclos_display=float(np.clip(perclos, 0, 1)), level=level)


# ----------------------------------------------------------------------------- checks
def check_sampling_rate(n_sessions=4):
    """Same SEED-VIG EEG at 200 Hz and resampled to 250 Hz: compare calibration-z-scored DE."""
    from scipy.signal import resample_poly
    from .constants import ALL_CHANNELS
    from .prepare import find_dataset, read_raw
    raw_dir, _, _ = find_dataset(None)
    ch = [ALL_CHANNELS.index(c) for c in GREEDY8]
    rs, diffs = [], []
    for f in sorted(raw_dir.glob('*.mat'))[:n_sessions]:
        data, fs = read_raw(f)
        data = data[:, ch]
        d250 = resample_poly(data, 5, 4, axis=0)

        def feats(x, fs_):
            n = WIN_S * int(fs_)
            k = len(x) // n
            F = np.stack([window_de(x[i * n:(i + 1) * n], fs_) for i in range(k)])
            return (F - F[:CALIB_WINDOWS].mean(0)) / (F[:CALIB_WINDOWS].std(0) + 1e-6)
        a, b = feats(data, 200), feats(d250, 250)
        k = min(len(a), len(b))
        a, b = a[:k].reshape(k, -1), b[:k].reshape(k, -1)
        rs += [np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(a.shape[1])]
        diffs.append(np.abs(a - b).mean())
    return dict(median_r=float(np.median(rs)), min_r=float(np.min(rs)), mean_abs_diff_z=float(np.mean(diffs)))


def _alarm_batch(raw, al, k):
    from .alarms import sustained
    from .metrics import causal_ema
    sig = causal_ema(raw, al['alpha'], np.zeros(len(raw), int))
    c = raw[:CALIB_WINDOWS]
    act = sustained(sig > c.mean() + k * (c.std() + 1e-12), al['m'])
    act[:CALIB_WINDOWS] = False
    return act


def replay(model, session=0, chunk_seed=0, alarm_mode='fixed', fs_out=None):
    """Replay one SEED-VIG session through VigilanceMonitor in random chunk sizes. -> (results, file name, fs).
    fs_out: resample the recording first (e.g. 250 Hz, the Unicorn rate)."""
    from .constants import ALL_CHANNELS
    from .prepare import find_dataset, read_raw
    m = load_model(model)
    raw_dir, _, _ = find_dataset(None)
    f = sorted(raw_dir.glob('*.mat'))[session]
    data, fs = read_raw(f)
    data = data[:, [ALL_CHANNELS.index(c) for c in m['channels']]]
    if fs_out and fs_out != fs:
        from scipy.signal import resample_poly
        from fractions import Fraction
        r = Fraction(int(fs_out), int(fs))
        data, fs = resample_poly(data, r.numerator, r.denominator, axis=0), fs_out
    mon = VigilanceMonitor(m, fs, alarm_mode=alarm_mode)
    rng = np.random.default_rng(chunk_seed)
    res, i = [], 0
    while i < len(data):
        n = int(rng.integers(1, 700))
        res += mon.push(data[i:i + n]); i += n
    return res, f.name, fs, data, mon


def check_streaming(model_path=MODEL_PATH, session=0):
    """Streaming = batch. For ridge_de: replay one SEED-VIG session in random chunk sizes and compare with a batch
    computation of the same model from the raw file (features, outputs, alarm). For the other front ends: compare
    with the model applied in batch to the cached windows of the evaluated real-time pipeline (P5-2)."""
    m = load_model(model_path)
    res, name, fs, data, _ = replay(m, session)
    mon_raw = np.array([r['raw'] for r in res if r['phase'] == 'monitoring'])
    mon_act = np.array([r['alarm_active'] for r in res if r['phase'] == 'monitoring'])
    if m.get('kind', 'ridge_de') == 'ridge_de':
        n = WIN_S * fs
        bands = {k: tuple(v) for k, v in m['bands_hz'].items()}
        F = np.stack([window_de(data[k * n:(k + 1) * n], fs, bands) for k in range(len(data) // n)])
        Z = (F - F[:CALIB_WINDOWS].mean(0)) / (F[:CALIB_WINDOWS].std(0) + 1e-6)
        raw = (Z * np.asarray(m['ridge']['coef'])).sum((1, 2)) + m['ridge']['intercept']
        ref = 'batch DE from the raw file'
    else:
        raw = evaluated_outputs(m, name)
        ref = 'evaluated real-time pipeline (cached windows, whole-session resampling)'
    k = min(len(raw), len(mon_raw) + CALIB_WINDOWS)
    d = mon_raw[:k - CALIB_WINDOWS] - raw[CALIB_WINDOWS:k]
    act = _alarm_batch(raw[:k], m['alarm'], float(m['alarm']['k']))
    return dict(model=m['name'], reference=ref, session=name, windows=len(res),
                max_abs_raw_diff=float(np.abs(d).max()),
                r_stream_vs_reference=float(np.corrcoef(mon_raw[:k - CALIB_WINDOWS], raw[CALIB_WINDOWS:k])[0, 1]),
                alarm_state_equal=bool(np.array_equal(mon_act[:k - CALIB_WINDOWS], act[CALIB_WINDOWS:k])),
                alarm_windows_differ=int((mon_act[:k - CALIB_WINDOWS] != act[CALIB_WINDOWS:k]).sum()),
                triggers=int(sum(r.get('trigger', False) for r in res)))


def evaluated_outputs(m, session_name):
    """Raw model output of a deep / probe model on the cached real-time windows of one session (the exact input of
    the leave-one-subject-out evaluation)."""
    from .data import channel_idx, load_meta, load_raw
    meta = load_meta()
    rows = np.where(meta['session_name'] == session_name)[0]
    rows = rows[np.argsort(meta['t'][rows])]
    if m['kind'] == 'deep_raw':
        import torch
        from .data import normalize_raw_session
        from .constants import DATA
        X = np.load(DATA / 'raw_cache' / 'raw128_causal.npy', mmap_mode='r')
        x = normalize_raw_session(np.asarray(X[rows][:, channel_idx(m['channels'])]), 'ea', CALIB_WINDOWS)
        fe = _DeepRaw(m, 200)
        with torch.no_grad():
            o = fe.net(torch.from_numpy(np.ascontiguousarray(x)))
        return torch.sigmoid(o.squeeze(1)).numpy().astype(float)
    if m['kind'] == 'cbramod_probe':
        from .cbramod import embed
        E = embed('causal', list(m['channels'])).astype(np.float64)[rows]
        mu, sd = E[:CALIB_WINDOWS].mean(0), E[:CALIB_WINDOWS].std(0) + 1e-6
        return ((E - mu) / sd * np.asarray(m['ridge']['coef'])).sum((1, 2)) + m['ridge']['intercept']
    raise ValueError(m['kind'])
