"""
P5-2 / P5-3: final models for the pilot, trained on all 21 SEED-VIG subjects, real-time inputs.

  python run_all.py export --date 2026-11-23
    -> models/<name>.json (+ .pt for the networks), models/MANIFEST.json (SHA-256 of every file the monitor loads),
       runs/<date>/deploy_checks.json (sampling rate, streaming = batch for every model, feedback-alarm replay)

  name             kind            settings (all from the leave-one-subject-out runs or a CV over the 21 subjects)
  ridge8           ridge_de        main system; lambda + display EMA by group 4-fold CV (vig.deploy.train_final)
  ridge8-nogamma   ridge_de        theta / alpha / beta only (24 features): fallback if the temporal electrodes
                                   carry too much muscle activity (P4-3); same CV
  eegnet8          deep_raw        EEGNet-8 regression; epochs = median of the 21 LOSO inner-CV choices
  conformer8       deep_raw        EEG-Conformer-8 regression (best end-to-end model in real time); same rule
  cbramod-probe8   cbramod_probe   frozen CBraMod encoder + Ridge on the calibration-z-scored embeddings; lambda +
                                   display EMA by the same CV as ridge8 (the encoder weights stay in models/pretrained)

Display VM map: ridge models from the CV out-of-fold output (as before); networks from their leave-one-subject-out
real-time predictions (runs/<date>/realtime__<run>/predictions.npz, already smoothed with the fold's EMA).
Alarm: the relative rule with the operating point the alarm simulation chose most often for that model (P1-7,
alarm_operating_points.csv, PERCLOS >= 0.70 events); models without an alarm simulation keep Ridge-8's.
Feedback mode (P5-3): k0 and delta are the values chosen in every leave-one-subject-out fold of the Cao 2019
analysis (alarm_adapt.json, deployed model, CPz reference, from the end of the calibration).
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .constants import CALIB_WINDOWS, GREEDY8
from .deploy import (ALARM, ALARM_RULE, MODEL_DIR, WIN_S, _cv_ridge, _save, _vm, check_sampling_rate,
                     check_streaming, load_model, replay, sha256, train_final)

PILOT_MODELS = {'ridge8': 'vigilance_ridge8.json', 'ridge8-nogamma': 'vigilance_ridge8_nogamma.json',
                'eegnet8': 'pilot_eegnet8_reg.json', 'conformer8': 'pilot_conformer8_reg.json',
                'cbramod-probe8': 'pilot_cbramod_probe8.json'}
DEEP = {'eegnet8': ('eegnet', 'EEGNet-8-reg', 'EEGNet-8-reg, relative'),
        'conformer8': ('conformer', 'Conformer-8-reg', 'EEG-Conformer-8-reg, relative')}
SEED = 20261124


# ----------------------------------------------------------------------------- settings from earlier runs
def feedback_settings(out_dir):
    """(k0, delta) of the feedback rule M3 chosen in the Cao 2019 LOSO folds (deployed model, CPz, calib period)."""
    p = Path(out_dir) / 'alarm_adapt.json'
    if not p.exists():
        return None
    ch = json.loads(p.read_text(encoding='utf-8'))['info']['chosen']['A_cpz']['calib']
    k0, n0 = max(ch['k0'].items(), key=lambda kv: kv[1])
    d, nd = max(ch['delta'].items(), key=lambda kv: kv[1])
    return dict(k0=float(k0), delta=float(d), folds_k0=int(n0), folds_delta=int(nd),
                source='alarm_adapt.json (Cao 2019, 27 leave-one-subject-out folds, deployed Ridge-8, CPz); '
                       'tuned for the Ridge-8 output, used unchanged for the other models',
                rule='start at k0; every "I am not drowsy" key press after an alarm raises k by delta')


def alarm_settings(out_dir, system):
    """Most frequent (alpha, k, m) of the P1-7 alarm simulation for one system (PERCLOS >= 0.70 events)."""
    import pandas as pd
    p = Path(out_dir) / 'alarm_operating_points.csv'
    if system is None or not p.exists():
        return dict(ALARM), 'Ridge-8 operating point (no alarm simulation for this model)'
    op = pd.read_csv(p)
    op = op[(op.system == system) & (op.events == 'abs')]
    (a, k, m), n = Counter(zip(op.alpha, op.level, op.m)).most_common(1)[0]
    return (dict(alpha=float(a), k=float(k), m=int(m), rearm_windows=ALARM['rearm_windows']),
            f'P1-7 alarm simulation, chosen in {n} of {len(op)} folds')


def _alarm_block(out_dir, system, fb):
    al, src = alarm_settings(out_dir, system)
    al.update(rule=ALARM_RULE, source=src)
    if fb:
        al['feedback'] = fb
    return al


# ----------------------------------------------------------------------------- exports
def export_ridge(out_dir, fb):
    m = train_final(path=None)
    m['alarm'] = _alarm_block(out_dir, 'Ridge-8, relative', fb)
    _save(m, MODEL_DIR / PILOT_MODELS['ridge8'], 'Ridge-8')
    m = train_final(path=None, bands=('theta', 'alpha', 'beta'), name='vigilance_ridge8_nogamma',
                    description='Ridge-8 without the gamma band (theta, alpha, beta: 24 features), trained on all 21 '
                                'SEED-VIG subjects (real-time features). Fallback when the temporal electrodes carry '
                                'muscle activity (TODO P4-3 / P5-2). See vig/export.py.')
    m['alarm'] = _alarm_block(out_dir, None, fb)
    _save(m, MODEL_DIR / PILOT_MODELS['ridge8-nogamma'], 'Ridge-8 without gamma')


def export_deep(out_dir, key, fb):
    import torch
    from .data import load_meta, load_raw
    from .models import device, eegnet_train
    arch, run, system = DEEP[key]
    meta = load_meta()
    folds = json.loads((Path(out_dir) / f'realtime__{run}' / 'exp.json').read_text())['folds']
    ep = [int(v['epochs']) for v in folds.values()]
    epochs = int(np.round(np.median(ep)))
    alpha = float(np.median([v['alpha'] for v in folds.values()]))
    X = load_raw('causal', 'calib', list(GREEDY8), mode='ea')                     # evaluated real-time input
    dev = device()
    Xg = torch.from_numpy(X).to(dev)
    y = torch.from_numpy(meta['perclos'].astype(np.float32)).to(dev)
    net, _ = eegnet_train(Xg, y, torch.arange(len(X), device=dev), 'reg', epochs, SEED, arch=arch,
                          ch_names=list(GREEDY8))
    wfile = Path(PILOT_MODELS[key]).with_suffix('.pt').name
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, MODEL_DIR / wfile)
    del Xg, net
    torch.cuda.empty_cache()
    P = np.load(Path(out_dir) / f'realtime__{run}' / 'predictions.npz')['out']
    model = dict(
        name=Path(PILOT_MODELS[key]).stem, kind='deep_raw', arch=arch, created=_now(),
        description=f'{run} (sigmoid output = PERCLOS) trained on all 21 SEED-VIG subjects with the evaluated '
                    'real-time input (causal 1-40 Hz band-pass, 128 Hz, Euclidean alignment from the 5-min '
                    'calibration). Comparison model for the pilot (TODO P5-2). See vig/export.py.',
        channels=list(GREEDY8), window_s=WIN_S, calibration_windows=CALIB_WINDOWS,
        input=dict(fs_hz=128, bandpass_hz=[1, 40], filter='4th-order Butterworth, causal (state kept)',
                   alignment='Euclidean alignment, reference covariance from the calibration windows',
                   resampling='per window, polyphase, 1 s of left context'),
        weights=wfile, weights_sha256=sha256(MODEL_DIR / wfile),
        training=dict(subjects=21, sessions=23, epochs=epochs, epochs_loso_folds=ep, seed=SEED,
                      rule='epochs = median of the 21 leave-one-subject-out inner-CV choices'),
        display=dict(ema_alpha=alpha, variance_matching=_vm(P, alpha, meta, smoothed=True),
                     vm_source='leave-one-subject-out real-time predictions'),
        alarm=_alarm_block(out_dir, system, fb))
    _save(model, MODEL_DIR / PILOT_MODELS[key], f'{arch}, {epochs} epochs, display EMA {alpha:g}')


def export_probe(out_dir, fb):
    from sklearn.linear_model import Ridge
    from .cbramod import WEIGHTS, embed
    from .data import load_meta, zscore_sessions
    meta = load_meta()
    E = zscore_sessions(embed('causal', list(GREEDY8)).astype(np.float64), meta['session'], 'calib')
    hp, a, sc, oof = _cv_ridge(E, meta, SEED)
    r = Ridge(alpha=hp['alpha']).fit(E.reshape(len(E), -1), meta['perclos'].astype(float))
    model = dict(
        name=Path(PILOT_MODELS['cbramod-probe8']).stem, kind='cbramod_probe', created=_now(),
        description='Frozen CBraMod encoder (Wang et al. 2025, released weights) + Ridge on the per-channel embeddings '
                    '(mean over the 8 one-second patches, z-scored with the 5-min calibration), trained on all 21 '
                    'SEED-VIG subjects. Optional comparison model for the pilot (TODO P5-2). See vig/export.py.',
        channels=list(GREEDY8), window_s=WIN_S, calibration_windows=CALIB_WINDOWS,
        input=dict(fs_hz=200, bandpass_hz=[0.3, 75], mains_hz=50,
                   filter='4th-order Butterworth band-pass + notch (Q 30) at the mains frequency, causal; set '
                          '--mains 60 in Taiwan (SEED-VIG was recorded with 50 Hz mains)',
                   units='100 uV (input divided by 100)', resampling='per window to 200 Hz, 1 s of left context'),
        encoder_weights=str(WEIGHTS.relative_to(MODEL_DIR)).replace('\\', '/'), encoder_weights_sha256=sha256(WEIGHTS),
        ridge=dict(lam=hp['alpha'], coef=r.coef_.reshape(len(GREEDY8), -1).round(10).tolist(),
                   intercept=float(r.intercept_)),
        display=dict(ema_alpha=float(a), variance_matching=_vm(oof, a, meta), inner_cv_r=float(sc)),
        alarm=_alarm_block(out_dir, None, fb),
        training=dict(subjects=21, sessions=23, fs_hz=200, seed=SEED,
                      rule='lambda and display EMA by group 4-fold CV over the 21 subjects (criterion r)'))
    _save(model, MODEL_DIR / PILOT_MODELS['cbramod-probe8'], f'lambda {hp["alpha"]:g}, display EMA {a:g}, inner r {sc:.3f}')


def _now():
    import datetime as dt
    return dt.datetime.now().isoformat(timespec='seconds')


def write_manifest():
    files = {}
    for key, f in PILOT_MODELS.items():
        p = MODEL_DIR / f
        if not p.exists():
            continue
        m = json.loads(p.read_text(encoding='utf-8'))
        files[f] = sha256(p)
        if m.get('weights'):
            files[m['weights']] = sha256(MODEL_DIR / m['weights'])
        if m.get('encoder_weights'):
            files[m['encoder_weights']] = sha256(MODEL_DIR / m['encoder_weights'])
    man = dict(created=_now(), models={k: v for k, v in PILOT_MODELS.items() if (MODEL_DIR / v).exists()},
               sha256=files, note='Check before a pilot session: python run_all.py export --verify-only')
    (MODEL_DIR / 'MANIFEST.json').write_text(json.dumps(man, indent=1), encoding='utf-8')
    return man


def verify_manifest():
    man = json.loads((MODEL_DIR / 'MANIFEST.json').read_text(encoding='utf-8'))
    bad = {f: h for f, h in man['sha256'].items() if sha256(MODEL_DIR / f) != h}
    return dict(ok=not bad, mismatched=sorted(bad))


# ----------------------------------------------------------------------------- P5-3 check
def check_feedback(model='ridge8', sessions=range(23)):
    """Replay SEED-VIG through the monitor in feedback mode; every trigger outside a PERCLOS >= 0.70 event counts as a
    press of the "I am not drowsy" key. Compare the triggers with vig.alarm_adapt.simulate on the same raw output
    (the offline simulation used for the Cao 2019 analysis)."""
    from .alarm_adapt import sd_calib, simulate
    from .alarms import TOL, true_events
    from .data import load_meta
    from .deploy import VigilanceMonitor
    from .constants import ALL_CHANNELS
    from .prepare import find_dataset, read_raw
    meta = load_meta()
    m = load_model(model)
    fb = m['alarm']['feedback']
    raw_dir, _, _ = find_dataset(None)
    files = sorted(raw_dir.glob('*.mat'))
    out = []
    for si in sessions:
        f = files[si]
        rows = np.where(meta['session_name'] == f.name)[0]
        y = meta['perclos'][rows[np.argsort(meta['t'][rows])]]
        ev = true_events(y, 'abs')
        data, fs = read_raw(f)
        data = data[:, [ALL_CHANNELS.index(c) for c in m['channels']]][:len(y) * WIN_S * fs]
        mon = VigilanceMonitor(m, fs, alarm_mode='feedback')
        res, trig, raws, cal = [], [], [], []
        for i in range(0, len(data), 1000):
            for r in mon.push(data[i:i + 1000]):
                res.append(r)
                if r['phase'] == 'monitoring':
                    raws.append(r['raw'])
                    if r['trigger']:
                        trig.append(r['t'])
                        if not any(s - TOL <= r['t'] < e + TOL for s, e in ev):
                            mon.not_drowsy()
        raw = np.r_[mon.calib_raw, raws]
        assert m['alarm']['alpha'] == ALARM['alpha'] and m['alarm']['m'] == ALARM['m']   # simulate() uses these
        sim = simulate(raw, sd_calib(raw), fb['k0'], ev, fb['delta'])
        out.append(dict(session=f.name, events=len(ev), monitor_triggers=len(trig), simulate_triggers=len(sim),
                        same_triggers=bool(np.array_equal(np.array(trig, int), sim)),
                        presses=len(mon.feedback_log), k_end=mon.k))
    tot = dict(sessions=len(out), all_equal=all(o['same_triggers'] for o in out),
               triggers=sum(o['monitor_triggers'] for o in out), presses=sum(o['presses'] for o in out),
               k0=fb['k0'], delta=fb['delta'])
    return dict(summary=tot, sessions=out)


# ----------------------------------------------------------------------------- driver
def export_all(out_dir, models=None):
    out_dir = Path(out_dir)
    fb = feedback_settings(out_dir)
    models = models or list(PILOT_MODELS)
    if 'ridge8' in models or 'ridge8-nogamma' in models:
        export_ridge(out_dir, fb)
    for k in ('eegnet8', 'conformer8'):
        if k in models:
            export_deep(out_dir, k, fb)
    if 'cbramod-probe8' in models:
        export_probe(out_dir, fb)
    man = write_manifest()
    chk = dict(sampling_rate_200_vs_250=check_sampling_rate(),
               streaming_vs_batch={k: check_streaming(MODEL_DIR / f) for k, f in PILOT_MODELS.items()
                                   if (MODEL_DIR / f).exists()},
               streaming_250hz={k: _check_250(k) for k in PILOT_MODELS if (MODEL_DIR / PILOT_MODELS[k]).exists()},
               feedback_alarm_replay=check_feedback('ridge8'),
               manifest=verify_manifest())
    (out_dir / 'deploy_checks.json').write_text(json.dumps(chk, indent=1, default=float), encoding='utf-8')
    return chk, man


def _check_250(key):
    """The same session resampled to 250 Hz (the Unicorn rate) through the monitor: output vs. the 200 Hz replay."""
    a, *_ = replay(key, 0)
    b, *_ = replay(key, 0, fs_out=250)
    ra = np.array([r['raw'] for r in a if r['phase'] == 'monitoring'])
    rb = np.array([r['raw'] for r in b if r['phase'] == 'monitoring'])
    n = min(len(ra), len(rb))
    return dict(r_200_vs_250=float(np.corrcoef(ra[:n], rb[:n])[0, 1]), max_abs_diff=float(np.abs(ra[:n] - rb[:n]).max()),
                sd_raw=float(ra[:n].std()))
