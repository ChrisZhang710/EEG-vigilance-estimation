"""
P4-4 real-time inference cost and the alarm latency budget (python run_all.py compute).

Per model (8 electrodes, batch = 1 window, untrained weights; cost does not depend on the weights):
  parameters, serialised size, FLOPs (torch.utils.flop_counter), inference time per 8-s window
  (median and 95th percentile of >= 1000 repetitions) on one CPU thread and on the GPU, peak GPU memory
  (torch.cuda.max_memory_allocated) and an activation-memory estimate on the CPU (sum of all layer outputs).
Feature extraction, timed separately on one CPU thread at the Unicorn's 250 Hz:
  DE (mean removal, Hann, FFT band power, log) for the linear models;
  raw path of the deep models: 1-40 Hz Butterworth (causal, one window with state), resampling to 128 Hz,
  Euclidean alignment (8 x 8 matrix times the window).
Latency budget (from a change in drowsiness to the alarm), compared with the alarm simulation:
  window length + compute + EMA group delay alpha / (1 - alpha) windows + (m - 1) windows of persistence.
"""
import io
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from .constants import BANDS, GREEDY8
from .deploy import MODEL_PATH, window_de

REPS = 2000
WARM = 200
FS_UNICORN = 250
N_T = 1024                  # deep models: 8 s at 128 Hz


def _cpu_name():
    try:
        out = subprocess.run(['wmic', 'cpu', 'get', 'name'], capture_output=True, text=True, timeout=20).stdout
        return [l.strip() for l in out.splitlines() if l.strip() and l.strip() != 'Name'][0]
    except Exception:
        return platform.processor()


def _timeit(fn, reps=REPS, warm=WARM, sync=None):
    for _ in range(warm):
        fn()
    t = np.empty(reps)
    for i in range(reps):
        if sync:
            sync()
        t0 = time.perf_counter_ns()
        fn()
        if sync:
            sync()
        t[i] = time.perf_counter_ns() - t0
    t /= 1e6
    return float(np.median(t)), float(np.percentile(t, 95))


def _torch_models(n_ch=8):
    from .models import build_deep
    out = {}
    try:                                    # EmoCaps port is not distributed (THIRD_PARTY.md)
        from eeg_network import EfficientCapsNetSEEDVIG
        out['EmoCaps-8'] = (EfficientCapsNetSEEDVIG([n_ch, 4, 1], 3), (1, n_ch, 4, 1))
    except ImportError:
        pass
    return out | {
        'EEGNet-8': (build_deep('eegnet', n_ch, N_T, 1), (1, n_ch, N_T)),
        'ShallowConvNet-8': (build_deep('shallow', n_ch, N_T, 1), (1, n_ch, N_T)),
        'EEG-Conformer-8': (build_deep('conformer', n_ch, N_T, 1), (1, n_ch, N_T)),
        'CBraMod-8': (build_deep('cbramod', n_ch, 1600, 1), (1, n_ch, 1600)),     # 200 Hz input
        'LaBraM-8': (build_deep('labram', n_ch, 1600, 1, ch_names=GREEDY8[:n_ch]), (1, n_ch, 1600)),
    }


def _act_memory(model, x):
    import torch
    tot = [0]

    def hook(_, __, out):
        for o in (out if isinstance(out, (tuple, list)) else (out,)):
            if torch.is_tensor(o):
                tot[0] += o.numel() * o.element_size()
    hs = [m.register_forward_hook(hook) for m in model.modules() if not list(m.children())]
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return tot[0]


def torch_costs():
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    rows = []
    torch.set_num_threads(1)
    for name, (m, shape) in _torch_models().items():
        m.eval()
        x = torch.rand(*shape)
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(x)
        par = sum(p.numel() for p in m.parameters())
        par_b = sum(p.numel() * p.element_size() for p in m.parameters())
        with torch.no_grad():
            cpu = _timeit(lambda: m(x))
        r = dict(model=name, params=par, file_kb=len(buf.getvalue()) / 1024, flops=int(fc.get_total_flops()),
                 cpu_ms_median=cpu[0], cpu_ms_p95=cpu[1],
                 cpu_mem_mb=(par_b + _act_memory(m, x)) / 2 ** 20)
        if torch.cuda.is_available():
            g = m.to('cuda')
            xg = x.to('cuda')
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            with torch.no_grad():
                gpu = _timeit(lambda: g(xg), sync=torch.cuda.synchronize)
            r.update(gpu_ms_median=gpu[0], gpu_ms_p95=gpu[1],
                     gpu_mem_mb=(torch.cuda.max_memory_allocated() - base + par_b) / 2 ** 20)
            m.to('cpu')
        rows.append(r)
        print(r, flush=True)
    return rows


def linear_costs():
    """Ridge-8 (the deployed JSON) and LR-8 (3 x 32 + 3 weights): z-score + dot product, numpy, one thread."""
    model = json.loads(Path(MODEL_PATH).read_text(encoding='utf-8'))
    W = np.asarray(model['ridge']['coef'], float)
    mu, sd = np.zeros_like(W), np.ones_like(W)
    de = np.random.default_rng(0).normal(size=W.shape)
    Wl = np.random.default_rng(1).normal(size=(3,) + W.shape)
    rows = []
    t = _timeit(lambda: float((((de - mu) / sd) * W).sum() + 0.1))
    rows.append(dict(model='Ridge-8', params=W.size + 1, file_kb=Path(MODEL_PATH).stat().st_size / 1024,
                     flops=3 * W.size + 1, cpu_ms_median=t[0], cpu_ms_p95=t[1], cpu_mem_mb=(3 * W.size * 8) / 2 ** 20))
    t = _timeit(lambda: np.argmax((((de - mu) / sd)[None] * Wl).sum((1, 2))))
    rows.append(dict(model='LR-8', params=Wl.size + 3, file_kb=(Wl.size + 3) * 8 / 1024,
                     flops=2 * W.size + 2 * Wl.size, cpu_ms_median=t[0], cpu_ms_p95=t[1],
                     cpu_mem_mb=(Wl.size + 2 * W.size) * 8 / 2 ** 20))
    return rows


def feature_costs():
    from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi
    rng = np.random.default_rng(0)
    n = 8 * FS_UNICORN
    x = rng.normal(size=(n, 8)) * 20
    rows = []
    t = _timeit(lambda: window_de(x, FS_UNICORN))
    f_fft = 8 * 5 * n * np.log2(n)                                # radix-2 estimate per channel x 8
    rows.append(dict(step='DE: mean removal, Hann, FFT band power, log (8 ch)', cpu_ms_median=t[0], cpu_ms_p95=t[1],
                     flops=int(f_fft + 8 * 4 * n)))
    sos = butter(4, [1, 40], btype='band', fs=FS_UNICORN, output='sos')
    zi = np.repeat(sosfilt_zi(sos)[:, :, None], 8, axis=2)
    t = _timeit(lambda: sosfilt(sos, x, axis=0, zi=zi))
    rows.append(dict(step='raw path: 1-40 Hz Butterworth, causal (8 ch)', cpu_ms_median=t[0], cpu_ms_p95=t[1],
                     flops=int(8 * n * 4 * 9)))
    t = _timeit(lambda: resample_poly(x, 64, 125, axis=0))
    rows.append(dict(step='raw path: resample 250 -> 128 Hz (8 ch)', cpu_ms_median=t[0], cpu_ms_p95=t[1], flops=None))
    R = rng.normal(size=(8, 8))
    R = R @ R.T / 8 + np.eye(8)
    w, V = np.linalg.eigh(R)
    P = V @ np.diag(w ** -0.5) @ V.T
    xr = rng.normal(size=(8, N_T)).astype(np.float32)
    Pf = P.astype(np.float32)
    t = _timeit(lambda: Pf @ xr)
    rows.append(dict(step='raw path: Euclidean alignment (8 x 8 times 8 x 1024)', cpu_ms_median=t[0], cpu_ms_p95=t[1],
                     flops=int(2 * 8 * 8 * N_T)))
    return rows


def latency_budget(out_dir):
    """Delay from a step change in drowsiness to the alarm, theoretical vs. the P1-7 simulation."""
    from .alarms import WIN_S
    rows = []
    sim = {}
    f = Path(out_dir) / 'alarm_delay_breakdown.csv'
    if f.exists():
        import pandas as pd
        D = pd.read_csv(f)
        for _, r in D.iterrows():
            sim[(float(r.alpha), int(r.m))] = r
    for a, m in ((0.8, 8), (0.5, 8), (0.8, 4), (0.0, 8)):
        ema = a / (1 - a) if a else 0.0
        tot = WIN_S + ema * WIN_S + (m - 1) * WIN_S
        s = sim.get((a, m))
        rows.append(dict(alpha=a, m=m, window_s=WIN_S, ema_group_delay_s=ema * WIN_S, persistence_s=(m - 1) * WIN_S,
                         theory_s=tot,
                         sim_delay_median_s=float(s.delay_median_s) if s is not None and 'delay_median_s' in s else None,
                         sim_det_rate=float(s.det_rate) if s is not None and 'det_rate' in s else None))
    return rows


def compute_report(out_dir):
    import pandas as pd
    import torch
    out_dir = Path(out_dir)
    M = pd.DataFrame(linear_costs() + torch_costs())
    Fc = pd.DataFrame(feature_costs())
    B = pd.DataFrame(latency_budget(out_dir))
    M.to_csv(out_dir / 'compute_models.csv', index=False)
    Fc.to_csv(out_dir / 'compute_features.csv', index=False)
    B.to_csv(out_dir / 'compute_latency.csv', index=False)
    info = dict(cpu=_cpu_name(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                torch=torch.__version__, numpy=np.__version__, threads=1, reps=REPS)
    (out_dir / 'compute.json').write_text(json.dumps(dict(info=info, models=M.to_dict('records'),
                                                          features=Fc.to_dict('records'),
                                                          latency=B.to_dict('records')), indent=1, default=float),
                                         encoding='utf-8')
    L = ['# P4-4 inference cost and latency', '',
         f'CPU: {info["cpu"]} (1 thread); GPU: {info["gpu"]}; torch {info["torch"]}. Batch = 1 window, '
         f'{REPS} repetitions after {WARM} warm-up runs. Linear models: numpy.', '',
         '| model | parameters | file (kB) | FLOPs | CPU ms (median / p95) | GPU ms (median / p95) | memory CPU est. / GPU peak (MB) |',
         '|---|---|---|---|---|---|---|']
    for _, r in M.iterrows():
        g = f'{r.gpu_ms_median:.3f} / {r.gpu_ms_p95:.3f}' if 'gpu_ms_median' in r and pd.notna(r.get('gpu_ms_median')) else '--'
        gm = f'{r.gpu_mem_mb:.2f}' if 'gpu_mem_mb' in r and pd.notna(r.get('gpu_mem_mb')) else '--'
        L.append(f'| {r.model} | {int(r.params):,} | {r.file_kb:.1f} | {int(r.flops):,} | {r.cpu_ms_median:.3f} / {r.cpu_ms_p95:.3f} | '
                 f'{g} | {r.cpu_mem_mb:.3f} / {gm} |')
    L += ['', '## Feature extraction (one 8-s window at 250 Hz, 8 channels, 1 CPU thread)', '',
          '| step | ms (median / p95) | FLOPs (approx.) |', '|---|---|---|']
    for _, r in Fc.iterrows():
        L.append(f'| {r.step} | {r.cpu_ms_median:.3f} / {r.cpu_ms_p95:.3f} | {"" if pd.isna(r.flops) else f"{int(r.flops):,}"} |')
    L += ['', '## Latency budget from a step change in drowsiness to the alarm', '',
          '| alpha | m | window | EMA group delay | persistence (m-1 windows) | theory | simulated median delay (detection) |',
          '|---|---|---|---|---|---|---|']
    for _, r in B.iterrows():
        sd = '--' if pd.isna(r.sim_delay_median_s) else f'{r.sim_delay_median_s:.0f} s ({100 * r.sim_det_rate:.0f}%)'
        L.append(f'| {r.alpha:g} | {r.m} | {r.window_s:.0f} s | {r.ema_group_delay_s:.0f} s | {r.persistence_s:.0f} s | '
                 f'{r.theory_s:.0f} s | {sd} |')
    (out_dir / 'compute.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
