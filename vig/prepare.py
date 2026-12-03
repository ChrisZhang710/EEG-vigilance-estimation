"""
One-time data preparation (python run_all.py prepare).

  data/session_map.csv          npy session -> file name -> subject (matched by PERCLOS)
  data/X_causalDE_9x9.npy       per-window DE from raw EEG (no LDS), Mega 9x9 layout
  data/raw_cache/raw128_offline.npy   1-40 Hz zero-phase band-pass, 128 Hz   [N, 17, 1024]
  data/raw_cache/raw128_causal.npy    1-40 Hz causal band-pass,     128 Hz   [N, 17, 1024]

All arrays are in npy session order (= file names sorted alphabetically).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import ALL_CHANNELS, BANDS, DATA, KAGGLE_ID, N_SESSIONS, N_WIN

FS_RAW, FS_EEGNET, WIN_SEC = 200, 128, 8


# ----------------------------------------------------------------------------- raw files
def find_dataset(root=None):
    """-> (Raw_Data dir, perclos_labels dir, DE dir)"""
    if root is None:
        import kagglehub
        root = kagglehub.dataset_download(KAGGLE_ID)
    root = Path(root)

    def find(name):
        hits = [p for p in root.rglob('*') if p.is_dir() and p.name.lower() == name.lower()]
        if not hits:
            raise FileNotFoundError(f'{name}/ not found under {root}')
        return min(hits, key=lambda p: len(p.parts))
    return find('Raw_Data'), find('perclos_labels'), find('DE')


def _loadmat(path):
    from scipy.io import loadmat
    return loadmat(str(path), squeeze_me=True, struct_as_record=False)


def read_raw(path):
    """-> data [T, 17] float64 in ALL_CHANNELS order, sample rate"""
    eeg = _loadmat(path)['EEG']
    data = np.asarray(eeg.data, dtype=np.float64)
    if data.shape[0] < data.shape[1]:
        data = data.T
    chn = [str(c).strip().upper() for c in np.atleast_1d(eeg.chn)]
    return data[:, [chn.index(c) for c in ALL_CHANNELS]], int(np.ravel(eeg.sample_rate)[0])


def read_perclos(path):
    return np.asarray(_loadmat(path)['perclos'], dtype=np.float64).ravel()


def subject_of(name):
    return int(re.match(r'(\d+)', Path(name).name).group(1))


# ----------------------------------------------------------------------------- steps
def make_session_map(lab_dir, y_path=DATA / 'y_train_perclos.npy', out=DATA / 'session_map.csv'):
    files = sorted(lab_dir.glob('*.mat'))
    ref = {f.name: read_perclos(f) for f in files}
    y = np.load(y_path).astype(np.float64).ravel().reshape(N_SESSIONS, -1)
    rows, used = [], set()
    for s in range(N_SESSIONS):
        d = {n: np.abs(v - y[s]).max() for n, v in ref.items() if len(v) == y.shape[1]}
        name = min(d, key=d.get)
        if d[name] > 1e-4 or name in used:
            raise RuntimeError(f'npy session {s}: no unique PERCLOS match ({name}, {d[name]:.3g})')
        used.add(name)
        rows.append({'npy_session': s, 'session_name': name, 'subject': subject_of(name),
                     'max_abs_diff': d[name]})
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f'session map: {df.subject.nunique()} subjects, {len(df)} sessions -> {out}')
    return df


def window_de(data, fs=FS_RAW):
    """[T, C] -> DE [885, C, 4] using only the samples of each 8-s window."""
    win = WIN_SEC * fs
    x = data[:N_WIN * win].reshape(N_WIN, win, -1)
    x = (x - x.mean(1, keepdims=True)) * np.hanning(win)[None, :, None]
    psd = np.abs(np.fft.rfft(x, axis=1)) ** 2
    f = np.fft.rfftfreq(win, 1 / fs)
    return np.stack([0.5 * np.log(2 * np.pi * np.e * psd[:, (f >= lo) & (f < hi)].mean(1) + 1e-12)
                     for lo, hi in BANDS.values()], axis=-1)


def to_grid(E):
    """[N, 17, B] -> Mega [N, B, 9, 9] (same layout as X_train_Mega_9x9.npy)"""
    from .data import GRID_POS
    G = np.zeros((len(E), E.shape[2], 9, 9), dtype=np.float32)
    for i, ch in enumerate(ALL_CHANNELS):
        r, c = GRID_POS[ch]
        G[:, :, r, c] = E[:, i, :]
    return G


def raw_windows(data, causal, band=(1, 40)):
    from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt
    sos = butter(4, list(band), btype='band', fs=FS_RAW, output='sos')
    need = N_WIN * WIN_SEC * FS_RAW
    x = (sosfilt if causal else sosfiltfilt)(sos, data[:need], axis=0)
    x = resample_poly(x, FS_EEGNET, FS_RAW, axis=0)
    return x.reshape(N_WIN, WIN_SEC * FS_EEGNET, -1).transpose(0, 2, 1).astype(np.float32)


def raw200_windows(data, causal):
    """P4-2 CBraMod input: 200 Hz (no resampling), 0.3-75 Hz band-pass + 50 Hz notch as in the checkpoint's
    pre-training, amplitude / 100 (units of 100 uV). [N_WIN, C, 1600]."""
    from scipy.signal import butter, iirnotch, sosfilt, sosfiltfilt, tf2sos
    sos = np.vstack([butter(4, [0.3, 75], btype='band', fs=FS_RAW, output='sos'),
                     tf2sos(*iirnotch(50, 30, fs=FS_RAW))])
    need = N_WIN * WIN_SEC * FS_RAW
    x = (sosfilt if causal else sosfiltfilt)(sos, data[:need], axis=0) / 100.0
    return x.reshape(N_WIN, WIN_SEC * FS_RAW, -1).transpose(0, 2, 1).astype(np.float32)


def prepare_raw128_bw50(root=None):
    """P9-H: the 128-Hz end-to-end input with a 1-50 Hz band-pass instead of 1-40 Hz (everything else as raw_windows),
    causal filter only (the sensitivity runs are real time). -> data/raw_cache/raw128bw50_causal.npy"""
    raw_dir, lab_dir, _ = find_dataset(root)
    path = DATA / 'raw_cache' / 'raw128bw50_causal.npy'
    if path.exists():
        print(f'prepare_raw128_bw50: {path.name} exists')
        return
    smap = pd.read_csv(DATA / 'session_map.csv')
    out = []
    for n in smap.sort_values('npy_session').session_name.tolist():
        data, fs = read_raw(raw_dir / n)
        assert fs == FS_RAW
        out.append(raw_windows(data, causal=True, band=(1, 50)))
    np.save(path.with_suffix('.tmp.npy'), np.concatenate(out))
    path.with_suffix('.tmp.npy').replace(path)
    print(f'prepare_raw128_bw50: {path.name}')


def prepare_raw200(root=None):
    raw_dir, lab_dir, _ = find_dataset(root)
    names = pd.read_csv(DATA / 'session_map.csv').sort_values('npy_session').session_name.tolist()
    cache = DATA / 'raw_cache'
    for causal, tag in ((False, 'offline'), (True, 'causal')):
        path = cache / f'raw200_{tag}.npy'
        if path.exists():
            continue
        out = None
        for i, n in enumerate(names):
            data, fs = read_raw(raw_dir / n)
            assert fs == FS_RAW
            w = raw200_windows(data, causal)
            if out is None:
                out = np.lib.format.open_memmap(path.with_suffix('.tmp.npy'), mode='w+', dtype=np.float32,
                                                shape=(len(names) * N_WIN,) + w.shape[1:])
            out[i * N_WIN:(i + 1) * N_WIN] = w
        out.flush()
        del out
        path.with_suffix('.tmp.npy').replace(path)
        print(f'prepare_raw200: {path.name}')


def prepare(root=None, force=False):
    raw_dir, lab_dir, de_dir = find_dataset(root)
    smap_path = DATA / 'session_map.csv'
    smap = make_session_map(lab_dir) if force or not smap_path.exists() else pd.read_csv(smap_path)
    names = smap.sort_values('npy_session').session_name.tolist()

    cache = DATA / 'raw_cache'
    cache.mkdir(parents=True, exist_ok=True)
    targets = {'de': DATA / 'X_causalDE_9x9.npy',
               'off': cache / 'raw128_offline.npy', 'cau': cache / 'raw128_causal.npy'}
    todo = {k for k, p in targets.items() if force or not p.exists()}
    if not todo:
        print('prepare: everything cached')
        return
    out = {k: [] for k in todo}
    for n in names:
        data, fs = read_raw(raw_dir / n)
        assert fs == FS_RAW
        if 'de' in todo:
            out['de'].append(window_de(data))
        if 'off' in todo:
            out['off'].append(raw_windows(data, causal=False))
        if 'cau' in todo:
            out['cau'].append(raw_windows(data, causal=True))
        print(f'  prepared {n}')
    if 'de' in todo:
        E = np.concatenate(out['de'])
        np.save(targets['de'], to_grid(E))
        ref = np.concatenate([_loadmat(de_dir / n)['de_LDS'].transpose(1, 0, 2)[:, :, 1:5]
                              for n in names])
        r = [np.corrcoef(E[:, c, b], ref[:, c, b])[0, 1] for c in range(17) for b in range(4)]
        print(f'causal DE vs de_LDS: median r {np.median(r):.3f} (min {np.min(r):.3f})')
    for k in ('off', 'cau'):
        if k in todo:
            np.save(targets[k], np.concatenate(out[k]))
    print('prepare: done')
