"""
Real-time vigilance monitor for the g.tec Unicorn Hybrid Black (P3, P5-2, P5-3).

  # 1) test without hardware: replay a SEED-VIG recording (200 Hz) as if it were a live stream
  python scripts/unicorn_realtime.py --source file --file <path to SEED-VIG Raw_Data/xx.mat> --speed 0

  # 2) live: start g.tec's Unicorn LSL app (stream type EEG, 250 Hz), then
  pip install pylsl
  python scripts/unicorn_realtime.py --source lsl

  # model choice (P5-2): a short name or a path to a model JSON
  --model ridge8 | ridge8-nogamma | eegnet8 | conformer8 | cbramod-probe8
  # alarm threshold (P5-3): fixed k, or start at k0 and raise k after each "I am not drowsy" key press
  --alarm-mode fixed | feedback        (feedback key: SPACE in the console; elsewhere type n + Enter)
  --mains 60                           (cbramod-probe8 only: notch frequency; Taiwan 60 Hz, SEED-VIG 50 Hz)

The 8 Unicorn electrodes must be moved to the model's positions, in this order on the Unicorn channels 1-8:
  TP8, PO4, T7, O2, POZ, TP7, P2, OZ      (see report/unicorn_setup.md; reference/ground on the mastoids)
The first 5 minutes are the unlabeled calibration: sit still, eyes open, normal alertness.
Every 8 s one line is printed (and written to --log as CSV): PERCLOS estimate, level, alarm score, alarm.
Key presses are written to <log>_keys.csv with the wall-clock time, the LSL clock (if pylsl is installed) and the
window index.
"""
import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vig.deploy import VigilanceMonitor, load_model  # noqa: E402
from vig.export import PILOT_MODELS  # noqa: E402

LOG_FIELDS = ['t', 'phase', 'raw', 'alarm_z', 'alarm_k', 'alarm_active', 'trigger', 'perclos_display', 'level',
              'calibration_done', 'wall_time', 'lsl_time']


def file_source(path, channels, chunk_s=0.5, speed=1.0):
    from vig.constants import ALL_CHANNELS
    from vig.prepare import read_raw
    data, fs = read_raw(path)
    data = data[:, [ALL_CHANNELS.index(c) for c in channels]]
    n = int(chunk_s * fs)

    def gen():
        for i in range(0, len(data), n):
            if speed:
                time.sleep(chunk_s / speed)
            yield data[i:i + n]
    return fs, gen()


def lsl_source(stream_type='EEG', n_ch=8):
    try:
        from pylsl import StreamInlet, resolve_byprop
    except ImportError:
        sys.exit('pylsl is not installed: pip install pylsl (and start the Unicorn LSL app)')
    print(f'looking for an LSL stream of type {stream_type} ...')
    streams = resolve_byprop('type', stream_type, timeout=30)
    if not streams:
        sys.exit('no LSL stream found')
    inlet = StreamInlet(streams[0])
    fs = inlet.info().nominal_srate()
    print(f'connected: {inlet.info().name()} at {fs:g} Hz, {inlet.info().channel_count()} channels '
          f'(using the first {n_ch} as EEG)')

    def gen():
        while True:
            chunk, _ = inlet.pull_chunk(timeout=1.0)
            if chunk:
                yield np.asarray(chunk)[:, :n_ch]
    return fs, gen()


def lsl_clock():
    try:
        from pylsl import local_clock
        return local_clock()
    except ImportError:
        return float('nan')


class KeyListener:
    """'I am not drowsy' key: SPACE in a Windows console (msvcrt), otherwise a line starting with n on stdin."""

    def __init__(self):
        self.pending = []
        self.lock = threading.Lock()
        try:
            import msvcrt
            self.msvcrt = msvcrt if sys.stdin.isatty() else None
        except ImportError:
            self.msvcrt = None
        if self.msvcrt is None:
            threading.Thread(target=self._stdin, daemon=True).start()

    def _stdin(self):
        for line in sys.stdin:
            if line.strip().lower().startswith('n'):
                with self.lock:
                    self.pending.append((time.time(), lsl_clock()))

    def poll(self):
        if self.msvcrt is not None:
            while self.msvcrt.kbhit():
                if self.msvcrt.getwch() == ' ':
                    self.pending.append((time.time(), lsl_clock()))
        with self.lock:
            out, self.pending = self.pending, []
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--model', default='ridge8', help='short name (' + ', '.join(PILOT_MODELS) + ') or a model JSON')
    ap.add_argument('--source', choices=['file', 'lsl'], default='file')
    ap.add_argument('--file', help='SEED-VIG Raw_Data .mat for --source file')
    ap.add_argument('--speed', type=float, default=0.0, help='file replay speed (1 = real time, 0 = as fast as possible)')
    ap.add_argument('--alarm-mode', choices=['fixed', 'feedback'], default='fixed')
    ap.add_argument('--mains', type=float, default=None, help='cbramod-probe8: mains notch frequency (Hz)')
    ap.add_argument('--log', default=None, help='CSV log of every window (key presses: <log>_keys.csv)')
    ap.add_argument('--quiet', action='store_true', help='print only alarms and the calibration status')
    ap.add_argument('--no-keys', action='store_true', help='do not listen for the "I am not drowsy" key')
    a = ap.parse_args()

    model = load_model(a.model)
    if a.source == 'file':
        if not a.file:
            sys.exit('--file is required for --source file')
        fs, chunks = file_source(a.file, model['channels'], speed=a.speed)
    else:
        fs, chunks = lsl_source()
    mon = VigilanceMonitor(model, fs, alarm_mode=a.alarm_mode, mains_hz=a.mains)
    print(f'model {model["name"]} ({model.get("kind", "ridge_de")}, {model["created"]}), '
          f'electrodes {" ".join(model["channels"])}, fs {fs:g} Hz, alarm {a.alarm_mode} (k {mon.k:g})')
    print(f'calibration: first {model["calibration_windows"] * model["window_s"] / 60:.0f} min, stay alert and still')
    if a.alarm_mode == 'feedback':
        print('after a false alarm press SPACE (or type n + Enter): "I am not drowsy"')
    keys = None if a.no_keys else KeyListener()
    logf = open(a.log, 'w', newline='', encoding='utf-8') if a.log else None
    keyf = open(Path(a.log).with_name(Path(a.log).stem + '_keys.csv'), 'w', newline='', encoding='utf-8') \
        if a.log and keys else None
    writer = csv.DictWriter(logf, fieldnames=LOG_FIELDS, extrasaction='ignore') if logf else None
    kwriter = csv.writer(keyf) if keyf else None
    if writer:
        writer.writeheader()
    if kwriter:
        kwriter.writerow(['wall_time', 'lsl_time', 'window', 'k_before', 'k_after'])
    try:
        for chunk in chunks:
            for wall, lsl in (keys.poll() if keys else []):
                kb = mon.k
                ka = mon.not_drowsy(when=wall)
                if kwriter:
                    kwriter.writerow([f'{wall:.3f}', f'{lsl:.4f}', mon.t - 1, kb, ka])
                print(f'  "I am not drowsy" recorded (k {kb:g} -> {ka:g})')
            for r in mon.push(chunk):
                r.update(wall_time=f'{time.time():.3f}', lsl_time=f'{lsl_clock():.4f}')
                if writer:
                    writer.writerow(r)
                mins = (r['t'] + 1) * model['window_s'] / 60
                if r.get('calibration_done'):
                    print(f'[{mins:6.1f} min] calibration done, monitoring starts')
                elif r['phase'] == 'monitoring':
                    flag = '  *** ALARM ***' if r['trigger'] else ''
                    if not a.quiet or r['trigger']:
                        print(f'[{mins:6.1f} min] PERCLOS~{r["perclos_display"]:.2f} ({r["level"]:6s}) '
                              f'alarm score {r["alarm_z"]:+5.1f} / {r["alarm_k"]:g}{flag}')
    except KeyboardInterrupt:
        pass
    finally:
        for f in (logf, keyf):
            if f:
                f.close()


if __name__ == '__main__':
    main()
