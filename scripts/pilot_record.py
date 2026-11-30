"""
P5-4: one launcher that records a pilot session (report/own_recording_protocol.md, report/pilot_analysis_plan.md).

  # full session with the Unicorn (start g.tec's Unicorn LSL app first) and the webcam
  python scripts/pilot_record.py --subject P01 --eeg lsl --camera 0

  # without the headset: replay a SEED-VIG recording as an LSL EEG stream (250 Hz) instead of the Unicorn
  python scripts/pilot_record.py --subject TEST --eeg replay --file <SEED-VIG Raw_Data/xx.mat> --camera 0 --minutes 10

  # software test without camera / LSL / a person: simulated EAR, automatic KSS / PVT answers, short schedule
  python scripts/pilot_record.py --subject AUTO --eeg replay --file <xx.mat> --camera sim --auto --minutes 7

Recorded (all on one clock: pylsl.local_clock(), or time.perf_counter() if pylsl is missing), to
data/pilot/<subject>_<yyyymmdd-hhmm>/ in the format vig/pilot.py reads (see its docstring):
  eeg.csv, camera.csv + camera_calib.json, kss.csv, pvt.csv, markers.csv, schedule.csv, monitor.csv, session.json
Schedule (minutes from the start; --minutes is the total length):
  0-5 calibration (eyes open, still)  ->  5-8 awake anchor: KSS + 3-min PVT  ->  8-end monotonous task with a KSS
  prompt every 5 min and a 3-min PVT every 15 min  ->  final KSS.
The subject window shows only the task screen, KSS and PVT; the live monitor's output and alarms go to monitor.csv
and the experimenter window, never to the subject. Experimenter keys (experimenter window focused):
  t talk, e eat / drink, a adjust electrodes, o other (each 8 s unless pressed again to end), d / f drowsy anchor
  start / end, q stop.
Dependencies: pylsl (LSL), opencv-python + mediapipe (webcam EAR); see requirements-pilot.txt.
"""
import argparse
import csv
import json
import queue
import random
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vig.deploy import VigilanceMonitor, load_model, sha256  # noqa: E402
from vig.export import PILOT_MODELS  # noqa: E402

try:
    import pylsl
    clock = pylsl.local_clock
except ImportError:
    pylsl = None
    clock = time.perf_counter

KSS_TEXT = {1: '極度清醒', 2: '非常清醒', 3: '清醒', 4: '還算清醒', 5: '不清醒也不想睡',
            6: '有點想睡', 7: '想睡，但不費力就能保持清醒', 8: '想睡，要努力才能保持清醒', 9: '非常想睡，很難保持清醒'}
LEFT_EYE, RIGHT_EYE = (33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)


class Writer:
    """Line-buffered CSV writer, safe to call from several threads."""

    def __init__(self, path, header):
        self.f = open(path, 'w', newline='', encoding='utf-8', buffering=1)
        self.w = csv.writer(self.f)
        self.w.writerow(header)
        self.lock = threading.Lock()

    def row(self, *r):
        with self.lock:
            self.w.writerow(r)

    def rows(self, rs):
        with self.lock:
            self.w.writerows(rs)

    def close(self):
        with self.lock:
            self.f.close()


# ----------------------------------------------------------------------------- EEG
def replay_feeder(path, channels, fs_out, stop, q=None):
    """SEED-VIG file -> 250 Hz chunks in real time, as an LSL outlet (pylsl) or straight into a queue."""
    from fractions import Fraction
    from scipy.signal import resample_poly
    from vig.constants import ALL_CHANNELS
    from vig.prepare import read_raw
    data, fs = read_raw(path)
    data = data[:, [ALL_CHANNELS.index(c) for c in channels]]
    r = Fraction(int(fs_out), int(fs))
    data = resample_poly(data, r.numerator, r.denominator, axis=0)
    outlet = None
    if pylsl and q is None:
        info = pylsl.StreamInfo('SEEDVIG_replay', 'EEG', len(channels), fs_out, 'float32', 'seedvig-replay')
        outlet = pylsl.StreamOutlet(info)
    n = int(fs_out // 10)
    t0 = clock()
    for i in range(0, len(data), n):
        if stop.is_set():
            break
        while clock() < t0 + (i + n) / fs_out:
            time.sleep(0.005)
        chunk = data[i:i + n]
        if outlet is not None:
            outlet.push_chunk(chunk.tolist())
        else:
            ts = t0 + (i + np.arange(len(chunk))) / fs_out
            q.put((ts, chunk))


def eeg_reader(src_q, n_ch, stop, use_lsl):
    """Pull EEG (LSL inlet or the in-process queue) -> yields (timestamps, samples)."""
    if use_lsl:
        streams = pylsl.resolve_byprop('type', 'EEG', timeout=30)
        if not streams:
            raise SystemExit('no LSL stream of type EEG found')
        inlet = pylsl.StreamInlet(streams[0])
        fs = inlet.info().nominal_srate()
        yield fs
        while not stop.is_set():
            chunk, ts = inlet.pull_chunk(timeout=0.5)
            if chunk:
                corr = inlet.time_correction()
                yield np.asarray(ts) + corr, np.asarray(chunk)[:, :n_ch]
    else:
        yield None
        while not stop.is_set():
            try:
                yield src_q.get(timeout=0.5)
            except queue.Empty:
                continue


# ----------------------------------------------------------------------------- camera
def ear_of(lm, idx, w, h):
    p = np.array([[lm[i].x * w, lm[i].y * h] for i in idx])
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * np.linalg.norm(p[0] - p[3]) + 1e-9)


def camera_loop(src, out, stop, state):
    """Webcam -> EAR per frame (MediaPipe Face Mesh), or a simulated EAR ('sim': open with blinks)."""
    if src == 'sim':
        rng = np.random.default_rng(0)
        while not stop.is_set():
            closed = state.get('sim_closed', False) or rng.random() < 0.03
            ear = (0.08 if closed else 0.30) + rng.normal(0, 0.01)
            out.row(f'{clock():.4f}', f'{ear:.4f}', 1)
            state['last_ear'] = ear
            time.sleep(1 / 30)
        return
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(int(src))
    mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    while not stop.is_set():
        ok, frame = cap.read()
        t = clock()
        if not ok:
            out.row(f'{t:.4f}', '', 0)
            continue
        h, w = frame.shape[:2]
        res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            ear = (ear_of(lm, LEFT_EYE, w, h) + ear_of(lm, RIGHT_EYE, w, h)) / 2
            out.row(f'{t:.4f}', f'{ear:.4f}', 1)
            state['last_ear'] = ear
        else:
            out.row(f'{t:.4f}', '', 0)
    cap.release()


# ----------------------------------------------------------------------------- session
class Session:
    def __init__(self, a):
        self.a = a
        stamp = time.strftime('%Y%m%d-%H%M')
        self.dir = Path(a.out) / f'{a.subject}_{stamp}'
        self.dir.mkdir(parents=True, exist_ok=False)
        self.model = load_model(a.model)
        self.ch = self.model['channels']
        self.stop = threading.Event()
        self.state = {}
        self.W = dict(
            eeg=Writer(self.dir / 'eeg.csv', ['lsl_time'] + self.ch),
            cam=Writer(self.dir / 'camera.csv', ['lsl_time', 'ear', 'face']),
            kss=Writer(self.dir / 'kss.csv', ['prompt_time', 'response_time', 'kss']),
            pvt=Writer(self.dir / 'pvt.csv', ['block', 'stim_time', 'response_time', 'rt_ms', 'kind']),
            mk=Writer(self.dir / 'markers.csv', ['lsl_time', 'label', 'duration_s']),
            sc=Writer(self.dir / 'schedule.csv', ['lsl_time', 'event']),
            mon=Writer(self.dir / 'monitor.csv', ['t', 'lsl_time', 'raw', 'alarm_z', 'alarm_k', 'alarm_active',
                                                  'trigger', 'perclos_display', 'level']))
        self.eeg_n = 0
        self.mon_last = {}
        self.t_cal = None          # the live monitor starts with the 5-min calibration (after the camera calibration)
        self.cal = {}

    def event(self, name):
        self.W['sc'].row(f'{clock():.4f}', name)

    def start_threads(self):
        a = self.a
        use_lsl = a.eeg == 'lsl' or (a.eeg == 'replay' and pylsl is not None)
        q = None if use_lsl else queue.Queue()
        if a.eeg == 'replay':
            threading.Thread(target=replay_feeder, args=(a.file, self.ch, 250, self.stop, q), daemon=True).start()
        threading.Thread(target=self._eeg, args=(q, use_lsl), daemon=True).start()
        if a.camera != 'none':
            threading.Thread(target=camera_loop, args=(a.camera, self.W['cam'], self.stop, self.state),
                             daemon=True).start()

    def _eeg(self, q, use_lsl):
        gen = eeg_reader(q, len(self.ch), self.stop, use_lsl)
        fs = next(gen) or 250.0
        self.fs = fs
        mon = VigilanceMonitor(self.model, fs, alarm_mode=self.a.alarm_mode)
        self.monitor = mon
        for ts, x in gen:
            self.W['eeg'].rows([[f'{t:.4f}'] + [f'{v:.3f}' for v in row] for t, row in zip(ts, x)])
            self.eeg_n += len(x)
            if self.t_cal is None:
                continue
            keep = np.asarray(ts) >= self.t_cal
            if not keep.any():
                continue
            for r in mon.push(x[keep]):
                if r['phase'] == 'monitoring':
                    self.W['mon'].row(r['t'], f'{ts[-1]:.4f}', f'{r["raw"]:.5f}', f'{r["alarm_z"]:.3f}', r['alarm_k'],
                                      int(r['alarm_active']), int(r['trigger']), f'{r["perclos_display"]:.3f}',
                                      r['level'])
                    self.mon_last = r

    def write_meta(self):
        mp_ = Path(self.model['_dir']) / PILOT_MODELS.get(self.a.model, Path(self.a.model).name)
        meta = dict(subject=self.a.subject, date=time.strftime('%Y-%m-%d %H:%M'), eeg_source=self.a.eeg,
                    replay_file=str(self.a.file) if self.a.file else None, eeg_fs=getattr(self, 'fs', 250.0),
                    channels=self.ch, model=mp_.name, model_sha256=sha256(mp_) if mp_.exists() else None,
                    alarm_mode=self.a.alarm_mode, clock='pylsl.local_clock' if pylsl else 'time.perf_counter',
                    camera=self.a.camera, schedule=dict(minutes=self.a.minutes, kss_every_min=5, pvt_every_min=15,
                                                        pvt_min=3, calibration_min=5),
                    auto=self.a.auto, notes=self.a.notes)
        (self.dir / 'session.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding='utf-8')

    def close(self):
        self.stop.set()
        time.sleep(0.5)
        self.write_meta()
        for w in self.W.values():
            w.close()


# ----------------------------------------------------------------------------- GUI (subject + experimenter windows)
class App:
    def __init__(self, sess):
        self.s = sess
        a = sess.a
        self.root = tk.Tk()
        self.root.title('Pilot: experimenter')
        self.info = tk.Label(self.root, font=('Consolas', 11), justify='left', anchor='w')
        self.info.pack(padx=10, pady=10, fill='both')
        tk.Label(self.root, text='t talk  e eat  a electrodes  o other  d/f drowsy anchor start/end  q stop',
                 font=('Consolas', 9)).pack(padx=10, pady=4)
        self.root.bind('<Key>', self.exp_key)
        self.sub = tk.Toplevel(self.root)
        self.sub.title('Pilot')
        self.sub.geometry('900x600')
        self.msg = tk.Label(self.sub, font=('Microsoft JhengHei', 22), wraplength=820)
        self.msg.pack(expand=True)
        self.btns = tk.Frame(self.sub)
        self.btns.pack(pady=20)
        self.sub.bind('<Key>', self.sub_key)
        self.mode = None
        self.open_marks = {}
        self.t0 = None
        self.total = a.minutes * 60
        self.kss_times = [300] + list(range(600, int(self.total), 300))
        self.pvt_times = [300 + 15] + list(range(8 * 60 + 15 * 60 - 180, int(self.total) - 180, 15 * 60))
        self.pvt_block = -1
        self.busy_until = 0

    # ---- timeline
    def run(self):
        self.camera_calibration()
        self.root.mainloop()

    def camera_calibration(self):
        if self.s.a.camera == 'none':
            return self.begin()
        self.say('攝影機校正：請張開眼睛，看著螢幕 15 秒')
        self.s.event('camera_calib_open_start')
        self.s.state['sim_closed'] = False
        self.root.after(15000, self._cal_closed)

    def _cal_closed(self):
        self.say('請閉上眼睛 15 秒，聽到提示音再張開')
        self.s.event('camera_calib_closed_start')
        self.s.state['sim_closed'] = True
        self.root.after(15000, self._cal_done)

    def _cal_done(self):
        self.root.bell()
        self.s.state['sim_closed'] = False
        self.s.event('camera_calib_end')
        import pandas as pd
        cam = pd.read_csv(self.s.dir / 'camera.csv')
        sc = pd.read_csv(self.s.dir / 'schedule.csv').set_index('event').lsl_time
        o = cam[(cam.lsl_time >= sc['camera_calib_open_start'] + 3) & (cam.lsl_time < sc['camera_calib_closed_start'])]
        c = cam[(cam.lsl_time >= sc['camera_calib_closed_start'] + 3) & (cam.lsl_time < sc['camera_calib_end'])]
        cal = dict(ear_open=float(o.ear.median()), ear_closed=float(c.ear.median()),
                   face_open=float(o.face.mean()), face_closed=float(c.face.mean()))
        (self.s.dir / 'camera_calib.json').write_text(json.dumps(cal, indent=1), encoding='utf-8')
        self.s.cal = cal
        self.begin()

    def begin(self):
        self.t0 = clock()
        self.s.t_cal = self.t0
        self.s.event('calibration_start')
        self.say('校正期 5 分鐘：請保持清醒、眼睛張開、看著螢幕不要動')
        self.tick()

    def elapsed(self):
        return clock() - self.t0

    def tick(self):
        if self.s.stop.is_set():
            return
        t = self.elapsed()
        if t >= 300 and 'awake' not in self.open_marks:
            self.open_marks['awake'] = True
            self.s.event('anchor_awake_start')
        if t >= 480 and 'task' not in self.open_marks:
            self.open_marks['task'] = True
            self.s.event('anchor_awake_end')
            self.s.event('task_start')
            if self.mode is None:
                self.say(self.s.a.task_text)
        if self.mode is None and clock() >= self.busy_until:
            if self.kss_times and t >= self.kss_times[0]:
                self.kss_times.pop(0)
                self.kss()
            elif self.pvt_times and t >= self.pvt_times[0]:
                self.pvt_times.pop(0)
                self.pvt()
        if t >= self.total and self.mode is None:
            return self.finish()
        self.status()
        self.root.after(50, self.tick)

    def status(self):
        s, r = self.s, self.s.mon_last
        cal = s.cal
        txt = (f'{s.a.subject}  {self.elapsed() / 60:5.1f} / {self.total / 60:.0f} min   mode {self.mode or "task"}\n'
               f'EEG samples {s.eeg_n}  ({s.eeg_n / max(self.elapsed(), 1e-6):.0f} Hz)   last EAR {s.state.get("last_ear", float("nan")):.3f}'
               f'   camera calib {cal.get("ear_open", float("nan")):.3f} / {cal.get("ear_closed", float("nan")):.3f}\n'
               f'monitor (hidden from the subject): PERCLOS~{r.get("perclos_display", float("nan")):.2f} '
               f'alarm z {r.get("alarm_z", float("nan")):+.1f} / k {r.get("alarm_k", float("nan"))}'
               f'{"  ALARM" if r.get("trigger") else ""}\nopen markers: {", ".join(k for k in self.open_marks if len(k) == 1) or "-"}')
        self.info.config(text=txt)

    def say(self, text):
        self.msg.config(text=text)
        for w in self.btns.winfo_children():
            w.destroy()

    # ---- KSS
    def kss(self):
        self.mode = 'kss'
        self.kss_prompt = clock()
        self.say('你現在有多想睡？請選 1–9（數字鍵或按鈕）')
        for k_, txt in KSS_TEXT.items():
            tk.Button(self.btns, text=f'{k_}  {txt}', font=('Microsoft JhengHei', 12), width=34, anchor='w',
                      command=lambda k_=k_: self.kss_answer(k_)).pack(fill='x')
        self.kss_timeout = self.root.after(60000, lambda: self.kss_answer(None))
        if self.s.a.auto:
            self.root.after(1500, lambda: self.kss_answer(int(np.clip(round(3 + 4 * self.elapsed() / self.total), 1, 9))))

    def kss_answer(self, k_):
        if self.mode != 'kss':
            return
        self.root.after_cancel(self.kss_timeout)
        self.s.W['kss'].row(f'{self.kss_prompt:.4f}', f'{clock():.4f}' if k_ else '', k_ if k_ else '')
        self.mode = None
        self.say(self.s.a.task_text if self.elapsed() >= 480 else '請保持清醒、眼睛張開')

    # ---- PVT
    def pvt(self):
        self.mode = 'pvt'
        self.pvt_block += 1
        self.pvt_end = clock() + 180
        self.s.event('pvt_start')
        self.say('反應時間測驗 3 分鐘：看到數字出現就立刻按空白鍵')
        self.root.after(2000, self.pvt_next)

    def pvt_next(self):
        if clock() >= self.pvt_end:
            self.s.event('pvt_end')
            self.mode = None
            self.say(self.s.a.task_text if self.elapsed() >= 480 else '請保持清醒、眼睛張開')
            return
        self.stim = None
        self.say('+')
        self.root.after(int(random.uniform(2, 10) * 1000), self.pvt_stim)

    def pvt_stim(self):
        self.stim = clock()
        self.counter()
        self.pvt_timeout = self.root.after(10000, lambda: self.pvt_resp(miss=True))
        if self.s.a.auto:
            self.root.after(int(random.uniform(250, 600)), self.pvt_resp)

    def counter(self):
        if self.stim is not None and self.mode == 'pvt':
            self.msg.config(text=f'{(clock() - self.stim) * 1000:.0f}')
            self.counter_job = self.root.after(15, self.counter)

    def pvt_resp(self, miss=False):
        if self.mode != 'pvt':
            return
        now = clock()
        if self.stim is None:                       # false start
            self.s.W['pvt'].row(self.pvt_block, '', f'{now:.4f}', '', 'false_start')
            return
        self.root.after_cancel(self.pvt_timeout)
        rt = (now - self.stim) * 1000
        kind = 'miss' if miss else ('lapse' if rt > 500 else 'hit')
        self.s.W['pvt'].row(self.pvt_block, f'{self.stim:.4f}', '' if miss else f'{now:.4f}',
                            '' if miss else f'{rt:.1f}', kind)
        self.stim = None
        self.msg.config(text=f'{rt:.0f} ms' if not miss else '')
        self.root.after(1000, self.pvt_next)

    # ---- keys
    def sub_key(self, e):
        if self.mode == 'kss' and e.char in '123456789' and e.char:
            self.kss_answer(int(e.char))
        elif self.mode == 'pvt' and e.keysym == 'space':
            self.pvt_resp()

    def exp_key(self, e):
        labels = dict(t='talk', e='eat', a='electrodes', o='other')
        if e.char in labels:
            c = e.char
            if c in self.open_marks:                # second press ends the marker
                t0 = self.open_marks.pop(c)
                self.s.W['mk'].row(f'{t0:.4f}', labels[c], f'{clock() - t0:.1f}')
            else:
                self.open_marks[c] = clock()
                self.root.after(8000, lambda c=c: self._auto_close(c))
        elif e.char == 'd':
            self.s.W['mk'].row(f'{clock():.4f}', 'anchor_drowsy_start', 0)
        elif e.char == 'f':
            self.s.W['mk'].row(f'{clock():.4f}', 'anchor_drowsy_end', 0)
        elif e.char == 'q':
            self.finish()

    def _auto_close(self, c):
        labels = dict(t='talk', e='eat', a='electrodes', o='other')
        if c in self.open_marks and clock() - self.open_marks[c] >= 7.9:
            t0 = self.open_marks.pop(c)
            self.s.W['mk'].row(f'{t0:.4f}', labels[c], '8.0')

    def finish(self):
        if self.s.stop.is_set():
            return
        self.s.event('end')
        self.s.close()
        self.say('結束，謝謝！')
        print(f'session saved to {self.s.dir}')
        self.root.after(1500, self.root.destroy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--subject', required=True)
    ap.add_argument('--out', default=str(ROOT / 'data' / 'pilot'))
    ap.add_argument('--eeg', choices=['lsl', 'replay'], default='lsl')
    ap.add_argument('--file', help='SEED-VIG .mat for --eeg replay')
    ap.add_argument('--camera', default='0', help='webcam index, "sim" (simulated EAR) or "none"')
    ap.add_argument('--model', default='ridge8', help='live monitor model (' + ', '.join(PILOT_MODELS) + ')')
    ap.add_argument('--alarm-mode', choices=['fixed', 'feedback'], default='fixed')
    ap.add_argument('--minutes', type=float, default=85)
    ap.add_argument('--task-text', default='請專心做單調任務（例如模擬駕駛），保持坐姿')
    ap.add_argument('--auto', action='store_true', help='software test: answer KSS / PVT automatically')
    ap.add_argument('--notes', default='')
    a = ap.parse_args()
    if a.eeg == 'replay' and not a.file:
        sys.exit('--file is required for --eeg replay')
    if a.eeg == 'lsl' and pylsl is None:
        sys.exit('pylsl is not installed: pip install -r requirements-pilot.txt')
    if a.camera not in ('none', 'sim'):
        try:
            import cv2  # noqa: F401
            import mediapipe  # noqa: F401
        except ImportError:
            sys.exit('the webcam needs opencv-python and mediapipe: pip install -r requirements-pilot.txt '
                     '(or --camera sim / none)')
    s = Session(a)
    s.start_threads()
    s.write_meta()
    print(f'recording to {s.dir} (clock: {"LSL" if pylsl else "perf_counter, no pylsl"})')
    try:
        App(s).run()
    finally:
        if not s.stop.is_set():
            s.event('end')
            s.close()


if __name__ == '__main__':
    main()
