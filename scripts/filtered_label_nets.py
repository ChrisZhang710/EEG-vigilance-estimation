"""Driving dataset: networks trained on the label without impossible reaction times (trials below 0.2 s), all 26 folds, no duplicated recording.  GPU; safe to stop and start again.

  python scripts/filtered_label_nets.py --label     # writes the label (needs runs/2026-12-28/jne/trials_drv.npz; no GPU)
  python scripts/filtered_label_nets.py --check     # a few minutes: label, every configuration for a moment, estimate of the total time
  python scripts/filtered_label_nets.py             # everything, in order of importance (finished folds are kept)

Settings, seeds, splits and selection are those of scripts/session_loss_nets.py; only the label changes.  The last, optional part trains EEG-Conformer again on the
main label in all folds (the runs of the paper kept 25 trainings from before the duplicated recording was removed).
-> runs/2026-12-30/nets_filtered/<run>/fold_<subject>.npz, runs/2026-12-30/nets_main/<run>/fold_<subject>.npz"""
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
import session_loss_nets as sl                                       # noqa: E402

BASE = ROOT / 'runs' / '2026-12-30'
LABEL, Original = BASE / 'filtered_label.npz', sl.Task
C, E, I = 'Conformer-ours8-reg', 'EEGNet-ours8-reg-incEA', 'ICNN-ours8-reg'
NEEDED = [('drv', C, 'wl', False, True), ('drv', E, 'ws', False, True), ('drv', I, 'ws', False, True), ('drv', C, 'se', False, True), ('drv', E, 'se', False, True), ('drv', I, 'se', False, True)]
MORE = [('drv', n, l, False, False) for l in ('ws', 'se') for n in ('VIGNet-ours8-reg', *sl.S3('GRU-ours8-reg'))]
MAIN = [('drv', C, l, False, False) for l in ('se', 'wl')]
QUEUE = [('nets_filtered', j) for j in NEEDED + MORE] + [('nets_main', j) for j in MAIN]


class Filtered(Original):
    def __init__(self, *a):
        super().__init__(*a)
        with np.load(LABEL) as z:
            assert np.array_equal(z['session'], self.sess) and np.array_equal(z['t'], np.asarray(self.m['t'])), 'the label belongs to another version of the data'
            y = z['y']
        self.y, self.valid = y, np.isfinite(y)


def write_label():
    from jne_checks import CENTRED, FASTEST, Data, rt_median
    D = Data('drv')
    y = np.log(rt_median(D, *CENTRED, FASTEST))
    BASE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(LABEL, y=y, session=D.sess, t=D.t)
    print(f'label: {np.isfinite(y).sum()} of {len(y)} windows, smallest reaction time {np.exp(np.nanmin(y)):.3f} s; {int((D.valid & ~np.isfinite(y)).sum())} windows of the main label are lost')


def use(part):
    sl.OUT, sl.Task = BASE / part, Filtered if part == 'nets_filtered' else Original


def left():
    r = []
    for part, j in QUEUE:
        use(part)
        if not (sl.folder(j) / 'done.json').exists():
            r.append((part, j))
    return r


def check():
    from vig.splits import outer_splits
    total = {True: 0.0, False: 0.0}
    for part, j in QUEUE:
        use(part)
        t0, T = time.time(), None
        T = sl.Task(*j[:4])
        load, (s, tr, te) = time.time() - t0, outer_splits(T.sub)[0]
        t = T.target(tr[T.valid[tr]])[0]
        T.train(t, tr[:512], te, 1, 1)                               # warm-up
        n, t1 = len(tr) // 4, time.time()
        q = T.train(t, tr[:n], te, 1, 1)
        sec = time.time() - t1
        assert np.isfinite(q).all() and q.std() > 0 and T.valid[tr].sum() > 0
        # one fold: four inner trainings on 3/4 of the subjects and one on all of them
        done = len(list(sl.folder(j).glob('fold_*.npz')))
        h = sec * 4 * (4 * .75 + 1) * T.epochs * (26 - done) / 3600
        total[j[4]] += h
        print(f'{part:14s} {sl.folder(j).name:36s} ok   about {h:.1f} h   ({T.epochs} epochs, {int(T.valid.sum())} windows, loading {load:.0f} s)', flush=True)
        del T
        sl.clean()
    print(f'CHECK PASSED.  Needed runs: about {total[True]:.0f} h.  Optional runs after them: about {total[False]:.0f} h.')


def main():
    if '--label' in sys.argv:
        return write_label()
    from vig.models import device
    if str(device()) == 'cpu' and '--cpu' not in sys.argv:
        sys.exit('No GPU found: start it with RUN_FILTERED.bat (it uses .venv, the CUDA build of PyTorch).')
    if sys.platform == 'win32':                                      # keep Windows awake while this process runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    if '--check' in sys.argv:
        return check()
    todo, t0, told = left(), time.time(), False
    for n, (part, j) in enumerate(todo):
        if not j[4] and not told:
            told = True
            bad = [sl.folder(q).name for p, q in left() if q[4]]
            use(part)
            sl.log('=' * 90)
            sl.log('ALL NEEDED RUNS ARE FINISHED. The rest is optional: you may close this window at any time.' if not bad else f'needed runs that failed: {bad}')
            sl.log('=' * 90)
        use(part)
        sl.log(f'=== {n + 1}/{len(todo)} {part}/{sl.folder(j).name}   ({(time.time() - t0) / 60:.0f} min so far)')
        for attempt in (1, 2):                                       # one broken run must not stop the queue; finished folds are kept
            try:
                sl.run(j)
                break
            except Exception as err:                                 # noqa: BLE001
                sl.log(f'!!! attempt {attempt} failed: {err!r}')
                with open(sl.OUT / 'errors.txt', 'a', encoding='utf-8') as f:
                    f.write(f'{sl.folder(j).name}\n{traceback.format_exc()}\n')
                sl.clean()
    r = [f'{p}/{q[1]}/{q[2]}' for p, q in left()]
    sl.log('FINISHED: all runs complete' if not r else f'FINISHED, not complete: {r}')


if __name__ == '__main__':
    main()
