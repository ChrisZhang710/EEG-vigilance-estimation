"""
Reruns after the alignment fix of 2026-12-22, plus the temporal baseline (GPU; resumes where it stopped).

    python scripts/rankfix_and_gru.py            (from the project root; --list shows what is left)

1. vig.data.ea_whitener now ignores the null directions of the alignment reference. The driving dataset (Cao 2019) is
   rank-deficient, so every network that uses Euclidean alignment there is rerun: EEGNet, EEG-Conformer and
   InterpretableCNN (8 and 30 electrodes, real time and offline, random-split check, incremental alignment) and the
   EEG-Conformer learning curve. The previous runs are moved to runs/2026-11-23/cao/_before_rankfix/ (and lc/...).
   SEED-VIG references have full rank: nothing is rerun there.
2. Causal GRU over the band-wise DE of the last 38 windows (vig.fatigue_nets.CausalGRU): real-time regression on
   SEED-VIG (3 seeds) and on Cao 2019 (3 seeds).
"""
import argparse
import datetime as dt
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'runs' / '2026-11-23'
MARK = 'rankfix.txt'


def log(s):
    print(f'[{dt.datetime.now():%m-%d %H:%M}] {s}', flush=True)


def jobs():
    """(name, root folder, archive?, runner)"""
    from vig.cao_bench import CaoExp, experiments
    from vig.cao_bench import run as cao_run
    from vig.experiment import Exp
    from vig.experiment import run as seed_run
    from vig.lcurve import DRAWS, NFULL, NS, _cao_exp
    cao, lc = OUT / 'cao', OUT / 'lc' / 'cao'
    J = []

    def gru_cao(k):
        return CaoExp('realtime__GRU-ours8-reg' + (f'-s{k + 1}' if k else ''), 'gru', 'reg', 'ours8', 'realtime',
                      'p10_temporal', extra={'context': 38, 'seed_offset': k})

    def gru_seed(k):
        return Exp(name='realtime__GRU-8-reg' + (f'-s{k + 1}' if k else ''), model='gru', task='reg', channels='greedy8',
                   mode='realtime', extra={'context': 38, 'seed_offset': k})
    ea = [e for e in experiments() if e.model in ('eegnet', 'conformer', 'icnn') and e.extra.get('raw_norm', 'ea') != 'zscore']
    rt8 = [e for e in ea if e.montage == 'ours8' and e.mode == 'realtime']
    rt8.sort(key=lambda e: e.task != 'reg')                                    # main text first: real-time regression
    J += [(e, cao, True, cao_run) for e in rt8]
    J += [(gru_seed(k), OUT, False, seed_run) for k in range(3)] + [(gru_cao(k), cao, False, cao_run) for k in range(3)]
    J += [(_cao_exp('Conformer-8', n, d), lc, True, cao_run) for d in range(DRAWS) for n in NS['cao'] if n != NFULL['cao']]
    J += [(e, cao, True, cao_run) for e in ea if e.montage == 'ours8' and e.mode == 'offline']
    J += [(e, cao, True, cao_run) for e in ea if e.montage == 'all30']
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--only', default=None, help='comma list of substrings of run names')
    a = ap.parse_args()
    from vig.data import ea_whitener  # noqa: F401  (stops here if the fix is missing)
    from vig.models import device
    J = jobs()
    if a.only:
        J = [j for j in J if any(k in j[0].name for k in a.only.split(','))]
    todo = [j for j in J if not ((j[1] / j[0].name / MARK).exists() and (j[1] / j[0].name / 'predictions.npz').exists())]
    log(f'{len(J) - len(todo)} of {len(J)} runs finished, {len(todo)} left; device {device()}')
    if a.list:
        for j in todo:
            print('  ', j[1].relative_to(OUT), j[0].name)
        return
    if str(device()) == 'cpu':
        sys.exit('No GPU found: start it from .venv (CUDA build of PyTorch).')
    if sys.platform == 'win32':                                      # keep Windows awake while this process runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    for i, (e, root, archive, runner) in enumerate(todo):
        d = root / e.name
        if archive and d.exists() and not (d / MARK).exists():       # old run: keep it, out of the way
            old = root / '_before_rankfix' / e.name
            old.parent.mkdir(exist_ok=True)
            if old.exists():
                sys.exit(f'{old} exists already: check by hand')
            d.rename(old)
        d.mkdir(parents=True, exist_ok=True)
        (d / MARK).write_text('run with vig.data.ea_whitener (2026-12-22)\n')
        t0 = time.time()
        log(f'=== {i + 1}/{len(todo)} {e.name}')
        for attempt in (1, 2):                       # one broken run must not stop the queue; finished folds are kept
            try:
                if runner.__module__ == 'vig.cao_bench':
                    runner(e, root, None, log)
                else:
                    runner(e, root, log=log)
                log(f'=== {e.name} done in {(time.time() - t0) / 60:.1f} min')
                break
            except Exception as err:                 # noqa: BLE001
                log(f'!!! {e.name} attempt {attempt} failed: {err!r}')
                with open(OUT / 'rankfix_errors.log', 'a', encoding='utf-8') as fh:
                    fh.write(f'[{dt.datetime.now():%m-%d %H:%M}] {e.name} attempt {attempt}\n{traceback.format_exc()}\n')
                import gc
                import torch
                gc.collect()
                torch.cuda.empty_cache()
                if isinstance(err, FloatingPointError):
                    break                            # numerical guard: the same again on a second try
    left = [j[0].name for j in todo if not (j[1] / j[0].name / 'predictions.npz').exists()]
    log(f'FINISHED, {len(todo) - len(left)} of {len(todo)} runs complete' + (f'; NOT complete: {left}' if left else ''))


if __name__ == '__main__':
    main()
