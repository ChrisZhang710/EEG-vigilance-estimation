"""
Fairness check of the fine-tuned foundation models (GPU; resumes where it stopped; finished runs are skipped).

    python scripts/fm_calibrated.py             (from the project root; --list shows what is left, --analyse only reports)

Question of three reviews (2026-12-28): did CBraMod and LaBraM lose because fine-tuning on 20 subjects over-fits, or because they
were the only models without the per-user calibration, and because CBraMod got the electrodes in the order of their selection?
Here both receive the causal z-score per electrode with the first 5 min of the session, as every other model, rescaled by one
constant to the amplitude of the pre-training (vig/experiment.py FM_SD), and the electrodes in spatial order (front to back, left to
right). Everything else is unchanged: SEED-VIG, real-time regression, eight electrodes, nested leave-one-subject-out, the seeds of
the original runs.
  CBraMod   fine-tuned as in main-text Table 4 (3 seeds)
  LaBraM    its authors' recipe, the stronger of its two settings (3 seeds)
Fixed before running: reported whatever the outcome; tests against Ridge-8 and against the original runs with the same seeds
(paired Wilcoxon on the per-subject means over seeds, Holm over the two networks), r and CCC after the same output correction.
-> runs/2026-11-23/realtime__<name>/ and runs/2026-12-28/fm_calibrated.json
"""
import argparse
import datetime as dt
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'runs' / '2026-11-23'
SPATIAL8 = ['T7', 'TP7', 'TP8', 'P2', 'POZ', 'PO4', 'OZ', 'O2']
SUF = ('', '-s2', '-s3')
NETS = {'CBraMod': ('CBraMod-8-reg', 'CBraMod-8-reg-calib', {}),
        'LaBraM': ('LaBraM-8-reg-recipe', 'LaBraM-8-reg-recipe-calib', None)}     # None: settings of the original run


def log(s):
    print(f'[{dt.datetime.now():%m-%d %H:%M}] {s}', flush=True)


def jobs():
    from vig.experiment import Exp
    J = []
    for net, (orig, new, _) in NETS.items():
        old = json.loads((OUT / f'realtime__{orig}' / 'exp.json').read_text())['exp']
        for k, s in enumerate(SUF):
            extra = {**(old.get('extra') or {}), 'fm_calib': True}
            if k:
                extra['seed_offset'] = k
            J.append(Exp(name=f'realtime__{new}{s}', model=old['model'], task='reg', channels=list(SPATIAL8), mode='realtime',
                         extra=extra, note='per-user calibration, spatial electrode order'))
    return J


def analyse():
    from vig.data import load_meta
    from vig.constants import CALIB_WINDOWS
    from vig.metrics import bootstrap_ci, ccc, holm, paired_wilcoxon, pearson
    m = load_meta()
    y, sub, mask = m['perclos'], m['subject'], m['t'] >= CALIB_WINDOWS
    S = np.unique(sub)

    def score(name):
        """per subject: r, CCC, CCC after the same output correction, RMSE"""
        o, R = np.load(OUT / f'realtime__{name}' / 'predictions.npz')['out'].astype(float), []
        for s in S:
            i, j = mask & (sub == s), mask & (sub != s)
            z = y[j].mean() + y[j].std() / o[j].std() * (o[i] - o[j].mean())
            R.append((pearson(o[i], y[i]), ccc(o[i], y[i]), ccc(z, y[i]), np.sqrt(np.mean((o[i] - y[i]) ** 2))))
        return np.array(R)
    ref, res = score('Ridge-8'), {}
    for net, (orig, new, _) in NETS.items():
        if not all((OUT / f'realtime__{new}{s}' / 'predictions.npz').exists() for s in SUF):
            log(f'{net}: runs missing, not analysed')
            continue
        a = np.array([score(new + s) for s in SUF])
        b = np.array([score(orig + s) for s in SUF])
        d, e = a.mean(0) - ref, a.mean(0) - b.mean(0)
        res[net] = dict(r_seeds=a.mean(1)[:, 0].tolist(),
                        **{k: dict(calibrated=a[..., i].mean(), original=b[..., i].mean(), ridge=ref[:, i].mean(),
                                   minus_ridge=d[:, i].mean(), ci_ridge=bootstrap_ci(d[:, i], 10000),
                                   p_ridge=paired_wilcoxon(a.mean(0)[:, i], ref[:, i]),
                                   minus_original=e[:, i].mean(), ci_original=bootstrap_ci(e[:, i], 10000),
                                   p_original=paired_wilcoxon(a.mean(0)[:, i], b.mean(0)[:, i]))
                           for i, k in enumerate(('r', 'ccc', 'ccc_post', 'rmse'))})
    for k in ('r', 'ccc', 'ccc_post', 'rmse'):
        for q in ('p_ridge', 'p_original'):
            for n, p in zip(res, holm([res[n][k][q] for n in res]) if res else []):
                res[n][k][q + '_holm'] = float(p)
    f = ROOT / 'runs' / '2026-12-28' / 'fm_calibrated.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    for n, x in res.items():
        log(f"{n}: r {x['r']['calibrated']:.3f} (original {x['r']['original']:.3f}, ridge {x['r']['ridge']:.3f}; Holm p vs ridge "
            f"{x['r']['p_ridge_holm']:.3g}, vs original {x['r']['p_original_holm']:.3g}); CCC_post {x['ccc_post']['calibrated']:.3f}")
    log(f'-> {f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    a = ap.parse_args()
    J = jobs()
    left = [e for e in J if not (OUT / e.name / 'predictions.npz').exists()]
    log(f'{len(J) - len(left)} of {len(J)} runs finished')
    if a.list:
        for e in left:
            print('  ', e.name, e.extra)
        return
    if not a.analyse and left:
        import torch
        if not torch.cuda.is_available():
            sys.exit('No GPU found: stopped.')
        from vig.experiment import run
        bad = 0
        for i, e in enumerate(left):
            t0 = time.time()
            log(f'=== {i + 1}/{len(left)} {e.name}')
            try:
                run(e, OUT, log=log)
                log(f'=== done {e.name} ({(time.time() - t0) / 60:.0f} min)')
            except Exception:                                    # keep going; a second start repeats only what failed
                bad += 1
                traceback.print_exc()
        if bad:
            log(f'{bad} runs FAILED, see above; start again to repeat them')
    analyse()


if __name__ == '__main__':
    main()
