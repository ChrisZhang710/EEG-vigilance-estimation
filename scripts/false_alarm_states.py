"""
What was the driver's state at each false alarm? SEED-VIG, deployed relative alarm on real-time Ridge-8 (added 2026-12-22,
post hoc). Re-creates the triggers from the saved outputs and the operating points in p8_alarm_subjects.csv; seconds on a CPU.

    python scripts/false_alarm_states.py            (from the project root)

Writes runs/2026-12-22/false_alarm_states.csv (one row per false alarm) and prints the summary. "Chance": the share of
windows with PERCLOS >= 0.35 among the windows in which a false alarm could occur (after the calibration, outside the
episodes and their 64-s margins), averaged over the subjects with weights equal to their number of false alarms.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vig.alarms import TOL, alarm_triggers, true_events     # noqa: E402
from vig.constants import CALIB_WINDOWS                     # noqa: E402
from vig.p8 import _alarm_inputs                            # noqa: E402

RUNS, OUT = ROOT / 'runs' / '2026-11-23', ROOT / 'runs' / '2026-12-22'


def main():
    _, S = _alarm_inputs(RUNS, ['Ridge-8'])
    op = pd.read_csv(RUNS / 'p8_alarm_subjects.csv')
    op = op[op.system == 'Ridge-8, relative'].set_index('subject')
    rows, free = [], {}
    for s in S:
        q, y = s['subject'], np.asarray(s['y'], float)
        o = op.loc[q]
        trig, _ = alarm_triggers(s['raw']['Ridge-8'], 'rel', o.alpha, o.level, int(o.m))
        out = np.ones(len(y), bool)
        out[:CALIB_WINDOWS] = False
        for a, b in true_events(y, 'abs'):
            out[max(0, a - TOL):b + TOL] = False
        free.setdefault(q, []).append(y[out])
        rows += [dict(subject=int(q), session=s['session'], window=int(t), perclos=y[t],
                      perclos_calibration=y[:CALIB_WINDOWS].mean()) for t in trig if out[t]]
    D = pd.DataFrame(rows)
    assert len(D) == op.fa.sum(), (len(D), op.fa.sum())
    chance = {q: np.mean(np.concatenate(v) >= .35) for q, v in free.items()}
    D['subject_share_tired'] = D.subject.map(chance)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / 'false_alarm_states.csv', index=False)
    print(f'{len(D)} false alarms, {D.subject.nunique()} subjects')
    print(f'PERCLOS >= 0.35: {(D.perclos >= .35).sum()} ({(D.perclos >= .35).mean():.1%}); chance {D.subject_share_tired.mean():.1%}')
    print(f'PERCLOS 0.35-0.70: {((D.perclos >= .35) & (D.perclos < .7)).sum()}; >= 0.70: {(D.perclos >= .7).sum()}')
    print(f'median {D.perclos.median():.2f}; more than 0.2 above the calibration mean: '
          f'{(D.perclos > D.perclos_calibration + .2).sum()}')
    print(D.assign(tired=D.perclos >= .35).groupby('subject').agg(n=('tired', 'size'), tired=('tired', 'sum'),
                                                                  chance=('subject_share_tired', 'first')).round(2))


if __name__ == '__main__':
    main()
