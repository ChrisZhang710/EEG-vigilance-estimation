"""
P1-5b: label-free drift handling (python run_all.py anchors; runs after vig.anchors).

Runs of the `drift` block in configs/experiments.yaml: real-time Ridge-8 + variance matching whose DE
normalisation keeps updating after the 5-min calibration (vig.data.zscore_sessions):
  run:<tau>    feature mean follows a causal EMA with time constant tau windows (75 = 10 min)
  runsd:<tau>  mean and SD follow causal EMAs
  block:<n>    every n windows the mean is re-estimated from the last n windows
Every model is retrained with the same normalisation on its 20 training subjects (inner CV as usual).
Scored, like the anchors, on the second half of every session (t >= 442), against the main system
(Ridge-8 + VM, calibration-only normalisation). Wilcoxon over subjects, Holm across variants per metric.
"""
import numpy as np
import pandas as pd

from .anchors import EVAL_START
from .data import to_class
from .metrics import holm, paired_wilcoxon, per_subject

METRICS = ['r', 'ccc', 'rmse', 'sdratio', 'macroF1', 'balAcc']
LABEL = {'Ridge-8-VM': 'calibration only (main)', 'Ridge-8-VM-run75': 'running mean, tau 10 min',
         'Ridge-8-VM-run150': 'running mean, tau 20 min', 'Ridge-8-VM-run225': 'running mean, tau 30 min',
         'Ridge-8-VM-run450': 'running mean, tau 60 min', 'Ridge-8-VM-runsd225': 'running mean + SD, tau 30 min',
         'Ridge-8-VM-block75': 'block re-estimate every 10 min', 'Ridge-8-VM-block225': 'block re-estimate every 30 min'}


def drift_report(runs, meta, out_dir):
    names = [n for n in LABEL if ('realtime', n) in runs]
    if len(names) < 2:
        return None
    mask = meta['t'] >= EVAL_START
    rows = []
    for n in names:
        out = runs[('realtime', n)]
        for s, v in per_subject(to_class(out), meta['label'], meta['subject'], mask, out, meta['perclos']).items():
            rows.append(dict(model=n, variant=LABEL[n], subject=s, **v))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'drift.csv', index=False)
    ref = df[df.model == 'Ridge-8-VM'].set_index('subject')
    T = []
    for m in ('ccc', 'rmse', 'balAcc', 'r'):
        block = []
        for n in names[1:]:
            b = df[df.model == n].set_index('subject')
            k = ref.index.intersection(b.index)
            block.append(dict(model=n, variant=LABEL[n], metric=m, mean_ref=ref.loc[k, m].mean(),
                              mean=b.loc[k, m].mean(), p=paired_wilcoxon(ref.loc[k, m].values, b.loc[k, m].values)))
        for r, ph in zip(block, holm([r['p'] for r in block])):
            r['p_holm'] = ph
        T += block
    T = pd.DataFrame(T)
    T.to_csv(out_dir / 'drift_tests.csv', index=False)
    g = df.groupby(['model', 'variant'], sort=False)[METRICS].mean()
    L = [f'# Label-free drift handling (P1-5b), {out_dir.name}', '',
         'Real-time Ridge-8 + variance matching; the DE baseline keeps updating after the calibration. '
         'Second half of every session (t >= 442); mean over 21 subjects.', '',
         '| variant | ' + ' | '.join(METRICS) + ' |', '|---|' + '---|' * len(METRICS)]
    for (n, v), r in g.iterrows():
        L.append(f'| {v} | ' + ' | '.join(f'{r[c]:.3f}' for c in METRICS) + ' |')
    L += ['', '## Tests vs. calibration-only (Wilcoxon, Holm across variants per metric)', '',
          '| variant | metric | main | variant | p | p (Holm) |', '|---|---|---|---|---|---|']
    L += [f'| {r.variant} | {r.metric} | {r.mean_ref:.3f} | {r["mean"]:.3f} | {r.p:.2g} | {r.p_holm:.2g} |'
          for _, r in T.iterrows()]
    (out_dir / 'drift.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'drift -> {out_dir / "drift.md"}')
    return df, T
