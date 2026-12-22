"""
Normalisation ablation with lambda / EMA chosen by CCC or RMSE instead of r (added 2026-12-22, post hoc).

With r as the criterion the population-normalised ridge takes lambda = 1e7 (the edge of the grid) in 20 of 21 folds, so
its output is almost constant and cannot show whether the between-subject level is recoverable. This script repeats
the ablation with scale-sensitive criteria. CPU only, about 1-2 min.

    python scripts/level_ablation.py            (from the project root)

Writes runs/2026-12-22/level_ablation.csv and report/generated/tab_level_lambda.tex.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vig.constants import CALIB_WINDOWS                     # noqa: E402
from vig.data import load_meta                              # noqa: E402
from vig.experiment import Exp, run                         # noqa: E402

CELLS = [('LDS (offline)', 'whole session', 'offline', 'full'),
         ('LDS (offline)', r'first 5\,min', 'offline', 'calib'),
         ('per window, causal', 'whole session', 'realtime', 'full'),
         ('per window, causal', r'first 5\,min', 'realtime', 'calib'),
         ('LDS (offline)', 'training population', 'offline', 'pop'),
         ('per window, causal', 'training population', 'realtime', 'pop')]


def scores(out):
    m = load_meta()
    y, s, keep = m['perclos'], m['subject'], m['t'] >= CALIB_WINDOWS
    rows = []
    for q in np.unique(s):
        i = (s == q) & keep
        p, t = out[i], y[i]
        ccc = 2 * np.cov(p, t, bias=True)[0, 1] / (p.var() + t.var() + (p.mean() - t.mean()) ** 2)
        rows.append((np.corrcoef(p, t)[0, 1], ccc, np.sqrt(((p - t) ** 2).mean()), p.std() / t.std(), p.mean(), t.mean()))
    return np.array(rows)


def main():
    od = ROOT / 'runs' / '2026-12-22' / 'level_ablation'
    od.mkdir(parents=True, exist_ok=True)
    rows = []
    for crit in ('r', 'ccc', 'rmse'):
        for feat, norm, mode, key in CELLS:
            name = f'{mode}__{key}__{crit}'
            R = scores(run(Exp(name=name, model='linear', task='reg', mode=mode, norm=key, select=crit), od,
                           log=lambda *a: None))
            lam = [f['hp']['alpha'] for f in json.loads((od / name / 'exp.json').read_text())['folds'].values()]
            rho, p = stats.spearmanr(R[:, 4], R[:, 5])
            rows.append(dict(criterion=crit, features=feat, normalisation=norm, r=R[:, 0].mean(), ccc=R[:, 1].mean(),
                             rmse=R[:, 2].mean(), sdratio=R[:, 3].mean(), sd_means=R[:, 4].std(), level_rho=rho,
                             level_p=p, lambda_median=np.median(lam), lambda_max=max(lam), n_at_max=sum(v == 1e7 for v in lam)))
            print(rows[-1], flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(od.parent / 'level_ablation.csv', index=False)
    L = [r'\begin{tabular}{llcccccc}', r'\toprule',
         r'Features & Normalisation & $r$ & CCC & RMSE & $\sigma_{\hat y}/\sigma_y$ & SD of subject means & level $\rho$ ($p$) \\']
    for crit, lab in (('ccc', 'CCC'), ('rmse', 'RMSE')):
        L += [r'\midrule', rf'\multicolumn{{8}}{{l}}{{\textit{{$\lambda$ and smoothing chosen by {lab}}}}} \\']
        for _, q in D[D.criterion == crit].iterrows():
            lev = '--' if q.normalisation == 'whole session' else f'${q.level_rho:.2f}$ ({q.level_p:.2f})'
            L.append(f'{q.features} & {q.normalisation} & {q.r:.3f} & {q.ccc:.3f} & {q.rmse:.3f} & {q.sdratio:.2f} & '
                     f'{q.sd_means:.3f} & {lev} \\\\')
    L += [r'\bottomrule', r'\end{tabular}', '']
    (ROOT / 'report' / 'generated' / 'tab_level_lambda.tex').write_text('\n'.join(L), encoding='utf-8')


if __name__ == '__main__':
    main()
