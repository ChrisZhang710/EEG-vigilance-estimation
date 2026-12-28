"""Scores of our models averaged over the 23 SEED-VIG sessions, the convention of the published cross-subject results
(there every session counts as a subject), next to our own average over the 21 subjects; and, for every EEG model, whether it
recovers the level of a user (Spearman correlation of the per-subject means of output and PERCLOS).  CPU, seconds.

  python scripts/published_comparison.py      # -> runs/2026-12-28/published_comparison.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scipy.stats import spearmanr                                                      # noqa: E402

from vig.data import load_meta                                                         # noqa: E402
from vig.metrics import ccc, paired_wilcoxon, pearson                                  # noqa: E402

RUNS = ROOT / 'runs' / '2026-11-23'
MODELS = ['offline__Ridge-8', 'offline__Ridge-17', 'offline__VIGNet-8-reg', 'realtime__Ridge-8', 'realtime__Ridge-8-EOG', 'realtime__VIGNet-8-reg',
          'realtime__CBraModLP-17-reg', 'realtime__LaBraM-8-reg-recipe', 'realtime__EmoCaps-8-reg']


LEVEL = ['Ridge-8', 'Ridge-8-selRMSE', 'Ridge-8-selCCC', 'Ridge-17', 'Index-8', 'EEGNet-8-reg', 'EEGNet-8-reg-incEA', 'Shallow-8-reg', 'Conformer-8-reg', 'CBraMod-8-reg',
         'LaBraM-8-reg', 'LaBraM-8-reg-recipe', 'CBraModLP-8-reg', 'VIGNet-8-reg', 'VIGNet-8-reg-s2', 'VIGNet-8-reg-s3', 'ICNN-8-reg', 'EmoCaps-8-reg', 'GRU-8-reg',
         'EEGNet-17-reg', 'Shallow-17-reg', 'Conformer-17-reg', 'CBraMod-17-reg', 'LaBraM-17-reg', 'CBraModLP-17-reg', 'Ridge-EOG']


def main():
    m = load_meta()
    y, sub, sess, mask = m['perclos'].astype(float), m['subject'], m['session'], m['t'] >= 38
    R, per = {}, {}
    for name in MODELS:
        o = np.load(RUNS / name / 'predictions.npz')['out'].astype(float)
        q = {}
        for key, g in (('session', sess), ('subject', sub)):
            v = []
            for s in np.unique(g):
                i, j = mask & (g == s), mask & (sub != sub[g == s][0])
                z = y[j].mean() + y[j].std() / o[j].std() * (o[i] - o[j].mean())        # CCC after the same output correction
                v.append((pearson(o[i], y[i]), np.sqrt(np.mean((o[i] - y[i]) ** 2)), ccc(o[i], y[i]), ccc(z, y[i])))
            v = np.array(v)
            q[key] = {k: [float(v[:, c].mean()), float(v[:, c].std(ddof=1))] for c, k in enumerate(('r', 'rmse', 'ccc', 'ccc_post'))}
        per[name], R[name] = v, q
    ref = per['realtime__Ridge-8']
    for name in MODELS:
        if name.startswith('realtime') and name != 'realtime__Ridge-8':
            R[name]['p_vs_ridge_unadjusted'] = {k: paired_wilcoxon(per[name][:, c], ref[:, c]) for c, k in enumerate(('r', 'rmse', 'ccc', 'ccc_post'))}
    S = np.unique(sub)
    ty, R['level_rho_realtime'] = [y[mask & (sub == s)].mean() for s in S], {}
    for name in LEVEL:
        o = np.load(RUNS / f'realtime__{name}' / 'predictions.npz')['out'].astype(float)
        R['level_rho_realtime'][name] = [float(v) for v in spearmanr([o[mask & (sub == s)].mean() for s in S], ty)]
    out = ROOT / 'runs' / '2026-12-28' / 'published_comparison.json'
    out.write_text(json.dumps(R, indent=1))
    print('level', {k: (round(r, 2), round(p, 3)) for k, (r, p) in R['level_rho_realtime'].items()})
    for k, v in R.items():
        if 'session' in v:
            print(k, {g: {m: tuple(np.round(x, 3)) for m, x in v[g].items()} for g in ('session', 'subject')})


if __name__ == '__main__':
    main()
