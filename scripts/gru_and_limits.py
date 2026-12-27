"""
Two post hoc comparisons (added 2026-12-27; saved predictions only, seconds on a CPU):
  1. causal GRU over the band-wise DE of the last 38 windows (3 seeds) against the ridge model, both datasets, before and after
     the same output correction (pooled mean / SD of the other subjects, as in vig.p8.symmetric_vm); seeds are averaged per
     subject, unadjusted Wilcoxon p;
  2. outputs limited to the possible PERCLOS range 0-1 (SEED-VIG): RMSE and CCC of the ridge with variance matching.

    python scripts/gru_and_limits.py            (from the project root)  -> runs/2026-12-27/gru_and_limits.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vig.cao_data import load_meta as cao_meta              # noqa: E402
from vig.data import load_meta                              # noqa: E402
from vig.metrics import ccc, pearson                        # noqa: E402

R = ROOT / 'runs' / '2026-11-23'
M = ('r', 'ccc', 'rmse', 'sd_ratio')


def load(f, meta):
    z = np.load(f / 'predictions.npz')
    y = meta['perclos'].astype(float)
    return z['out'].astype(float).ravel(), y, (z['mask'] if 'mask' in z.files else meta['t'] >= 38) & np.isfinite(y)


def correct(o, y, s, m):
    out = o.copy()
    for q in np.unique(s[m]):
        k = m & (s != q)
        out[s == q] = y[k].mean() + y[k].std() / o[k].std() * (o[s == q] - o[k].mean())
    return out


def score(o, y, s, m):
    return np.array([[pearson(o[i], y[i]), ccc(o[i], y[i]), np.sqrt(np.mean((o[i] - y[i]) ** 2)), o[i].std() / y[i].std()]
                     for i in (m & (s == q) for q in np.unique(s[m]))])


def compare(a, b, rng):
    d = a - b
    out = {}
    for j, k in enumerate(M):
        bs = d[rng.integers(0, len(d), (10000, len(d))), j].mean(1)
        out[k] = dict(model=a[:, j].mean(), ridge=b[:, j].mean(), diff=d[:, j].mean(), lo=np.quantile(bs, .025),
                      hi=np.quantile(bs, .975), p=wilcoxon(d[:, j]).pvalue, n_higher=int((d[:, j] > 0).sum()), n=len(d))
    return out


def main():
    rng = np.random.default_rng(0)
    res = {}
    for ds, meta, d, gru, ridge in (('seedvig', load_meta(), R, 'GRU-8-reg', 'Ridge-8'),
                                    ('cao2019', cao_meta(), R / 'cao', 'GRU-ours8-reg', 'Ridge-ours8')):
        s = meta['subject']
        base = load(d / f'realtime__{ridge}', meta)
        seeds = [load(d / f'realtime__{gru}{x}', meta) for x in ('', '-s2', '-s3')]
        G = [score(o, y, s, m) for o, y, m in seeds]
        GC = [score(correct(o, y, s, m), y, s, m) for o, y, m in seeds]
        res[ds] = dict(seeds_r=[float(g[:, 0].mean()) for g in G], raw=compare(np.mean(G, 0), score(*base[:2], s, base[2]), rng),
                       corrected=compare(np.mean(GC, 0), score(correct(base[0], base[1], s, base[2]), base[1], s, base[2]), rng))
    meta = load_meta()
    s = meta['subject']
    lim = {}
    ref = {}
    for n in ('Ridge-8', 'Ridge-8-VM', 'Ridge-8-VMn', 'Index-8', 'VIGNet-8-reg'):
        o, y, m = load(R / f'realtime__{n}', meta)
        a, b = score(o, y, s, m), score(np.clip(o, 0, 1), y, s, m)
        ref[n] = b
        lim[n] = dict(outside=float(np.mean((o[m] < 0) | (o[m] > 1))), max=float(o[m].max()), rmse=a[:, 2].mean(),
                      rmse_limited=b[:, 2].mean(), ccc=a[:, 1].mean(), ccc_limited=b[:, 1].mean(), r_limited=b[:, 0].mean(),
                      p_rmse=wilcoxon(a[:, 2] - b[:, 2]).pvalue if np.any(a[:, 2] != b[:, 2]) else 1.0)
    for n in ('Ridge-8-VM', 'Ridge-8-VMn'):
        for j, k in ((1, 'ccc'), (2, 'rmse')):
            lim[n][f'p_{k}_vs_index_limited'] = wilcoxon(ref[n][:, j] - ref['Index-8'][:, j]).pvalue
            lim[n][f'p_{k}_vs_ridge_limited'] = wilcoxon(ref[n][:, j] - ref['Ridge-8'][:, j]).pvalue
    res['limited_to_0_1'] = lim
    dst = ROOT / 'runs' / '2026-12-27'
    dst.mkdir(parents=True, exist_ok=True)
    (dst / 'gru_and_limits.json').write_text(json.dumps(res, indent=1, default=float))
    for ds in ('seedvig', 'cao2019'):
        print(ds, 'seeds', np.round(res[ds]['seeds_r'], 3))
        for w in ('raw', 'corrected'):
            for k, v in res[ds][w].items():
                print('  ', w, k, {a: (round(float(b), 4)) for a, b in v.items()})
    for n, v in lim.items():
        print(n, {a: round(float(b), 4) for a, b in v.items()})


if __name__ == '__main__':
    main()
