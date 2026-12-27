"""
Driving dataset (Cao 2019): distribution of the reaction-time label, effect of limiting it, and what the scale correction does
person by person (added 2026-12-22, post hoc). Reads saved predictions only; seconds on a CPU.

    python scripts/driving_label_checks.py            (from the project root)

Writes runs/2026-12-22/driving_label_checks.json. "Limited": local RT clipped to 0.2-10 s for scoring only (no retraining).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vig.cao_data import load_meta                          # noqa: E402
from vig.metrics import ccc, pearson                        # noqa: E402

CAO = ROOT / 'runs' / '2026-11-23' / 'cao'
RUNS = ['Ridge-ours8', 'Ridge-ours8-VM', 'Ridge-ours8-VMn', 'Index-ours8', 'VIGNet-ours8-reg', 'Probe-ours8-reg',
        'EEGNet-ours8-reg', 'Conformer-ours8-reg', 'ICNN-ours8-reg', 'GRU-ours8-reg']


def main():
    meta = load_meta()
    y, s, t = meta['perclos'].astype(float), meta['subject'], meta['t']
    ok = np.isfinite(y)
    rt = np.exp(y)
    q = np.nanquantile(rt, [0, .01, .5, .99, 1])
    out = dict(label=dict(zip(['min', 'p1', 'median', 'p99', 'max'], q.tolist())), share_without_trial=float(np.mean(~ok)),
               share_below_0p2=float(np.mean(rt[ok] < .2)), share_above_10=float(np.mean(rt[ok] > 10)), runs={})
    yl = np.log(np.clip(rt, .2, 10))
    for n in RUNS:
        f = CAO / f'realtime__{n}' / 'predictions.npz'
        if not f.exists():
            continue
        z = np.load(f)
        o, m = z['out'].astype(float).ravel(), z['mask'] & ok
        P = [m & (s == u) for u in np.unique(s[m])]
        r = {}
        for lab, yy in (('as_used', y), ('limited', yl)):
            ratio = np.array([o[i].std() / yy[i].std() for i in P])
            r[lab] = dict(r=float(np.mean([pearson(o[i], yy[i]) for i in P])), ccc=float(np.mean([ccc(o[i], yy[i]) for i in P])),
                          rmse=float(np.mean([np.sqrt(np.mean((o[i] - yy[i]) ** 2)) for i in P])),
                          sd_ratio_mean=float(ratio.mean()), sd_ratio_median=float(np.median(ratio)), n_above_1=int((ratio > 1).sum()),
                          n=len(P))
        out['runs'][n] = r
    sd = np.array([y[ok & (t >= 38) & (s == u)].std() for u in np.unique(s)])
    out['within_person_sd'] = dict(min=float(sd.min()), median=float(np.median(sd)), max=float(sd.max()))
    dst = ROOT / 'runs' / '2026-12-22'
    dst.mkdir(parents=True, exist_ok=True)
    (dst / 'driving_label_checks.json').write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != 'runs'})
    for n, r in out['runs'].items():
        print(f'{n:22s}', {k: {a: round(b, 3) for a, b in v.items()} for k, v in r.items()})


if __name__ == '__main__':
    main()
