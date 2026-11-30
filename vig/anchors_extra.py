"""
P1-5b: more realistic anchors (python run_all.py anchors; runs after vig.anchors).

Same zones as vig/anchors.py: anchors only from 38 <= t < 442, every condition scored on t >= 442.
Variants (each for the bases Ridge-8 and Ridge-8 + variance matching):
  width     anchor label = mean PERCLOS over w windows centred on the anchor (and the model output is
            averaged over the same windows): w = 1 (8 s, as in P1-5), 15 (2 min), 38 (5 min).
            For the alert+tired pair the centres are the minimum / maximum of the w-window mean.
  KSS-like  2-min-averaged PERCLOS + N(0, 0.1^2), clipped, then quantised to L levels (L = 5 or 9):
            a coarse, noisy subjective scale. 20 draws.
  timing    2 anchors / the pair taken only from the EARLY (38-239) or the LATE (240-441) part of the zone.
  VM+offset the variance-matched output with the anchors used for the offset only (scale kept from VM),
            to avoid the scale overshoot of the affine fit with the pair.
Calibration as in P1-5: offset for 1 anchor; affine with the slope shrunk to 1 (tau = 1) otherwise,
unless the variant says offset.
Tests: Wilcoxon over subjects vs. (i) the same base with 0 anchors and (ii) Ridge-8-VM with 0 anchors,
Holm within base x reference x metric.
"""
import numpy as np
import pandas as pd

from .anchors import EVAL_START, ZONE, fit_map
from .data import to_class
from .metrics import holm, paired_wilcoxon, per_subject

N_DRAWS = 20
METRICS = ['ccc', 'rmse', 'sdratio', 'macroF1', 'balAcc']


def _pick(scheme, zlen, ybar, part, width=1):
    """Anchor centres (indices into the zone) for scheme in {'2', '5', 'pair'}; part in {all, early, late}.
    Centres are kept at least width//2 from the zone edges, so every averaging window is complete."""
    lo, hi = {'all': (0, zlen), 'early': (0, zlen // 2), 'late': (zlen // 2, zlen)}[part]
    lo, hi = max(lo, width // 2), min(hi, zlen - width // 2)
    if scheme == 'pair':
        seg = ybar[lo:hi]
        return np.array([lo + np.argmin(seg), lo + np.argmax(seg)])
    k = int(scheme)
    return np.array([lo + int((i + 0.5) * (hi - lo) / k) for i in range(k)])


def calibrate_v(out, meta, scheme, method, width=1, part='all', kss=None, rng=None):
    res = np.array(out, float, copy=True)
    t, y = meta['t'], meta['perclos'].astype(float)
    for sess in np.unique(meta['session']):
        m = np.where(meta['session'] == sess)[0]
        m = m[np.argsort(t[m])]
        z = m[(t[m] >= ZONE[0]) & (t[m] < ZONE[1])]
        ker = np.ones(width)
        cnt = np.convolve(np.ones(len(z)), ker, mode='same')          # no zero-padding bias at the edges
        ybar = np.convolve(y[z], ker, mode='same') / cnt
        xbar = np.convolve(out[z], ker, mode='same') / cnt
        idx = _pick(scheme, len(z), ybar, part, width)
        ya, xa = ybar[idx], xbar[idx]
        if kss:
            ya = np.clip(ya + rng.normal(0, 0.1, len(ya)), 0, 1)
            ya = np.round(ya * (kss - 1)) / (kss - 1)
        a, b = fit_map(xa, ya, float(np.var(out[z])), method)
        res[m] = a + b * out[m]
    return res


def _score(yhat, meta, mask):
    return per_subject(to_class(yhat), meta['label'], meta['subject'], mask, yhat, meta['perclos'])


def run_anchor_variants(runs, meta):
    mask = meta['t'] >= EVAL_START
    rows = []

    def add(base, variant, scheme, method, sc):
        for s, v in sc.items():
            rows.append(dict(base=base, variant=variant, scheme=scheme, method=method, subject=s, **v))

    for base in ('Ridge-8', 'Ridge-8-VM'):
        out = runs[('realtime', base)]
        add(base, '0 anchors', '0', 'none', _score(out, meta, mask))
        for scheme in ('2', '5', 'pair'):
            for w, lab in ((1, '8 s'), (15, '2 min'), (38, '5 min')):
                add(base, f'width {lab}', scheme, 'affine', _score(calibrate_v(out, meta, scheme, 'affine', w), meta, mask))
            for L in (5, 9):
                rng = np.random.default_rng(1000 + L + len(scheme))
                draws = [_score(calibrate_v(out, meta, scheme, 'affine', 15, kss=L, rng=rng), meta, mask)
                         for _ in range(N_DRAWS)]
                add(base, f'KSS-like {L} levels', scheme, 'affine',
                    {s: {k: float(np.mean([d[s][k] for d in draws])) for k in draws[0][s]} for s in draws[0]})
            if scheme != '5':
                for part in ('early', 'late'):
                    add(base, f'timing {part}', scheme, 'affine',
                        _score(calibrate_v(out, meta, scheme, 'affine', 15, part), meta, mask))
            if base == 'Ridge-8-VM':
                add(base, 'VM + offset (2 min)', scheme, 'offset',
                    _score(calibrate_v(out, meta, scheme, 'offset', 15), meta, mask))
    return pd.DataFrame(rows)


def variant_tests(df):
    out = []
    for base in df.base.unique():
        for ref_base in ([base] if base == 'Ridge-8-VM' else [base, 'Ridge-8-VM']):
            ref = df[(df.base == ref_base) & (df.variant == '0 anchors')].set_index('subject')
            cand = df[(df.base == base) & (df.variant != '0 anchors')]
            for m in ('ccc', 'rmse', 'balAcc'):
                block = []
                for (var, sch), g in cand.groupby(['variant', 'scheme'], sort=False):
                    g = g.set_index('subject')
                    k = ref.index.intersection(g.index)
                    xa, xb = ref.loc[k, m].values, g.loc[k, m].values
                    block.append(dict(base=base, ref=f'{ref_base}, 0 anchors', variant=var, scheme=sch, metric=m,
                                      mean_ref=xa.mean(), mean=xb.mean(), p=paired_wilcoxon(xa, xb)))
                for r, ph in zip(block, holm([r['p'] for r in block])):
                    r['p_holm'] = ph
                out += block
    return pd.DataFrame(out)


def anchor_variant_report(runs, meta, out_dir):
    df = run_anchor_variants(runs, meta)
    df.to_csv(out_dir / 'anchor_variants.csv', index=False)
    T = variant_tests(df)
    T.to_csv(out_dir / 'anchor_variant_tests.csv', index=False)
    g = df.groupby(['base', 'variant', 'scheme', 'method'], sort=False)[METRICS].mean()
    L = [f'# Realistic anchors (P1-5b), {out_dir.name}', '',
         'Scored on the second half of every session; anchors only from 5-59 min. Mean over 21 subjects.', '',
         '| base | variant | anchors | method | ' + ' | '.join(METRICS) + ' |', '|---|---|---|---|' + '---|' * len(METRICS)]
    for (b, v, s, mth), r in g.iterrows():
        L.append(f'| {b} | {v} | {s} | {mth} | ' + ' | '.join(f'{r[c]:.3f}' for c in METRICS) + ' |')
    L += ['', '## Tests (Wilcoxon over subjects; Holm across all variants within base x reference x metric)', '',
          '| base | reference | variant | anchors | metric | reference mean | mean | p | p (Holm) |',
          '|---|---|---|---|---|---|---|---|---|']
    for _, r in T.iterrows():
        L.append(f'| {r.base} | {r.ref} | {r.variant} | {r.scheme} | {r.metric} | {r.mean_ref:.3f} | {r["mean"]:.3f} | '
                 f'{r.p:.2g} | {r.p_holm:.2g} |')
    (out_dir / 'anchor_variants.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'anchor variants -> {out_dir / "anchor_variants.md"}')
    return df, T
