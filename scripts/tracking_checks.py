"""
Checks of the real-time tracking result (added 2026-12-22, post hoc). CPU only, a few minutes.

1. Autocorrelation null: circular shifts of the output within each session (1000 draws), and the labels of other people.
2. Time scale: correlation after removing a centred moving average of 60 / 30 / 15 / 8 min from output and label.
3. Lag of the output behind the label.
4. Length of the unlabeled calibration (1-20 min); every length scored on the same windows (after 20 min).
5. The same autocorrelation null for the unchanged model on the driving dataset (Cao 2019).

    python scripts/level_ablation.py && python scripts/tracking_checks.py        (from the project root)

Writes runs/2026-12-22/tracking_checks.json, calibration_length.csv and report/generated/tab_tracking_checks.tex.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vig.experiment as ex                                 # noqa: E402
from vig.constants import CALIB_WINDOWS                     # noqa: E402
from vig.data import load_meta                              # noqa: E402

OUT = ROOT / 'runs' / '2026-12-22'
N_DRAW, MIN_SHIFT = 1000, CALIB_WINDOWS                     # shifts of at least 5 min


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def highpass(v, w):
    return v - np.convolve(np.pad(v, w // 2, mode='edge'), np.ones(w) / w, 'valid')[:len(v)]


def null(P, Y, person, rng):
    """P, Y: lists of aligned output / label traces, one per session."""
    real = np.array([corr(p, y) for p, y in zip(P, Y)])
    sh = np.array([[corr(np.roll(p, rng.integers(MIN_SHIFT, len(p) - MIN_SHIFT)), y) for p, y in zip(P, Y)]
                   for _ in range(N_DRAW)])
    other = []
    for i, y in enumerate(Y):
        c = []
        for j, p in enumerate(P):
            if person[i] != person[j]:
                n = min(len(p), len(y))
                c.append(corr(p[:n], y[:n]))
        other.append(np.mean(c))
    p_sess = (1 + (sh >= real).sum(0)) / (N_DRAW + 1)
    return real, dict(real=real.mean(), shifted_mean=sh.mean(), shifted_q95=np.quantile(sh.mean(1), .95),
                      shifted_max=sh.mean(1).max(), p=(1 + (sh.mean(1) >= real.mean()).sum()) / (N_DRAW + 1),
                      n_sessions=len(real), n_sessions_p05=int((p_sess < .05).sum()), other_people=float(np.mean(other)),
                      n_above_other=int((real > np.array(other)).sum()))


def seedvig():
    m = load_meta()
    y, s, se, keep = m['perclos'].astype(float), m['subject'], m['session'], m['t'] >= CALIB_WINDOWS
    z = np.load(OUT / 'level_ablation' / 'realtime__calib__r' / 'predictions.npz')['out']
    S = np.unique(se)
    P, Y = [z[(se == q) & keep] for q in S], [y[(se == q) & keep] for q in S]
    R = {}
    _, R['null'] = null(P, Y, [s[se == q][0] for q in S], np.random.default_rng(0))
    for mins in (60, 30, 15, 8):
        w = int(mins * 60 / 8) | 1
        r = np.array([corr(highpass(p, w), highpass(q, w)) for p, q in zip(P, Y)])
        R[f'faster_{mins}min'] = dict(r=r.mean(), n_pos=int((r > 0).sum()))
    lag = [np.mean([corr(p[k:], q[:len(q) - k]) for p, q in zip(P, Y)]) for k in range(31)]
    R['lag'] = dict(best_windows=int(np.argmax(lag)), best_s=int(np.argmax(lag)) * 8, r_best=max(lag), r_0=lag[0])
    u = np.unique(s)
    r = np.array([corr(z[(s == q) & keep], y[(s == q) & keep]) for q in u])
    R['subjects'] = dict(min=r.min(), second=np.sort(r)[1], median=np.median(r), max=r.max(), n_above_05=int((r > .5).sum()))
    # calibration length
    orig, rows, late = ex.load_de, {}, m['t'] >= 150
    for n in (8, 15, 38, 75, 150):
        ex.load_de = lambda kind, norm, calib=None, n=n: orig(kind, norm, calib=n)
        o = ex.run(ex.Exp(name=f'calib{n}', model='linear', task='reg'), OUT / 'calibration_length', log=lambda *a: None)
        rows[n] = [corr(o[(s == q) & late], y[(s == q) & late]) for q in u]
    ex.load_de = orig
    C = pd.DataFrame(rows, index=u)
    C.to_csv(OUT / 'calibration_length.csv')
    p = {n: float(stats.wilcoxon(C[n] - C[38]).pvalue) for n in C if n != 38}
    o_ = sorted(p, key=p.get)
    h, run_ = {}, 0.
    for i, n in enumerate(o_):
        run_ = max(run_, min(1., (len(o_) - i) * p[n]))
        h[n] = run_
    R['calibration'] = {str(n): dict(minutes=n * 8 / 60, r=C[n].mean(), p=p.get(n), p_holm=h.get(n)) for n in C}
    return R


def driving():
    M = np.load(ROOT / 'data' / 'cao_cache' / 'meta.npz')
    T = np.load(ROOT / 'runs' / '2026-11-23' / 'cao2019_traces.npz')
    X = pd.read_csv(ROOT / 'data' / 'cao_cache' / 'sessions.csv')
    P, Y, who = [], [], []
    for q in X.itertuples():
        raw = T[f'A_cpz|{q.name}|raw']
        disp = signal.lfilter([.1], [1, -.9], raw, zi=[.9 * raw[0]])[0]
        lrt = M['logrt'][M['session'] == q.session].astype(float)
        n = min(len(raw), len(lrt))
        ok = np.isfinite(lrt[:n]) & (np.arange(n) >= CALIB_WINDOWS)
        P.append(stats.rankdata(disp[:n][ok]))              # ranks: corr() is then Spearman's rho
        Y.append(stats.rankdata(lrt[:n][ok]))
        who.append(q.subject)
    real, N = null(P, Y, who, np.random.default_rng(0))
    N['mean_over_participants'] = float(pd.Series(real).groupby(who).mean().mean())
    return N


def main():
    R = seedvig()
    R['driving'] = driving()
    (OUT / 'tracking_checks.json').write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float))
    f = lambda v: f'{v:.3f}'.replace('-', '$-$')
    c = R['calibration']
    L = [r'\begin{tabular}{lcc}', r'\toprule', r'Autocorrelation null & SEED-VIG ($r$, 23 sessions) & Driving dataset ($\rho$, 62 sessions) \\',
         r'\midrule']
    a, b = R['null'], R['driving']
    for lab, k in (('Real alignment', 'real'), ('Output shifted circularly, mean of 1000 draws', 'shifted_mean'),
                   ('\\quad 95th percentile', 'shifted_q95'), ('\\quad maximum', 'shifted_max'),
                   ("Label of another person", 'other_people')):
        L.append(f'{lab} & {f(a[k])} & {f(b[k])} \\\\')
    L.append(f"Sessions above their own shifts ($p<0.05$) & {a['n_sessions_p05']} of {a['n_sessions']} & {b['n_sessions_p05']} of {b['n_sessions']} \\\\")
    L += [r'\bottomrule', r'\end{tabular}', '', r'\medskip', '', r'\begin{tabular}{lccccc}', r'\toprule',
          'Calibration length (min) & ' + ' & '.join(f"{v['minutes']:.0f}" for v in c.values()) + r' \\', r'\midrule',
          'Real-time $r$ after 20\\,min & ' + ' & '.join(f(v['r']) for v in c.values()) + r' \\',
          'Holm $p$ against 5\\,min & ' + ' & '.join('--' if v['p_holm'] is None else f"{v['p_holm']:.2f}" for v in c.values()) + r' \\',
          r'\bottomrule', r'\end{tabular}', '']
    (ROOT / 'report' / 'generated' / 'tab_tracking_checks.tex').write_text('\n'.join(L), encoding='utf-8')


if __name__ == '__main__':
    main()
