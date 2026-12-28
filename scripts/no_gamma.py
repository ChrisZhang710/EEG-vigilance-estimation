"""The ridge without the gamma band as a full system (post hoc; plan written before the run): tracking, eye and time controls,
classes and the relative alarm on SEED-VIG in real time, with the protocol of Ridge-8.  CPU, a few minutes.

  python scripts/no_gamma.py --cls        # logistic regression only (cached)
  python scripts/no_gamma.py              # everything -> runs/2026-12-28/no_gamma.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vig.alarms import alarm_triggers, nested_operating_point, score_session, sessions, sweep, true_events   # noqa: E402
from vig.constants import BANDS, CALIB_WINDOWS, GREEDY8                                                      # noqa: E402
from vig.data import channel_idx, load_de, load_meta, to_class                                              # noqa: E402
from vig.experiment import _choose_alpha                                                                     # noqa: E402
from vig.metrics import bal_acc, bootstrap_ci, causal_ema, ccc, macro_f1, paired_wilcoxon, pearson           # noqa: E402
from vig.models import LINEAR_GRID, linear_fit_predict                                                       # noqa: E402
from vig.p8 import _op_summary, _partial                                                                     # noqa: E402
from vig.splits import inner_splits, outer_splits                                                            # noqa: E402

RUNS, OUT = ROOT / 'runs' / '2026-11-23', ROOT / 'runs' / '2026-12-28'


def loso(X, meta, task):
    y, sub, mask = meta['perclos'].astype(float), meta['subject'], meta['t'] >= CALIB_WINDOWS
    lab = to_class(y)
    t = y if task == 'reg' else lab
    out, folds = np.full((len(y), 3) if task == 'cls' else len(y), np.nan), {}
    for s, tr, te in outer_splits(sub):
        best = (None, None, -np.inf)
        for hp in LINEAR_GRID[task]:
            oof = np.full(out.shape, np.nan)
            for itr, iva in inner_splits(sub, tr):
                oof[iva] = linear_fit_predict(X[itr], t[itr], [X[iva]], task, hp)[0]
            a, sc = _choose_alpha(oof[tr], tr, task, meta, mask, None)
            if sc > best[2]:
                best = (hp, a, sc)
        out[te] = causal_ema(linear_fit_predict(X[tr], t[tr], [X[te]], task, best[0])[0], best[1], meta['session'][te])
        folds[str(int(s))] = dict(alpha=best[1], hp=best[0])
    return out, folds


def main():
    meta = load_meta()
    y, sub, t, mask = meta['perclos'].astype(float), meta['subject'], meta['t'].astype(float), meta['t'] >= CALIB_WINDOWS
    keep = [i for i, b in enumerate(BANDS) if b != 'gamma']
    X = load_de('causal', 'calib')[:, channel_idx(GREEDY8)][:, :, keep].reshape(len(y), -1)
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / 'no_gamma_cls.npz'
    if '--cls' in sys.argv:
        np.savez(cache, out=loso(X, meta, 'cls')[0])
        return
    out, folds = loso(X, meta, 'reg')
    ref = np.load(RUNS / 'realtime__Ridge-8' / 'predictions.npz')['out'].astype(float)
    eog = np.load(RUNS / 'realtime__Ridge-EOG' / 'predictions.npz')['out'].astype(float)
    S = np.unique(sub)

    def score(o):
        r = []
        for s in S:
            i = mask & (sub == s)
            lo = i & (y < 0.35)
            r.append((pearson(o[i], y[i]), ccc(o[i], y[i]), np.sqrt(np.mean((o[i] - y[i]) ** 2)), _partial(o[i], y[i], t[i]),
                      _partial(o[i], y[i], eog[i]), pearson(o[lo], y[lo]) if lo.sum() > 30 else np.nan, o[i].std() / y[i].std()))
        return np.array(r)
    K = ('r', 'ccc', 'rmse', 'partial_time', 'partial_eog', 'r_lowP', 'sd_ratio')
    A, B = score(ref), score(out)
    R = {'tracking': {k: dict(ridge8=float(np.nanmean(A[:, c])), no_gamma=float(np.nanmean(B[:, c])), ci=bootstrap_ci((B - A)[np.isfinite(A[:, c]), c], 10000),
                              p=paired_wilcoxon(B[np.isfinite(A[:, c]), c], A[np.isfinite(A[:, c]), c])) for c, k in enumerate(K)}}
    if cache.exists():
        c1, c0, lab = np.load(cache)['out'], np.load(RUNS / 'realtime__LR-8' / 'predictions.npz')['out'], to_class(y)
        f = [[(m(np.argmax(c[mask & (sub == s)], 1), lab[mask & (sub == s)])) for s in S] for m in (macro_f1, bal_acc) for c in (c1, c0)]
        R['classes'] = dict(macro_f1=float(np.mean(f[0])), macro_f1_lr8=float(np.mean(f[1])), p_f1=paired_wilcoxon(f[0], f[1]),
                            bal_acc=float(np.mean(f[2])), bal_acc_lr8=float(np.mean(f[3])), p_bacc=paired_wilcoxon(f[2], f[3]))
    infos = {'ref': json.loads((RUNS / 'realtime__Ridge-8' / 'exp.json').read_text()), 'ng': dict(folds=folds)}
    Z = sessions(meta, {'ref': ref, 'ng': out}, infos)
    ops, ev = {}, {s['session']: true_events(s['y'], 'abs') for s in Z}
    for k in ('ref', 'ng'):
        op = nested_operating_point(sweep(Z, k, 'rel', 'abs'))
        ops[k] = op.set_index('subject')
        R[f'alarm_{k}'] = _op_summary(op, k)
        R[f'alarm_{k}']['settings'] = op.groupby(['alpha', 'level', 'm']).size().reset_index().values.tolist()
        rng, trig = np.random.default_rng(20261130), {}
        for s in Z:
            q = ops[k].loc[s['subject']]
            trig[s['session']] = alarm_triggers(s['raw'][k], 'rel', q.alpha, q.level, int(q.m))[0]
        draws, per = [], {int(s): 0.0 for s in S}
        for _ in range(200):
            tot = 0
            for s in Z:
                T = len(s['y']) - CALIB_WINDOWS
                sh = np.sort(CALIB_WINDOWS + (trig[s['session']] - CALIB_WINDOWS + rng.integers(1, T)) % T)
                d = score_session(ev[s['session']], sh, None)[0]
                tot += d
                per[s['subject']] += d / 200
            draws.append(tot / sum(map(len, ev.values())))
        i = ops[k].index[ops[k].n_ev > 0]
        R[f'alarm_{k}'].update(circular=float(np.mean(draws)), p_circular=paired_wilcoxon(ops[k].det[i] / ops[k].n_ev[i], [per[j] / ops[k].n_ev[j] for j in i]))
    i = ops['ref'].index[ops['ref'].n_ev > 0]
    R['alarm_tests'] = dict(det_rate=paired_wilcoxon(ops['ng'].det_rate[i], ops['ref'].det_rate[i]), fa_h=paired_wilcoxon(ops['ng'].fa_h, ops['ref'].fa_h))
    (OUT / 'no_gamma.json').write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float))


if __name__ == '__main__':
    main()
