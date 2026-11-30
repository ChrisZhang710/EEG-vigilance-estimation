"""
Greedy forward channel selection (same criterion as the original channel_select.py:
logistic regression, C=0.1, class_weight=balanced, mean per-subject macro-F1 on
offline de_LDS with whole-session z-score).

  greedy_select(...)          selection on a given set of training windows
  nested_channels(...)        one selection per outer fold, using ONLY that fold's
                              20 training subjects (inner group 4-fold) -> no test leakage
"""
import json

import numpy as np

from .constants import ALL_CHANNELS
from .metrics import macro_f1
from .splits import inner_splits, outer_splits


def _inner_f1(E, label, subject, folds, ch):
    from sklearn.linear_model import LogisticRegression
    F = E[:, ch, :].reshape(len(E), -1)
    res = []
    for tr, va in folds:
        p = LogisticRegression(max_iter=300, C=0.1, class_weight='balanced') \
            .fit(F[tr], label[tr]).predict(F[va])
        res += [macro_f1(p[subject[va] == s], label[va][subject[va] == s])
                for s in np.unique(subject[va])]
    return float(np.mean(res))


def greedy_select(E, label, subject, idx, k=8, folds=None):
    folds = folds or inner_splits(subject, idx)
    chosen, remaining, trace = [], list(range(len(ALL_CHANNELS))), []
    for _ in range(k):
        sc = {i: _inner_f1(E, label, subject, folds, chosen + [i]) for i in remaining}
        best = max(sc, key=sc.get)
        chosen.append(best); remaining.remove(best)
        trace.append(sc[best])
    return [ALL_CHANNELS[i] for i in chosen], trace


def _one_fold(args):
    E, label, subject, test_s, tr = args
    names, trace = greedy_select(E, label, subject, tr)
    return int(test_s), names, trace


def nested_channels(cache_path, n_jobs=8):
    """-> {test_subject: [8 channel names]}; cached as JSON."""
    if cache_path.exists():
        return {int(k): v['channels'] for k, v in json.loads(cache_path.read_text()).items()}
    from joblib import Parallel, delayed
    from .data import load_de, load_meta
    meta = load_meta()
    E = load_de('lds', 'full')
    jobs = [(E, meta['label'], meta['subject'], s, tr) for s, tr, _ in outer_splits(meta['subject'])]
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_one_fold)(j) for j in jobs)
    out = {s: {'channels': n, 'inner_f1_trace': t} for s, n, t in res}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=1))
    return {s: v['channels'] for s, v in out.items()}
