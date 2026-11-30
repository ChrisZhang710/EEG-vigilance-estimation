"""Metrics, post-processing and statistics shared by every model."""
import numpy as np
from scipy.signal import lfilter
from scipy.stats import wilcoxon

from .data import to_class

ALPHAS = (0.0, 0.5, 0.8, 0.9, 0.95)          # causal-EMA grid searched in the inner CV


# ----------------------------------------------------------------------------- post-processing
VM_POSTS = ('varmatch', 'vm_n', 'vm_w', 'vm_nw')     # P8: 'n' = ridge lambda rescaled to the final training size,
                                                      #     'w' = scale from within-subject SDs instead of pooled SDs


def varmatch_params(oof, alpha, session, target, mask, subject, within=False):
    """Label-free affine scale correction learnt on the training subjects' smoothed out-of-fold outputs:
    output' = true_mean + scale * (output - pred_mean). Pooled SDs (original) or the mean of per-subject SDs."""
    sm = causal_ema(oof, alpha, session)
    pm, tm = float(np.mean(sm[mask])), float(np.mean(target[mask]))
    if within:
        subs = np.unique(subject[mask])
        sy = np.mean([np.std(target[mask & (subject == s)]) for s in subs])
        sp = np.mean([np.std(sm[mask & (subject == s)]) for s in subs])
        k = float(sy / sp)
    else:
        k = float(np.std(target[mask]) / np.std(sm[mask]))
    return {'pred_mean': pm, 'true_mean': tm, 'scale': k}


def causal_ema(x, alpha, session):
    """y[t] = alpha*y[t-1] + (1-alpha)*x[t] inside each session, y[0] = x[0].
    Uses only past windows -> deployable online. x: [N] or [N, K] in time order."""
    if not alpha:
        return np.asarray(x, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    for s in np.unique(session):
        m = np.where(session == s)[0]
        xs = x[m]
        zi = alpha * xs[:1]
        out[m], _ = lfilter([1 - alpha], [1, -alpha], xs, axis=0, zi=zi)
    return out


# ----------------------------------------------------------------------------- metrics
def macro_f1(p, t, k=3):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (t == c)); fp = np.sum((p == c) & (t != c))
        fn = np.sum((p != c) & (t == c))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def bal_acc(p, t, k=3):
    return float(np.mean([np.mean(p[t == c] == c) for c in range(k) if np.any(t == c)]))


def pearson(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def ccc(a, b):
    """Lin's concordance correlation coefficient: penalises low correlation, offset and
    scale error together (1 = identical, 0 = e.g. a constant prediction)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    cov = np.mean((a - a.mean()) * (b - b.mean()))
    den = a.var() + b.var() + (a.mean() - b.mean()) ** 2
    return float(2 * cov / den) if den > 1e-12 else 0.0


def reg_scores(yhat, y):
    """r ignores location and scale; CCC, RMSE, sdratio and bias do not."""
    yhat, y = np.asarray(yhat, float), np.asarray(y, float)
    return {'r': pearson(yhat, y), 'rmse': float(np.sqrt(np.mean((yhat - y) ** 2))),
            'ccc': ccc(yhat, y),
            'sdratio': float(np.std(yhat) / np.std(y)) if np.std(y) > 1e-12 else np.nan,
            'bias': float(np.mean(yhat - y))}


def scores(pred, label, yhat=None, y=None):
    d = {'acc': float(np.mean(pred == label)), 'macroF1': macro_f1(pred, label),
         'balAcc': bal_acc(pred, label)}
    if yhat is not None:
        d.update(reg_scores(yhat, y))
    return d


def per_subject(pred, label, subject, mask, yhat=None, y=None):
    """-> {subject: scores} over windows where mask is True."""
    out = {}
    for s in np.unique(subject[mask]):
        m = mask & (subject == s)
        out[int(s)] = scores(pred[m], label[m], None if yhat is None else yhat[m],
                             None if y is None else y[m])
    return out


def output_to_pred(out, task):
    """Model output -> class prediction. cls: [N, 3] scores; reg: [N] PERCLOS."""
    return np.argmax(out, 1) if task == 'cls' else to_class(out)


SELECT_CRITERIA = ('r', 'rmse', 'ccc')


def select_score(out, task, label, y, subject, mask, crit='r'):
    """Inner-CV selection criterion (higher = better), mean over inner-validation subjects.
    cls: macro-F1.  reg: crit = 'r' (default; scale-free), 'rmse' (negated) or 'ccc'."""
    res = []
    for s in np.unique(subject[mask]):
        m = mask & (subject == s)
        if task == 'cls':
            res.append(macro_f1(np.argmax(out[m], 1), label[m]))
        elif crit == 'r':
            res.append(pearson(out[m], y[m]))
        elif crit == 'rmse':
            res.append(-np.sqrt(np.mean((out[m] - y[m]) ** 2)))
        elif crit == 'ccc':
            res.append(ccc(out[m], y[m]))
        else:
            raise ValueError(crit)
    return float(np.mean(res))


# ----------------------------------------------------------------------------- statistics
def holm(p):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_wilcoxon(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if not np.any(d != 0):
        return 1.0
    return float(wilcoxon(a, b).pvalue)


def bootstrap_ci(x, n=5000, seed=0, level=0.95):
    """Subject-level bootstrap CI of the mean."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
