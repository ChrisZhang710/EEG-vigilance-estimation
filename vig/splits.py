"""
The ONLY place where data are split. Every model and every analysis uses these.

outer : leave-one-subject-out, 21 folds (both sessions of subjects 4 and 5 go
        to the test side together). Training = the other 20 subjects.
inner : group K-fold over the 20 training subjects, used for every model
        choice (hyper-parameters, epochs, EMA alpha, nested channels).
random: stratified window-level K-fold -- ONLY for the leakage demonstration.
"""
import numpy as np

from .constants import SEED


def outer_splits(subject):
    """-> list of (test_subject, train_idx, test_idx)"""
    subject = np.asarray(subject)
    return [(int(s), np.where(subject != s)[0], np.where(subject == s)[0])
            for s in np.unique(subject)]


def inner_splits(subject, idx, k=4, seed=SEED):
    """Group K-fold over the subjects present in `idx`. -> list of (train_idx, val_idx)."""
    subject = np.asarray(subject)
    subs = np.unique(subject[idx])
    rng = np.random.default_rng(seed + int(subs.sum()))
    subs = rng.permutation(subs)
    groups = np.array_split(subs, k)
    out = []
    for g in groups:
        val = idx[np.isin(subject[idx], g)]
        tr = idx[~np.isin(subject[idx], g)]
        out.append((tr, val))
    return out


def random_kfold(labels, k=10, seed=SEED):
    """Window-level stratified K-fold (LEAKY: neighbours of a test window are in training)."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(i, tr, te) for i, (tr, te) in enumerate(skf.split(np.zeros(len(labels)), labels))]


SEED_LC = 20261202


def subsample_train(subject, tr, test_s, n, draw=0):
    """P9-F learning curve: keep the windows of n randomly chosen training subjects of an outer fold.
    The draw depends only on (test subject, n, draw), so every model of a dataset sees the same people.
    -> (train_idx, chosen subjects)"""
    subject = np.asarray(subject)
    subs = np.unique(subject[tr])
    if n >= len(subs):
        return tr, [int(s) for s in subs]
    rng = np.random.default_rng(SEED_LC + 1_000_003 * int(draw) + 10_007 * int(n) + int(test_s))
    keep = np.sort(rng.choice(subs, n, replace=False))
    return tr[np.isin(subject[tr], keep)], [int(s) for s in keep]
