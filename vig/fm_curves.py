"""
P7-2: learning curves of the fine-tuned pretrained models (CBraMod-8, LaBraM-8; regression; real-time input).

  python run_all.py fmcurves --date 2026-11-23     -> runs/<date>/fm_curves.csv (figure by `paper`: figures/fm_curves.pdf)

Fixed before running: 5 outer folds (test subjects drawn with numpy seed 20261127 from the 21), and in each the first
inner split of vig.splits.inner_splits (the same inner CV as the main protocol); EVERY training window (stride 1), 10
epochs, the original fine-tuning settings (AdamW 1e-4 / 1e-3, weight decay 0.05, clipping 1). Per epoch: mean training
loss over the batches (MSE of the sigmoid output, dropout on) and, on the inner-validation subjects, MSE and the mean
per-subject Pearson r of the output (windows after the 5-min calibration). Question: do the 1-2 epochs that the inner
CV chose reflect over-fitting (validation loss rising after its minimum) or a model that had not converged?
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CALIB_WINDOWS, GREEDY8, SEED
from .data import load_meta, load_raw
from .metrics import pearson
from .splits import inner_splits, outer_splits

SEED_FOLDS = 20261127
EPOCHS = 10


def run(out_dir):
    import torch
    from .models import device, eegnet_train
    meta = load_meta()
    subs = np.unique(meta['subject'])
    pick = sorted(np.random.default_rng(SEED_FOLDS).choice(subs, 5, replace=False).tolist())
    X = torch.from_numpy(load_raw('causal', None, list(GREEDY8), mode='none', fs=200)).to(device())
    y = meta['perclos'].astype(np.float32)
    yt = torch.from_numpy(y).to(device())
    ck = Path(out_dir) / 'fm_curves.partial.csv'         # per-fold checkpoint: an interrupted run resumes
    rows = pd.read_csv(ck).to_dict('records') if ck.exists() else []
    done = {(r['model'], int(r['test_subject'])) for r in rows}
    for arch in ('cbramod', 'labram'):
        for test_s, tr, te in outer_splits(meta['subject']):
            if int(test_s) not in pick or (arch, int(test_s)) in done:
                continue
            itr, iva = inner_splits(meta['subject'], tr)[0]
            log = []
            t_ = lambda ix: torch.from_numpy(ix).to(X.device)
            _, c = eegnet_train(X, yt, t_(itr), 'reg', EPOCHS, SEED + 100 * int(test_s), eval_idx=[t_(iva)],
                                arch=arch, ch_names=list(GREEDY8), stride=1, loss_log=log)
            m = meta['t'][iva] >= CALIB_WINDOWS
            for e in range(EPOCHS):
                o = c[e][0]
                rs = [pearson(o[m & (meta['subject'][iva] == s)], y[iva][m & (meta['subject'][iva] == s)])
                      for s in np.unique(meta['subject'][iva])]
                rows.append(dict(model=arch, test_subject=int(test_s), epoch=e + 1, train_loss=log[e],
                                 val_loss=float(np.mean((o[m] - y[iva][m]) ** 2)), val_r=float(np.mean(rs))))
            print(f'{arch} fold {test_s}: val loss ' + ' '.join(f'{r["val_loss"]:.4f}' for r in rows[-EPOCHS:]), flush=True)
            pd.DataFrame(rows).to_csv(ck, index=False)
            torch.cuda.empty_cache()
    D = pd.DataFrame(rows)
    D.to_csv(Path(out_dir) / 'fm_curves.csv', index=False)
    return D


def fig(plt, D, path, col):
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6))
    for arch, c in (('cbramod', col['rt']), ('labram', col['amber'])):
        g = D[D.model == arch].groupby('epoch')
        for ax, k in zip(axes, ('train_loss', 'val_loss', 'val_r')):
            m, s = g[k].mean(), g[k].std()
            ax.plot(m.index, m.values, '-o', ms=3, color=c, label='CBraMod' if arch == 'cbramod' else 'LaBraM')
            ax.fill_between(m.index, m - s, m + s, color=c, alpha=0.15, lw=0)
    for ax, t in zip(axes, ('training loss (MSE)', 'inner-validation MSE', 'inner-validation $r$')):
        ax.set_title(t, fontsize=9); ax.set_xlabel('epoch'); ax.set_xticks(range(1, EPOCHS + 1, 3))
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
