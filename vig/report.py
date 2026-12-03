"""
Build every table and figure from runs/<date>/ (python run_all.py report).

Writes runs/<date>/tables.md, per_subject.csv, tests.csv and figures/*.png.
All statistics are per subject (n = 21): Wilcoxon signed-rank, Holm-adjusted
within each pre-defined family of comparisons; 95% CIs by subject bootstrap.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CALIB_WINDOWS, CLASS_NAMES
from .data import load_meta, to_class
from .metrics import bootstrap_ci, holm, output_to_pred, paired_wilcoxon, per_subject, scores
from .splits import outer_splits

CLS_METRICS = ['acc', 'macroF1', 'balAcc']
REG_METRICS = ['r', 'ccc', 'rmse', 'skill', 'sdratio', 'bias']
SCALE_MODELS = [f'{b}-{v}' for v in ('selRMSE', 'selCCC', 'VM') for b in ('Ridge-8', 'Ridge-17', 'Ridge-nested8')]


# ----------------------------------------------------------------------------- scoring
def load_run(out_dir, name):
    d = np.load(out_dir / name / 'predictions.npz')
    info = json.loads((out_dir / name / 'exp.json').read_text())
    return d['out'], d['mask'], info


def score_run(out, mask, task, meta):
    pred = output_to_pred(out, task)
    if task == 'reg':
        return per_subject(pred, meta['label'], meta['subject'], mask, out, meta['perclos'])
    return per_subject(pred, meta['label'], meta['subject'], mask)


def baselines(meta, mask, n_sim=200, seed=0):
    """Chance (guess with training-set class frequencies, expected over n_sim draws)
    and Majority (always the training-set majority class), per outer fold."""
    rng = np.random.default_rng(seed)
    lab, chance, major, mean = meta['label'], {}, {}, {}
    for s, tr, te in outer_splits(meta['subject']):
        te = te[mask[te]]
        freq = np.bincount(lab[tr], minlength=3) / len(tr)
        sims = [scores(rng.choice(3, len(te), p=freq), lab[te]) for _ in range(n_sim)]
        chance[s] = {k: float(np.mean([x[k] for x in sims])) for k in sims[0]}
        major[s] = scores(np.full(len(te), np.argmax(freq)), lab[te])
        mu = meta['perclos'][tr].mean()          # regression baseline: training-set mean
        y = meta['perclos'][te]
        mean[s] = {'rmse': float(np.sqrt(np.mean((y - mu) ** 2))), 'ccc': 0.0, 'skill': 0.0,
                   'sdratio': 0.0, 'bias': float(mu - y.mean())}
    return chance, major, mean


def fmt(vals):
    v = np.asarray(vals, float)
    lo, hi = bootstrap_ci(v)
    return f'{v.mean():.3f} ± {v.std():.3f} [{lo:.3f}, {hi:.3f}]'


# ----------------------------------------------------------------------------- tests
# P4 modern / pretrained models: their own Holm families (TODO P5-1, same rule as P2), so the main families keep
# only the pre-planned comparisons; absent runs are skipped
P4_REG = ['Shallow-8-reg', 'Conformer-8-reg', 'Shallow-17-reg', 'Conformer-17-reg',
          'CBraMod-8-reg', 'CBraModLP-8-reg', 'CBraModLP-17-reg', 'LaBraM-8-reg',
          'CBraMod-17-reg', 'LaBraM-17-reg']
P4_CLS = ['Shallow-8-cls', 'Conformer-8-cls', 'Shallow-17-cls', 'Conformer-17-cls',
          'CBraMod-8-cls', 'CBraModLP-8-cls', 'CBraModLP-17-cls', 'LaBraM-8-cls',
          'CBraMod-17-cls', 'LaBraM-17-cls']
FAMILIES = [
    # (family name, mode, reference, others, metrics)
    ('Classification, real-time', 'realtime', 'LR-8',
     ['EmoCaps-8', 'EEGNet-8-cls', 'EEGNet-17-cls', 'LR-17', 'LR-nested8', 'Chance', 'Majority'],
     ['macroF1', 'balAcc']),
    ('Classification, offline', 'offline', 'LR-8',
     ['EmoCaps-8', 'EEGNet-8-cls', 'EEGNet-17-cls', 'LR-17', 'LR-nested8', 'Chance', 'Majority'],
     ['macroF1', 'balAcc']),
    ('Regression, real-time', 'realtime', 'Ridge-8',
     ['EEGNet-8-reg', 'EEGNet-17-reg', 'Ridge-17', 'Ridge-nested8', 'Mean'], ['r', 'rmse', 'ccc']),
    ('Regression, offline', 'offline', 'Ridge-8',
     ['EEGNet-8-reg', 'EEGNet-17-reg', 'Ridge-17', 'Ridge-nested8', 'Mean'], ['r', 'rmse', 'ccc']),
    # P0-3b: does choosing lambda by RMSE / CCC, or label-free variance matching, undo the scale collapse?
    ('Scale correction, real-time', 'realtime', 'Ridge-8',
     ['Ridge-8-selRMSE', 'Ridge-8-selCCC', 'Ridge-8-VM'], ['ccc', 'rmse', 'r', 'macroF1', 'balAcc']),
    ('Scale correction, offline', 'offline', 'Ridge-8',
     ['Ridge-8-selRMSE', 'Ridge-8-selCCC', 'Ridge-8-VM'], ['ccc', 'rmse', 'r', 'macroF1', 'balAcc']),
    # P4 (separate families, TODO P5-1): same references as the main families
    ('P4 classification, real-time', 'realtime', 'LR-8', P4_CLS, ['macroF1', 'balAcc']),
    ('P4 classification, offline', 'offline', 'LR-8', P4_CLS, ['macroF1', 'balAcc']),
    ('P4 regression, real-time', 'realtime', 'Ridge-8', P4_REG, ['r', 'rmse', 'ccc']),
    ('P4 regression, offline', 'offline', 'Ridge-8', P4_REG, ['r', 'rmse', 'ccc']),
    # P2 (separate families so the main Holm families are unchanged)
    ('P2 regressors, real-time', 'realtime', 'Ridge-8', ['EmoCaps-8-reg', 'EEGNet-8-reg-ctx3'], ['r', 'ccc', 'rmse']),
    ('P2 regressors, offline', 'offline', 'Ridge-8', ['EmoCaps-8-reg'], ['r', 'ccc', 'rmse']),
    ('P2 EEGNet temporal context, real-time', 'realtime', 'EEGNet-8-reg', ['EEGNet-8-reg-ctx3'], ['r', 'ccc', 'rmse']),
    # does a scale-corrected regressor, thresholded at 0.35 / 0.70, classify as well as the classifiers?
    ('Thresholded regression vs classifier, real-time', 'realtime', 'LR-8',
     ['Ridge-8-VM'], ['macroF1', 'balAcc']),
    # P7 (2026-11-27; separate families, absent runs skipped)
    # P7-1 Euclidean-alignment ablation: each variant vs the original EA(5 min) run of the same network, and vs linear
    ('P7 EA ablation, EEGNet regression, real-time', 'realtime', 'EEGNet-8-reg',
     ['EEGNet-8-reg-noEA', 'EEGNet-8-reg-incEA', 'EEGNet-8-reg-EAtr-incEAte'], ['r', 'ccc', 'rmse']),
    ('P7 EA ablation, EEGNet classification, real-time', 'realtime', 'EEGNet-8-cls',
     ['EEGNet-8-cls-noEA', 'EEGNet-8-cls-incEA', 'EEGNet-8-cls-EAtr-incEAte'], ['macroF1', 'balAcc']),
    ('P7 EA ablation, Conformer regression, real-time', 'realtime', 'Conformer-8-reg',
     ['Conformer-8-reg-noEA', 'Conformer-8-reg-incEA', 'Conformer-8-reg-EAtr-incEAte'], ['r', 'ccc', 'rmse']),
    ('P7 EA ablation, Conformer classification, real-time', 'realtime', 'Conformer-8-cls',
     ['Conformer-8-cls-noEA', 'Conformer-8-cls-incEA', 'Conformer-8-cls-EAtr-incEAte'], ['macroF1', 'balAcc']),
    ('P7 EA variants vs linear, regression, real-time', 'realtime', 'Ridge-8',
     ['EEGNet-8-reg-noEA', 'EEGNet-8-reg-incEA', 'EEGNet-8-reg-EAtr-incEAte', 'Conformer-8-reg-noEA',
      'Conformer-8-reg-incEA', 'Conformer-8-reg-EAtr-incEAte'], ['r', 'ccc', 'rmse']),
    ('P7 EA variants vs linear, classification, real-time', 'realtime', 'LR-8',
     ['EEGNet-8-cls-noEA', 'EEGNet-8-cls-incEA', 'EEGNet-8-cls-EAtr-incEAte', 'Conformer-8-cls-noEA',
      'Conformer-8-cls-incEA', 'Conformer-8-cls-EAtr-incEAte'],
     ['macroF1', 'balAcc']),
    # P7-2 fair fine-tuning of CBraMod-8: vs linear, and vs the original fine-tuning
    ('P7 fine-tuning vs linear, regression, real-time', 'realtime', 'Ridge-8',
     ['CBraMod-8-reg-partial', 'CBraMod-8-reg-full'], ['r', 'ccc', 'rmse']),
    ('P7 fine-tuning vs linear, classification, real-time', 'realtime', 'LR-8',
     ['CBraMod-8-cls-partial', 'CBraMod-8-cls-full'], ['macroF1', 'balAcc']),
    ('P7 fine-tuning vs original FT, regression, real-time', 'realtime', 'CBraMod-8-reg',
     ['CBraMod-8-reg-partial', 'CBraMod-8-reg-full', 'CBraModLP-8-reg'], ['r', 'ccc', 'rmse']),
    ('P7 fine-tuning vs original FT, classification, real-time', 'realtime', 'CBraMod-8-cls',
     ['CBraMod-8-cls-partial', 'CBraMod-8-cls-full', 'CBraModLP-8-cls'], ['macroF1', 'balAcc']),
    # P7-3 robust calibration statistics (median / MAD) vs mean / SD
    ('P7 robust calibration, Ridge-8, real-time', 'realtime', 'Ridge-8', ['Ridge-8-rob'], ['r', 'ccc', 'rmse']),
    ('P7 robust calibration, Ridge-8 + VM, real-time', 'realtime', 'Ridge-8-VM', ['Ridge-8-rob-VM'],
     ['ccc', 'rmse', 'macroF1', 'balAcc']),
    ('P7 robust calibration, LR-8, real-time', 'realtime', 'LR-8', ['LR-8-rob'], ['macroF1', 'balAcc']),
    # P8 (2026-11-30, mock review; separate families, absent runs skipped)
    ('P8 no-learning baselines vs Ridge-8, real-time', 'realtime', 'Ridge-8',
     ['Index-8', 'Index-8-ta', 'Ratio-8-tab', 'Ratio-8-tb', 'Time'], ['r', 'ccc', 'rmse']),
    ('P8 eye signals, regression, real-time', 'realtime', 'Ridge-8',
     ['Ridge-EOG', 'Ridge-8-EOG', 'Ridge-8-EOGreg'], ['r', 'ccc', 'rmse']),
    ('P8 eye signals, classification, real-time', 'realtime', 'LR-8',
     ['LR-EOG', 'LR-8-EOG', 'LR-8-EOGreg'], ['macroF1', 'balAcc']),
    ('P8 normalisation, regression, real-time', 'realtime', 'Ridge-8', ['Ridge-8-pop', 'Ridge-8-wholenorm'],
     ['r', 'ccc', 'rmse']),
    ('P8 normalisation, regression, offline', 'offline', 'Ridge-8', ['Ridge-8-pop', 'Ridge-8-LDScalib'],
     ['r', 'ccc', 'rmse']),
    ('P8 normalisation, classification, real-time', 'realtime', 'LR-8', ['LR-8-pop', 'LR-8-wholenorm'],
     ['macroF1', 'balAcc']),
    ('P8 normalisation, classification, offline', 'offline', 'LR-8', ['LR-8-pop', 'LR-8-LDScalib'],
     ['macroF1', 'balAcc']),
    ('P8 variance matching variants, real-time', 'realtime', 'Ridge-8-VM', ['Ridge-8-VMn', 'Ridge-8-VMw', 'Ridge-8-VMnw'],
     ['ccc', 'rmse', 'macroF1', 'balAcc']),
    ('P8 epoch cap 40, EEGNet incEA regression, real-time', 'realtime', 'EEGNet-8-reg-incEA', ['EEGNet-8-reg-incEA-E40'],
     ['r', 'ccc', 'rmse']),
    ('P8 epoch cap 40, EEGNet incEA classification, real-time', 'realtime', 'EEGNet-8-cls-incEA',
     ['EEGNet-8-cls-incEA-E40'], ['macroF1', 'balAcc']),
    ('P8 epoch cap 40, Conformer regression, real-time', 'realtime', 'Conformer-8-reg', ['Conformer-8-reg-E40'],
     ['r', 'ccc', 'rmse']),
    ('P8 epoch cap 40, Conformer classification, real-time', 'realtime', 'Conformer-8-cls', ['Conformer-8-cls-E40'],
     ['macroF1', 'balAcc']),
    ('P8 LaBraM recipe vs original FT, regression, real-time', 'realtime', 'LaBraM-8-reg', ['LaBraM-8-reg-recipe'],
     ['r', 'ccc', 'rmse']),
    ('P8 LaBraM recipe vs original FT, classification, real-time', 'realtime', 'LaBraM-8-cls', ['LaBraM-8-cls-recipe'],
     ['macroF1', 'balAcc']),
    ('P8 CBraMod low backbone lr vs full FT, regression, real-time', 'realtime', 'CBraMod-8-reg-full',
     ['CBraMod-8-reg-full-lr1e5'], ['r', 'ccc', 'rmse']),
    ('P8 CBraMod low backbone lr vs full FT, classification, real-time', 'realtime', 'CBraMod-8-cls-full',
     ['CBraMod-8-cls-full-lr1e5'], ['macroF1', 'balAcc']),
    ('P8 new deep variants vs linear, regression, real-time', 'realtime', 'Ridge-8',
     ['EEGNet-8-reg-incEA-E40', 'Conformer-8-reg-E40', 'LaBraM-8-reg-recipe', 'CBraMod-8-reg-full-lr1e5'],
     ['r', 'ccc', 'rmse']),
    ('P8 new deep variants vs linear, classification, real-time', 'realtime', 'LR-8',
     ['EEGNet-8-cls-incEA-E40', 'Conformer-8-cls-E40', 'LaBraM-8-cls-recipe', 'CBraMod-8-cls-full-lr1e5'],
     ['macroF1', 'balAcc']),
    # P9-M (2026-12-03) fatigue / vigilance networks vs linear (own families, as P4 / P7 / P8; the joint 8-model
    # comparison is in vig/equiv.py and the seed check in vig/p8.py)
    ('P9 fatigue networks vs linear, regression, real-time', 'realtime', 'Ridge-8',
     ['VIGNet-8-reg', 'ICNN-8-reg'], ['r', 'ccc', 'rmse']),
    ('P9 fatigue networks vs linear, regression, offline', 'offline', 'Ridge-8',
     ['VIGNet-8-reg', 'ICNN-8-reg'], ['r', 'ccc', 'rmse']),
    ('P9 fatigue networks vs linear, classification, real-time', 'realtime', 'LR-8',
     ['VIGNet-8-cls', 'ICNN-8-cls'], ['macroF1', 'balAcc']),
]


def run_tests(S):
    """S[(mode, model)] = {subject: scores}. Returns DataFrame of tests."""
    rows = []
    fams = list(FAMILIES)
    # offline vs real-time, one family per metric type
    fams.append(('Offline vs real-time (classification)', None, None,
                 ['LR-8', 'LR-17', 'EmoCaps-8', 'EEGNet-8-cls', 'EEGNet-17-cls'], ['macroF1']))
    fams.append(('Offline vs real-time (regression)', None, None,
                 ['Ridge-8', 'Ridge-17', 'EEGNet-8-reg', 'EEGNet-17-reg'], ['r']))
    fams.append(('P4 offline vs real-time (classification)', None, None, P4_CLS, ['macroF1']))
    fams.append(('P4 offline vs real-time (regression)', None, None, P4_REG, ['r']))
    for fam, mode, ref, others, metrics in fams:
        for m in metrics:
            block = []
            for o in others:
                if mode is None:
                    a, b = S.get(('offline', o)), S.get(('realtime', o))
                    la, lb = f'{o} (offline)', f'{o} (real-time)'
                else:
                    a, b = S.get((mode, ref)), S.get((mode, o))
                    la, lb = ref, o
                if a is None or b is None:
                    continue
                keys = sorted(set(a) & set(b))
                if not keys or m not in a[keys[0]] or m not in b[keys[0]]:
                    continue
                xa =np.array([a[k][m] for k in keys]); xb = np.array([b[k][m] for k in keys])
                d = xa - xb
                block.append({'family': fam, 'metric': m, 'A': la, 'B': lb, 'n': len(keys),
                              'mean_A': xa.mean(), 'mean_B': xb.mean(), 'diff': d.mean(),
                              'A_better': int((d < 0).sum() if m == 'rmse' else (d > 0).sum()),
                              'B_better': int((d > 0).sum() if m == 'rmse' else (d < 0).sum()),
                              'p': paired_wilcoxon(xa, xb)})
            if block:
                for r, ph in zip(block, holm([r['p'] for r in block])):
                    r['p_holm'] = ph
                rows += block
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def figures(out_dir, S, runs, meta, mask):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(exist_ok=True)
    subs = sorted(S[('realtime', 'Ridge-8')])
    C = {'ink': '#1f2937', 'a': '#2563eb', 'b': '#dc2626', 'c': '#059669', 'g': '#9ca3af'}

    def paired(ax, models, metric, mode, title):
        present = [m for m in models if (mode, m) in S]
        X = np.array([[S[(mode, m)][s][metric] for m in present] for s in subs])
        for row in X:
            ax.plot(range(len(present)), row, color=C['g'], lw=0.8, alpha=0.7, marker='o', ms=3)
        ax.plot(range(len(present)), X.mean(0), color=C['b'], lw=2.5, marker='D', ms=6, label='mean')
        ax.set_xticks(range(len(present)), present, rotation=20, ha='right')
        ax.set_ylabel(metric); ax.set_title(title, fontsize=10); ax.grid(axis='y', alpha=0.3)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    paired(axs[0], ['LR-8', 'EmoCaps-8', 'EEGNet-8-cls', 'EEGNet-17-cls', 'Chance'], 'macroF1',
           'realtime', 'Real-time 3-class macro-F1 (each line = one subject)')
    paired(axs[1], ['Ridge-8', 'Ridge-17', 'EEGNet-8-reg', 'EEGNet-17-reg'], 'r',
           'realtime', 'Real-time PERCLOS correlation r')
    fig.tight_layout(); fig.savefig(fig_dir / 'paired_realtime.png', dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (model, metric) in zip(axs, [('LR-8', 'macroF1'), ('Ridge-8', 'r')]):
        off = np.array([S[('offline', model)][s][metric] for s in subs])
        rt = np.array([S[('realtime', model)][s][metric] for s in subs])
        lo, hi = min(off.min(), rt.min()) - 0.05, max(off.max(), rt.max()) + 0.05
        ax.plot([lo, hi], [lo, hi], color=C['g'], ls='--', lw=1)
        ax.scatter(off, rt, color=C['a'], s=28)
        for s, x, y in zip(subs, off, rt):
            ax.annotate(str(s), (x, y), fontsize=7, xytext=(3, 2), textcoords='offset points')
        ax.set_xlabel(f'offline {metric}'); ax.set_ylabel(f'real-time {metric}')
        ax.set_title(f'{model}: offline vs real-time (per subject)', fontsize=10)
        ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fig_dir / 'offline_vs_realtime.png', dpi=150); plt.close(fig)

    # example traces: real-time Ridge-8, best / median / worst subject by r
    out = runs[('realtime', 'Ridge-8')]
    r = {s: S[('realtime', 'Ridge-8')][s]['r'] for s in subs}
    order = sorted(subs, key=r.get)
    picks = [('good', order[-1]), ('median', order[len(order) // 2]), ('poor', order[0])]
    fig, axs = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for ax, (tag, s) in zip(axs, picks):
        sess = np.unique(meta['session'][meta['subject'] == s])[0]
        m = meta['session'] == sess
        t = meta['t'][m] * 8 / 60
        ax.axvspan(0, CALIB_WINDOWS * 8 / 60, color=C['g'], alpha=0.2, label='calibration (unscored)')
        ax.plot(t, meta['perclos'][m], color=C['ink'], lw=1.2, label='true PERCLOS (left axis)')
        for th in (0.35, 0.70):
            ax.axhline(th, color=C['g'], ls=':', lw=1)
        ax.set_ylim(-0.05, 1.05); ax.set_ylabel('true PERCLOS')
        ax2 = ax.twinx()                     # prediction on its own scale: no labels used
        ax2.plot(t, out[m], color=C['b'], lw=1.4, label='Ridge-8 real-time output (right axis)')
        ax2.set_ylabel('model output', color=C['b']); ax2.tick_params(axis='y', colors=C['b'])
        if tag == 'good':
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8, ncol=3)
        ax.set_title(f'{tag}: subject {s} ({meta["session_name"][m][0]}), r = {r[s]:.2f}', fontsize=10)
    axs[-1].set_xlabel('time in session (min)')
    fig.tight_layout(); fig.savefig(fig_dir / 'realtime_traces.png', dpi=150); plt.close(fig)

    # confusion matrices (real-time), row-normalised
    mats = [(m, t) for m, t in [('LR-8', 'cls'), ('EmoCaps-8', 'cls'), ('EEGNet-17-cls', 'cls'),
                                ('Ridge-8', 'reg')] if ('realtime', m) in runs]
    fig, axs = plt.subplots(1, len(mats), figsize=(3.4 * len(mats), 3.3))
    for ax, (m, task) in zip(np.atleast_1d(axs), mats):
        p = output_to_pred(runs[('realtime', m)], task)
        cm = np.zeros((3, 3))
        np.add.at(cm, (meta['label'][mask], p[mask]), 1)
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{cmn[i, j]:.2f}', ha='center', va='center',
                        color='white' if cmn[i, j] > 0.5 else C['ink'], fontsize=9)
        ax.set_xticks(range(3), CLASS_NAMES, fontsize=8); ax.set_yticks(range(3), CLASS_NAMES, fontsize=8)
        ax.set_title(f'{m}' + (' (thresholded)' if task == 'reg' else ''), fontsize=9)
        ax.set_xlabel('predicted'); ax.set_ylabel('true')
    fig.tight_layout(); fig.savefig(fig_dir / 'confusion_realtime.png', dpi=150); plt.close(fig)


def leakage_figure(out_dir, L):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not L:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6))
    names = list(L)
    vals = [np.mean([v['acc'] for v in L[n].values()]) for n in names]
    cols = ['#dc2626' if 'random' in n else '#2563eb' for n in names]
    ax.barh(range(len(names)), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f'{v:.1%}', va='center', fontsize=9)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    ax.axvline(0.437, color='#9ca3af', ls='--', lw=1)
    ax.text(0.44, len(names) - 0.6, 'majority class 43.7%', fontsize=8, color='#6b7280')
    ax.set_xlim(0, 1); ax.set_xlabel('accuracy (same model, same data)')
    ax.set_title('Same model, same data: random 10-fold vs leave-one-subject-out', fontsize=10)
    fig.tight_layout(); fig.savefig(out_dir / 'figures' / 'leakage.png', dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- main
def collect(out_dir, exps, verbose=True):
    """Score every finished run. Returns dict with S[(mode, model)] = {subject: scores},
    runs (raw outputs), info (exp.json), L (leakage), legacy rows, meta, mask."""
    out_dir = Path(out_dir)
    meta = load_meta()
    main_mask = meta['t'] >= CALIB_WINDOWS
    S, runs, info, L, legacy = {}, {}, {}, {}, []
    for block, e in exps:
        if not (out_dir / e.name / 'predictions.npz').exists():
            if verbose:
                print(f'  (missing {e.name})')
            continue
        out, mask, inf = load_run(out_dir, e.name)
        sc = score_run(out, mask, e.task, meta)
        base = e.name.split('__', 1)[1]
        if block in ('main', 'scale', 'drift', 'p2', 'p4', 'p4_2', 'p7_ea', 'p7_fm', 'p7_calib', 'p8', 'p8_gpu', 'p9_fatigue'):
            S[(e.mode, base)] = sc; runs[(e.mode, base)] = out; info[(e.mode, base)] = inf
        elif block == 'leakage':
            L[base] = sc
        elif block == 'legacy':             # other blocks (e.g. p9_bw50) are analysed by their own step
            k = 'r' if e.task == 'reg' else 'macroF1'
            legacy.append({'run': e.name, 'metric': k, 'value': np.mean([v[k] for v in sc.values()]),
                           'expected (RESULTS.md 2026-11-18)': e.note})
    chance, major, mean = baselines(meta, main_mask)
    for mode in ('offline', 'realtime'):
        S[(mode, 'Chance')], S[(mode, 'Majority')], S[(mode, 'Mean')] = chance, major, mean
    # RMSE skill = 1 - RMSE / RMSE(predict the training mean), per subject (0 = no better than the mean)
    for (mode, n), sc in S.items():
        for subj, v in sc.items():
            if 'rmse' in v and n != 'Mean':
                v['skill'] = 1 - v['rmse'] / mean[subj]['rmse']
    return dict(S=S, runs=runs, info=info, L=L, legacy=legacy, meta=meta, mask=main_mask)


def report(out_dir, exps):
    out_dir = Path(out_dir)
    R = collect(out_dir, exps)
    S, runs, info, L, legacy, meta, main_mask = (R[k] for k in
                                                 ('S', 'runs', 'info', 'L', 'legacy', 'meta', 'mask'))

    # per-subject long table
    long = [{'mode': m, 'model': n, 'subject': s, **v} for (m, n), d in S.items() for s, v in d.items()]
    pd.DataFrame(long).to_csv(out_dir / 'per_subject.csv', index=False)

    lines = [f'# Results tables ({out_dir.name})', '',
             'Leave-one-subject-out, 21 folds, n = 21 subjects. Values: mean ± SD across subjects '
             '[95% subject-bootstrap CI]. Scored windows: all except the first 38 of each session '
             '(the calibration period), identical for offline and real-time. '
             'Regression models are also scored as 3-class by thresholding at 0.35 / 0.70.', '']
    order = ['Chance', 'Majority', 'Mean', 'LR-8', 'LR-17', 'LR-nested8', 'EmoCaps-8', 'EEGNet-8-cls',
             'EEGNet-17-cls', 'Ridge-8', 'Ridge-17', 'Ridge-nested8', 'EEGNet-8-reg', 'EEGNet-17-reg',
             *SCALE_MODELS, 'EmoCaps-8-reg', 'EEGNet-8-reg-ctx3']
    for mode, title in (('offline', 'Offline (de_LDS / zero-phase filtering, whole-session normalisation)'),
                        ('realtime', 'Real-time (per-window features, causal filtering, 5-min unlabeled '
                                     'calibration, causal EMA)')):
        lines += [f'## {title}', '',
                  'Regression columns: r ignores offset and scale; CCC = Lin concordance; skill = 1 - RMSE / '
                  'RMSE(training mean); sdratio = SD(pred) / SD(true) per subject; bias = mean(pred - true). '
                  '*-selRMSE / *-selCCC: lambda and EMA alpha chosen by RMSE / CCC instead of r; *-VM: '
                  'label-free variance matching learnt on the training subjects.', '',
                  '| model | ' + ' | '.join(CLS_METRICS + REG_METRICS) + ' |',
                  '|---|' + '---|' * (len(CLS_METRICS) + len(REG_METRICS))]
        for n in order:
            if (mode, n) not in S:
                continue
            d = S[(mode, n)]
            cells = [fmt([v[k] for v in d.values()]) if k in next(iter(d.values())) else ''
                     for k in CLS_METRICS + REG_METRICS]
            n = f'{n} (predict training mean)' if n == 'Mean' else n
            lines.append(f'| {n} | ' + ' | '.join(cells) + ' |')
        lines.append('')

    # chosen settings (all by inner CV on training subjects)
    lines += ['## Settings chosen by the inner CV (per fold)', '',
              '| mode | model | EMA alpha (counts) | hyper-parameter / epochs (counts) |', '|---|---|---|---|']
    for (mode, n), inf in sorted(info.items()):
        f = inf['folds'].values()
        al = pd.Series([x.get('alpha') for x in f]).value_counts().sort_index()
        hp = pd.Series([json.dumps(x['hp']) if 'hp' in x else (x.get('epochs') if 'epochs' in x else '-')
                        for x in f]).value_counts()
        lines.append(f'| {mode} | {n} | ' + ', '.join(f'{k}: {v}' for k, v in al.items()) + ' | '
                     + ', '.join(f'{k}: {v}' for k, v in hp.items()) + ' |')
    lines.append('')

    nested_path = out_dir / 'nested_channels.json'
    if nested_path.exists():
        nc = json.loads(nested_path.read_text())
        cnt = pd.Series([c for v in nc.values() for c in v['channels']]).value_counts()
        lines += ['## Nested channel selection', '',
                  'Channels picked inside each outer fold from its 20 training subjects '
                  '(how many of the 21 folds picked each channel):', '',
                  ', '.join(f'{c} {k}' for c, k in cnt.items()), '']

    T = run_tests(S)
    T.to_csv(out_dir / 'tests.csv', index=False)
    lines += ['## Paired tests (Wilcoxon signed-rank, Holm within family × metric)', '',
              '| family | metric | A | B | mean A | mean B | A better / B better | p | p (Holm) |',
              '|---|---|---|---|---|---|---|---|---|']
    for _, r in T.iterrows():
        lines.append(f"| {r.family} | {r.metric} | {r.A} | {r.B} | {r.mean_A:.3f} | {r.mean_B:.3f} | "
                     f"{r.A_better} / {r.B_better} | {r.p:.2g} | {r.p_holm:.2g} |")
    lines.append('')

    if L:
        lines += ['## Data leakage demonstration (offline LR-8 / EmoCaps-8, fixed settings, all windows)', '',
                  '| run | acc | macroF1 |', '|---|---|---|']
        for n, d in L.items():
            lines.append(f"| {n} | {fmt([v['acc'] for v in d.values()])} | "
                         f"{fmt([v['macroF1'] for v in d.values()])} |")
        lines.append('')
    if legacy:
        lines += ['## Reproduction of RESULTS.md (2026-11-18)', '', '| run | metric | value | expected |',
                  '|---|---|---|---|']
        lines += [f"| {x['run']} | {x['metric']} | {x['value']:.3f} | {x['expected (RESULTS.md 2026-11-18)']} |"
                  for x in legacy]
        lines.append('')
    (out_dir / 'tables.md').write_text('\n'.join(lines), encoding='utf-8')

    if ('realtime', 'Ridge-8') in S:
        figures(out_dir, S, runs, meta, main_mask)
    (out_dir / 'figures').mkdir(exist_ok=True)
    leakage_figure(out_dir, L)
    print(f'report -> {out_dir / "tables.md"}')
    return S, T
