"""
P9-F (2026-12-01, second mock review M4): learning curve over the number of training subjects -- would the deep models
win with more subjects?

  python run_all.py lcurve --date 2026-11-23 --part fast      Ridge, fixed index, CBraMod probes (CPU)
  python run_all.py lcurve --date 2026-11-23 --part deep      EEG-Conformer (GPU; draw 0 first, --draws 3 for all)
  python run_all.py lcurve --date 2026-11-23 --part analyse   -> runs/<date>/lc/lc_*.csv, lc.md
  python run_all.py paper                                     -> figures/learning_curve.pdf, generated/tab_learning_curve.tex,
                                                                 generated/lc.tex (macros \\lc{key})
Protocol (fixed before running): the outer leave-one-subject-out split is unchanged (SEED-VIG 21 folds, Cao 2019 27
folds). In every fold the training set is reduced to n subjects drawn at random (vig.splits.subsample_train: the draw
depends only on the test subject, n and the draw index, so all models of a dataset see the same people), then the
unchanged protocol runs on them (inner group CV with min(4, n) folds, calibration, causal EMA). Real time, regression.
  SEED-VIG n in {5, 10, 15, 20}, Cao 2019 n in {5, 10, 15, 20, 26}; 3 draws per n; the full training set (n = 20 /
  26) has a single draw = the existing runs.
  Models: Ridge-8, Index-8 (fixed spectral index z(theta) + z(alpha) - z(gamma), no learning: flat by construction),
  EEG-Conformer-8, CBraMod probe on 8 and on all electrodes (17 SEED-VIG / 30 Cao); Cao uses our eight electrodes.
Metrics per test subject: r with the label (primary); CCC and RMSE after variance matching, applied the same way to
every model after the fact (P8 symmetric VM, pooled SDs: each subject's output mapped with the mean / SD of the other
test subjects' outputs and labels of the same run). Per (model, n) the per-subject values are first averaged over the
draws. Tests: for each dataset, n and metric, Ridge-8 vs each other model, paired Wilcoxon, Holm within the family
(dataset, n, metric); the gain from n = 10 to n = 20 of each model vs that of Ridge-8 (per-subject paired difference
of the gains), Wilcoxon, Holm within the dataset.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import bootstrap_ci, ccc, holm, paired_wilcoxon, pearson

NS = {'seedvig': (5, 10, 15, 20), 'cao': (5, 10, 15, 20, 26)}
NFULL = {'seedvig': 20, 'cao': 26}
DRAWS = 3
# label -> (SEED-VIG existing run, Cao existing run)
MODELS = ['Ridge-8', 'Index-8', 'Conformer-8', 'Probe-8', 'Probe-all']
LABEL = {'Ridge-8': 'Ridge-8', 'Index-8': 'Fixed index', 'Conformer-8': 'EEG-Conformer-8', 'Probe-8': 'CBraMod probe-8',
         'Probe-all': 'CBraMod probe, all electrodes'}
SEED_RUN = {'Ridge-8': 'Ridge-8', 'Index-8': 'Index-8', 'Conformer-8': 'Conformer-8-reg', 'Probe-8': 'CBraModLP-8-reg',
            'Probe-all': 'CBraModLP-17-reg'}
CAO_RUN = {'Ridge-8': 'Ridge-ours8', 'Index-8': 'Index-ours8', 'Conformer-8': 'Conformer-ours8-reg',
           'Probe-8': 'Probe-ours8-reg', 'Probe-all': 'Probe-all30-reg'}
DEEP = {'Conformer-8'}


def _seed_exp(m, n, d):
    from .experiment import Exp
    base = dict(task='reg', mode='realtime')
    ex = {'n_train': n, 'draw': d}
    if m == 'Ridge-8':
        return Exp(name=f'realtime__Ridge-8-n{n}-d{d}', model='linear', channels='greedy8', extra=ex, **base)
    if m == 'Index-8':
        return Exp(name=f'realtime__Index-8-n{n}-d{d}', model='index', channels='greedy8',
                   extra={**ex, 'weights': [1, 1, 0, -1]}, **base)
    if m == 'Conformer-8':
        return Exp(name=f'realtime__Conformer-8-reg-n{n}-d{d}', model='conformer', channels='greedy8', extra=ex, **base)
    if m == 'Probe-8':
        return Exp(name=f'realtime__CBraModLP-8-reg-n{n}-d{d}', model='linear', channels='greedy8',
                   extra={**ex, 'emb': 'cbramod'}, **base)
    return Exp(name=f'realtime__CBraModLP-17-reg-n{n}-d{d}', model='linear', channels='all17',
               extra={**ex, 'emb': 'cbramod'}, **base)


def _cao_exp(m, n, d):
    from .cao_bench import CaoExp
    ex = {'n_train': n, 'draw': d} if n is not None else {}
    sfx = f'-n{n}-d{d}' if n is not None else ''
    if m == 'Ridge-8':
        return CaoExp(f'realtime__Ridge-ours8{sfx}', 'linear', 'reg', 'ours8', 'realtime', 'lc', extra=ex)
    if m == 'Index-8':
        return CaoExp(f'realtime__Index-ours8{sfx}', 'index', 'reg', 'ours8', 'realtime', 'lc',
                      extra={**ex, 'weights': [1, 1, 0, -1]})
    if m == 'Conformer-8':
        return CaoExp(f'realtime__Conformer-ours8-reg{sfx}', 'conformer', 'reg', 'ours8', 'realtime', 'lc', extra=ex)
    if m == 'Probe-8':
        return CaoExp(f'realtime__Probe-ours8-reg{sfx}', 'probe', 'reg', 'ours8', 'realtime', 'lc', extra=ex)
    return CaoExp(f'realtime__Probe-all30-reg{sfx}', 'probe', 'reg', 'all30', 'realtime', 'lc', extra=ex)


def _dirs(out_dir):
    out_dir = Path(out_dir)
    return out_dir / 'lc' / 'seedvig', out_dir / 'lc' / 'cao'


def _jobs(part, draws):
    """(dataset, model, n, draw); the deep part goes draw by draw (all n of draw 0 first)."""
    J = []
    models = [m for m in MODELS if (m in DEEP) == (part == 'deep')]
    for d in range(draws):
        for ds in ('seedvig', 'cao'):
            for n in NS[ds]:
                if n == NFULL[ds]:
                    continue
                for m in models:
                    J.append((ds, m, n, d))
    if part == 'fast':                                    # Cao has no full-data fixed-index run yet
        J.append(('cao', 'Index-8', None, 0))
    return J


def run_lcurve(out_dir, part='fast', draws=None, log=print):
    from .cao_bench import _lock
    from .cao_bench import run as cao_run
    from .experiment import run as seed_run
    sd, cd = _dirs(out_dir)
    sd.mkdir(parents=True, exist_ok=True)
    cd.mkdir(parents=True, exist_ok=True)
    draws = draws or (1 if part == 'deep' else DRAWS)
    for ds, m, n, d in _jobs(part, draws):
        if ds == 'seedvig':
            e, root, runner = _seed_exp(m, n, d), sd, seed_run
        elif n is None:                                    # full-data Cao index -> next to the other Cao runs
            e, root, runner = _cao_exp(m, None, 0), Path(out_dir) / 'cao', cao_run
        else:
            e, root, runner = _cao_exp(m, n, d), cd, cao_run
        if (root / e.name / 'predictions.npz').exists():
            continue
        if not _lock(root / e.name):
            log(f'skip {ds} {e.name} (running elsewhere)')
            continue
        t0 = time.time()
        try:
            log(f'=== lc {ds}: {e.name}')
            runner(e, root, None, log) if ds == 'cao' else runner(e, root, log=log)
        finally:
            (root / e.name / 'lock').unlink(missing_ok=True)
        log(f'=== lc {ds}: {e.name} done ({time.time() - t0:.0f}s)')


# ----------------------------------------------------------------------------- analysis
def _meta(ds):
    if ds == 'seedvig':
        from .constants import CALIB_WINDOWS
        from .data import load_meta
        m = load_meta()
        return m['perclos'].astype(float), m['subject'], m['t'] >= CALIB_WINDOWS
    from .cao_data import CALIB, load_meta
    m = load_meta()
    y = m['perclos'].astype(float)
    return y, m['subject'], np.isfinite(y) & (m['t'] >= CALIB)


def _scores(o, y, subj, mask):
    """per subject: r of the output; CCC / RMSE after symmetric (pooled) variance matching"""
    subs = np.unique(subj[mask])
    res = {}
    for s in subs:
        m = mask & (subj == s)
        oth = mask & (subj != s)
        z = y[oth].mean() + y[oth].std() / o[oth].std() * (o[m] - o[oth].mean())
        res[int(s)] = dict(r=pearson(o[m], y[m]), ccc=ccc(z, y[m]), rmse=float(np.sqrt(np.mean((z - y[m]) ** 2))))
    return res


def _run_path(out_dir, ds, m, n, d):
    out_dir = Path(out_dir)
    sd, cd = _dirs(out_dir)
    if n == NFULL[ds]:
        return (out_dir / f'realtime__{SEED_RUN[m]}') if ds == 'seedvig' else (out_dir / 'cao' / f'realtime__{CAO_RUN[m]}')
    e = _seed_exp(m, n, d) if ds == 'seedvig' else _cao_exp(m, n, d)
    return (sd if ds == 'seedvig' else cd) / e.name


def collect(out_dir):
    rows = []
    for ds in ('seedvig', 'cao'):
        y, subj, mask = _meta(ds)
        for m in MODELS:
            for n in NS[ds]:
                for d in (range(1) if n == NFULL[ds] else range(DRAWS)):
                    f = _run_path(out_dir, ds, m, n, d) / 'predictions.npz'
                    if not f.exists():
                        continue
                    o = np.load(f)['out'].astype(float)
                    for s, v in _scores(o, y, subj, mask).items():
                        rows.append(dict(dataset=ds, model=m, n=n, draw=d, subject=s, **v))
    return pd.DataFrame(rows)


def analyse(out_dir):
    out_dir = Path(out_dir)
    D = collect(out_dir)
    od = out_dir / 'lc'
    od.mkdir(exist_ok=True)
    D.to_csv(od / 'lc_subjects_draws.csv', index=False)
    P = D.groupby(['dataset', 'model', 'n', 'subject'])[['r', 'ccc', 'rmse']].mean().reset_index()
    nd = D.groupby(['dataset', 'model', 'n']).draw.nunique().rename('draws')
    S = []
    for (ds, m, n), g in P.groupby(['dataset', 'model', 'n']):
        row = dict(dataset=ds, model=m, n=n, n_subjects=len(g), draws=int(nd.loc[(ds, m, n)]))
        for mt in ('r', 'ccc', 'rmse'):
            lo, hi = bootstrap_ci(g[mt].values)
            row.update({mt: g[mt].mean(), f'{mt}_lo': lo, f'{mt}_hi': hi})
        S.append(row)
    S = pd.DataFrame(S)
    S.to_csv(od / 'lc_summary.csv', index=False)
    T = []
    for ds in ('seedvig', 'cao'):
        for n in NS[ds]:
            for mt in ('r', 'ccc', 'rmse'):
                ref = P[(P.dataset == ds) & (P.model == 'Ridge-8') & (P.n == n)].set_index('subject')[mt]
                fam = []
                for m in MODELS[1:]:
                    g = P[(P.dataset == ds) & (P.model == m) & (P.n == n)].set_index('subject')[mt]
                    k = ref.index.intersection(g.index)
                    if len(k) < 5:
                        continue
                    fam.append(dict(dataset=ds, n=n, metric=mt, model=m, ridge=ref.loc[k].mean(), value=g.loc[k].mean(),
                                    ridge_better=int(((ref.loc[k] > g.loc[k]) if mt != 'rmse' else (ref.loc[k] < g.loc[k])).sum()),
                                    n_subj=len(k), p=paired_wilcoxon(ref.loc[k].values, g.loc[k].values)))
                for x, q in zip(fam, holm([f['p'] for f in fam])):
                    x['p_holm'] = float(q)
                T += fam
    T = pd.DataFrame(T)
    T.to_csv(od / 'lc_tests.csv', index=False)
    G = []
    for ds in ('seedvig', 'cao'):
        def gain(m):
            a = P[(P.dataset == ds) & (P.model == m) & (P.n == 10)].set_index('subject').r
            b = P[(P.dataset == ds) & (P.model == m) & (P.n == 20)].set_index('subject').r
            return (b - a).dropna()
        gr = gain('Ridge-8')
        fam = []
        for m in MODELS:
            g = gain(m)
            if not len(g):
                continue
            row = dict(dataset=ds, model=m, gain=g.mean(), gain_lo=bootstrap_ci(g.values)[0], gain_hi=bootstrap_ci(g.values)[1],
                       p_gain=paired_wilcoxon(g.values, np.zeros(len(g))))
            if m != 'Ridge-8' and len(gr):
                k = g.index.intersection(gr.index)
                row.update(diff_vs_ridge=float((g.loc[k] - gr.loc[k]).mean()),
                           p_vs_ridge=paired_wilcoxon(g.loc[k].values, gr.loc[k].values))
                fam.append(row)
            G.append(row)
        ph = holm([r['p_vs_ridge'] for r in fam]) if fam else []
        for r, q in zip(fam, ph):
            r['p_vs_ridge_holm'] = float(q)
    G = pd.DataFrame(G)
    G.to_csv(od / 'lc_gain.csv', index=False)
    md = ['# P9-F: learning curve over the number of training subjects (real time, regression)\n',
          S.to_markdown(index=False, floatfmt='.3f'), '', '## Ridge-8 vs each model (Holm within dataset x n x metric)\n',
          T.to_markdown(index=False, floatfmt='.3g'), '', '## Gain in r from n = 10 to n = 20\n',
          G.to_markdown(index=False, floatfmt='.3g'), '']
    (od / 'lc.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n'.join(md))
    return S, T, G


# ----------------------------------------------------------------------------- paper assets
def lc_assets(out_dir, gen, fig_dir, plt, col):
    od = Path(out_dir) / 'lc'
    if not (od / 'lc_summary.csv').exists():
        print('  P9-F: no lc_summary.csv (python run_all.py lcurve --part analyse) -- learning curve skipped')
        return
    from .paper import fmt_p
    S, T, G = (pd.read_csv(od / f) for f in ('lc_summary.csv', 'lc_tests.csv', 'lc_gain.csv'))
    M = {}
    for r in S.itertuples():
        for mt in ('r', 'ccc', 'rmse'):
            M[f'{r.dataset}@{r.model}@{r.n}@{mt}'] = f'{getattr(r, mt):.3f}'
        M[f'{r.dataset}@{r.model}@{r.n}@draws'] = str(r.draws)
    for r in T.itertuples():
        M[f'{r.dataset}@p@{r.model}@{r.n}@{r.metric}'] = fmt_p(r.p_holm)
    for r in G.itertuples():
        M[f'{r.dataset}@gain@{r.model}@r'] = f'{r.gain:+.3f}'
        if isinstance(getattr(r, 'p_vs_ridge_holm', None), float) and np.isfinite(r.p_vs_ridge_holm):
            M[f'{r.dataset}@pgain@{r.model}@r'] = fmt_p(r.p_vs_ridge_holm)
    lines = ['% generated by vig/lcurve.py -- do not edit', r'\makeatletter']
    lines += [f'\\expandafter\\def\\csname lc@{k}\\endcsname{{{v}}}' for k, v in sorted(M.items())]
    lines += [r'\makeatother',
              r'\providecommand{\lc}[1]{\ifcsname lc@#1\endcsname\csname lc@#1\endcsname\else\textbf{??}\fi}']
    (Path(gen) / 'lc.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    # table: r per n (bold: Holm p < 0.05 against Ridge-8 at that n), gain 10 -> 20
    body = []
    for ds, lab in (('seedvig', 'SEED-VIG (PERCLOS)'), ('cao', 'Driving dataset (log RT)')):
        ns = NS[ds]
        body.append(r'\multicolumn{' + str(len(NS['cao']) + 2) + r'}{l}{\textit{' + lab + r'}} \\')
        for m in MODELS:
            cells = []
            for n in NS['cao']:
                x = S[(S.dataset == ds) & (S.model == m) & (S.n == n)]
                if n not in ns or not len(x):
                    cells.append('--' if n in ns else '')
                    continue
                c = f'{x.r.iloc[0]:.3f}'
                t = T[(T.dataset == ds) & (T.model == m) & (T.n == n) & (T.metric == 'r')]
                if len(t) and t.p_holm.iloc[0] < 0.05:
                    c += r'$^{*}$'
                cells.append(c)
            g = G[(G.dataset == ds) & (G.model == m)]
            gc = f'{g.gain.iloc[0]:+.3f}' if len(g) else '--'
            body.append(f'\\quad {LABEL[m]} & ' + ' & '.join(cells) + f' & {gc} \\\\')
    head = (r'Model & ' + ' & '.join(f'$n={n}$' for n in NS['cao']) + r' & Gain $n$ 10$\to$20 \\')
    tab = [r'\begin{tabular}{l' + 'c' * len(NS['cao']) + 'c}', r'\toprule', head, r'\midrule'] + body + \
          [r'\bottomrule', r'\end{tabular}']
    (Path(gen) / 'tab_learning_curve.tex').write_text('\n'.join(tab) + '\n', encoding='utf-8')
    # figure
    colors = {'Ridge-8': col['rt'], 'Index-8': col['muted'], 'Conformer-8': col['red'], 'Probe-8': col['green'],
              'Probe-all': col['amber']}
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.7), sharey=False)
    for ax, (ds, ttl) in zip(axs, (('seedvig', '(a) SEED-VIG, PERCLOS'), ('cao', '(b) Driving dataset, log RT'))):
        for m in MODELS:
            x = S[(S.dataset == ds) & (S.model == m)].sort_values('n')
            if not len(x):
                continue
            ax.plot(x.n, x.r, marker='o', ms=3, lw=1.2, color=colors[m], label=LABEL[m],
                    ls='--' if m == 'Index-8' else '-')
            ax.fill_between(x.n, x.r_lo, x.r_hi, color=colors[m], alpha=0.12, lw=0)
        ax.set_xticks(NS[ds]); ax.tick_params(labelsize=7)
        ax.set_xlabel('training subjects $n$', fontsize=7.5); ax.set_title(ttl, fontsize=8)
        ax.grid(axis='x', visible=False)
    axs[0].set_ylabel('real-time $r$ (mean, 95% CI)', fontsize=7.5)
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=6.5, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(Path(fig_dir) / 'learning_curve.pdf'); plt.close(fig)
