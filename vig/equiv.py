"""
P6-1: equivalence / non-inferiority of the linear models against the deep and pretrained models (SEED-VIG, 21 subjects).

"Overlapping confidence intervals" is not "equally good". For each main comparison this reports the per-subject paired
difference, its 95 % subject-bootstrap interval (10 000 resamples), a paired TOST (two one-sided t-tests) against the
margins below, a one-sided non-inferiority test (the linear model is not worse by more than the margin), and the
smallest margin for which equivalence could be claimed (largest absolute bound of the paired 90 % t interval).

  * difference d = linear - deep for r, CCC, macro-F1, balanced accuracy, and deep - linear for RMSE, so d > 0 always
    means "the linear model is better";
  * margins (chosen AFTER the results were known; the paper must say so, and the smallest claimable margin is reported
    so that readers can apply their own): r 0.05, CCC 0.05, RMSE 0.01, macro-F1 0.05, balanced accuracy 0.05;
  * comparisons: Ridge-8 vs. each 8-electrode deep regressor (r, CCC, RMSE); LR-8 and Ridge-8 + VM (thresholded at
    0.35 / 0.70) vs. each 8-electrode deep classifier (macro-F1, balanced accuracy); real time and offline;
  * Holm over the deep models within each mode x reference x metric (reported next to the raw p).

Written by `python run_all.py paper` (tab_equiv.tex, figures/equiv.pdf, generated/equiv.tex) and to runs/<date>/equiv.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import holm

MARGIN = {'r': 0.05, 'ccc': 0.05, 'rmse': 0.01, 'macroF1': 0.05, 'balAcc': 0.05}
DEEP = [('EEGNet', 'EEGNet-8'), ('ShallowConvNet', 'Shallow-8'), ('EEG-Conformer', 'Conformer-8'),
        ('CBraMod FT', 'CBraMod-8'), ('LaBraM FT', 'LaBraM-8'),
        # P9-M fatigue / vigilance networks (Holm over the 7 deep models within mode x reference x metric)
        ('VIGNet', 'VIGNet-8'), ('InterpretableCNN', 'ICNN-8')]
REG_REF = 'Ridge-8'
CLS_REFS = ['LR-8', 'Ridge-8-VM']
MLAB = {'r': '$r$', 'ccc': 'CCC', 'rmse': 'RMSE', 'macroF1': 'macro-F1', 'balAcc': 'bal.\\ acc.'}
N_BOOT = 10000


def paired(a, b, metric, seed=0):
    """a: linear, b: deep, per-subject dicts. -> dict of statistics for d (positive = linear better)."""
    keys = sorted(set(a) & set(b))
    xa = np.array([a[k][metric] for k in keys]); xb = np.array([b[k][metric] for k in keys])
    d = (xb - xa) if metric == 'rmse' else (xa - xb)
    n, m, sd = len(d), d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    rng = np.random.default_rng(seed)
    bm = rng.choice(d, (N_BOOT, n)).mean(1)
    tq = stats.t.ppf(0.95, n - 1)
    lo90, hi90 = m - tq * se, m + tq * se
    mar = MARGIN[metric]
    p_lo = 1 - stats.t.cdf((m + mar) / se, n - 1)          # H0: d <= -margin (linear worse by >= margin)
    p_hi = stats.t.cdf((m - mar) / se, n - 1)              # H0: d >= +margin
    return dict(n=n, mean_lin=float(xa.mean()), mean_deep=float(xb.mean()), diff=float(m),
                ci_lo=float(np.percentile(bm, 2.5)), ci_hi=float(np.percentile(bm, 97.5)),
                ci90_lo=float(lo90), ci90_hi=float(hi90), margin=mar,
                min_margin=float(max(abs(lo90), abs(hi90))),
                p_tost=float(max(p_lo, p_hi)), p_noninf=float(p_lo),
                p_wilcoxon=float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)


def equivalence_table(S):
    rows = []
    for mode in ('realtime', 'offline'):
        for metric in ('r', 'ccc', 'rmse'):
            for lab, base in DEEP:
                b = S.get((mode, base + '-reg')); a = S.get((mode, REG_REF))
                if a is None or b is None:
                    continue
                rows.append(dict(mode=mode, metric=metric, reference=REG_REF, model=lab, run=base + '-reg',
                                 **paired(a, b, metric)))
        for ref in CLS_REFS:
            for metric in ('macroF1', 'balAcc'):
                for lab, base in DEEP:
                    b = S.get((mode, base + '-cls')); a = S.get((mode, ref))
                    if a is None or b is None or metric not in next(iter(a.values())):
                        continue
                    rows.append(dict(mode=mode, metric=metric, reference=ref, model=lab, run=base + '-cls',
                                     **paired(a, b, metric)))
    E = pd.DataFrame(rows)
    for col in ('p_tost', 'p_noninf'):
        E[col + '_holm'] = np.nan
        for _, g in E.groupby(['mode', 'reference', 'metric']):
            E.loc[g.index, col + '_holm'] = holm(g[col].to_numpy())
    return E


def _cell(r):
    mark = r'$^{\dagger}$' if r.p_tost_holm < 0.05 else (r'$^{\ddagger}$' if r.p_noninf_holm < 0.05 else '')
    return f"{r['diff']:+.3f}{mark} ({r['min_margin']:.3f})"


def equiv_assets(S, gen, fig_dir, plt, col, out_dir=None):
    E = equivalence_table(S)
    if E.empty:
        return E
    if out_dir is not None:
        E.to_csv(Path(out_dir) / 'equiv.csv', index=False)
    # macros \eqv{mode}{reference}{run}{metric}{field}
    L = ['\\makeatletter']
    for r in E.itertuples():
        for f in ('diff', 'ci_lo', 'ci_hi', 'min_margin', 'margin', 'mean_lin', 'mean_deep'):
            L.append(f'\\expandafter\\def\\csname eqv@{r.mode}@{r.reference}@{r.run}@{r.metric}@{f}\\endcsname'
                     f'{{{getattr(r, f):.3f}}}')
        for f in ('p_tost', 'p_noninf', 'p_tost_holm', 'p_noninf_holm'):
            from .paper import fmt_p
            L.append(f'\\expandafter\\def\\csname eqv@{r.mode}@{r.reference}@{r.run}@{r.metric}@{f}\\endcsname'
                     f'{{{fmt_p(getattr(r, f))}}}')
    n_eq = E[E['mode'] == 'realtime']
    L.append(f'\\expandafter\\def\\csname eqv@n@rt@equiv\\endcsname{{{int((n_eq.p_tost_holm < 0.05).sum())}}}')
    L.append(f'\\expandafter\\def\\csname eqv@n@rt@noninf\\endcsname{{{int((n_eq.p_noninf_holm < 0.05).sum())}}}')
    L.append(f'\\expandafter\\def\\csname eqv@n@rt@all\\endcsname{{{len(n_eq)}}}')
    L += ['\\makeatother', r'\newcommand{\eqv}[5]{\ifcsname eqv@#1@#2@#3@#4@#5\endcsname'
          r'\csname eqv@#1@#2@#3@#4@#5\endcsname\else\textbf{??}\fi}',
          r'\newcommand{\eqvn}[1]{\csname eqv@n@rt@#1\endcsname}']
    (Path(gen) / 'equiv.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
    # table: rows = mode x deep model; columns = metric x reference
    cols = [('r', REG_REF), ('ccc', REG_REF), ('rmse', REG_REF), ('macroF1', 'LR-8'), ('balAcc', 'LR-8'),
            ('macroF1', 'Ridge-8-VM'), ('balAcc', 'Ridge-8-VM')]
    head = (r'Mode & Deep model & \multicolumn{3}{c}{vs.\ Ridge-8} & \multicolumn{2}{c}{vs.\ LR-8} & '
            r'\multicolumn{2}{c}{vs.\ Ridge-8 + VM} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}'
            '\n & & ' + ' & '.join(MLAB[m] for m, _ in cols))
    body = [r'\begin{tabular}{ll' + 'c' * len(cols) + '}', r'\toprule', head + r' \\', r'\midrule']
    for mode, ml in (('realtime', 'Real time'), ('offline', 'Offline')):
        for i, (lab, base) in enumerate(DEEP):
            cells = []
            for m, ref in cols:
                g = E[(E['mode'] == mode) & (E.metric == m) & (E.reference == ref) & (E.model == lab)]
                cells.append(_cell(g.iloc[0]) if len(g) else '--')
            body.append(f'{ml if i == 0 else ""} & {lab} & ' + ' & '.join(cells) + r' \\')
        if mode == 'realtime':
            body.append(r'\midrule')
    body += [r'\bottomrule', r'\end{tabular}']
    (Path(gen) / 'tab_equiv.tex').write_text('\n'.join(body) + '\n', encoding='utf-8')
    # forest plot (P9: 6.5 in wide for the supplement's text width, two rows, tick labels only on the left panel of a row)
    from matplotlib.ticker import MaxNLocator
    nd = len(DEEP)                     # P9-M: height grows with the number of deep models (5 -> 8)
    fig = plt.figure(figsize=(6.5, 1.6 + 0.76 * nd))
    outer = fig.add_gridspec(2, 1, height_ratios=[nd, 2 * nd], hspace=0.42 * 5 / nd + 0.1)
    top = outer[0].subgridspec(1, 3, wspace=0.12)
    bot = outer[1].subgridspec(1, 3, wspace=0.12, width_ratios=[1, 1, 0.62])
    panels = [(fig.add_subplot(top[0, k]), m, k == 0) for k, m in enumerate(['r', 'ccc', 'rmse'])]
    panels += [(fig.add_subplot(bot[0, k]), m, k == 0) for k, m in enumerate(['macroF1', 'balAcc'])]
    for ax, m, first in panels:
        g = E[E.metric == m]
        labels, y = [], 0
        for ref in ([REG_REF] if m in ('r', 'ccc', 'rmse') else CLS_REFS):
            for lab, _ in DEEP:
                for mode, c, off in (('realtime', col['rt'], -0.15), ('offline', col['off'], 0.15)):
                    rr = g[(g['mode'] == mode) & (g.reference == ref) & (g.model == lab)]
                    if len(rr):
                        r_ = rr.iloc[0]
                        ax.plot([r_['ci_lo'], r_['ci_hi']], [y + off] * 2, color=c, lw=1.4)
                        ax.plot(r_['diff'], y + off, 'o', color=c, ms=3.5,
                                label=(mode.replace('realtime', 'real time') if (y == 0 and m == 'r') else None))
                labels.append(lab if ref == REG_REF else ('vs LR-8: ' if ref == 'LR-8' else 'vs Ridge-8+VM: ') + lab)
                y += 1
        ax.axvspan(-MARGIN[m], MARGIN[m], color=col['grid'], zorder=0)
        ax.axvline(0, color=col['muted'], lw=0.8)
        ax.set_yticks(range(len(labels)), labels if first else [''] * len(labels), fontsize=7.5)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_title(MLAB[m].replace('$', '').replace('\\ ', ' ').replace('\\', ''), fontsize=9)
        ax.set_xlabel('linear $-$ deep' if m != 'rmse' else 'deep $-$ linear', fontsize=7.5)
        ax.grid(axis='y', visible=False)
        ax.xaxis.set_major_locator(MaxNLocator(3)); ax.tick_params(axis='x', labelsize=7.5)
    h, l_ = panels[0][0].get_legend_handles_labels()
    lg = fig.add_subplot(bot[0, 2]); lg.axis('off')
    from matplotlib.patches import Patch
    lg.legend(h + [Patch(color=col['grid'])], l_ + ['equivalence\nmargin'], frameon=False, fontsize=7.5, loc='center left', borderaxespad=0.2)
    fig.subplots_adjust(left=0.31, right=0.985, top=0.95, bottom=0.08)
    fig.savefig(Path(fig_dir) / 'equiv.pdf'); plt.close(fig)
    return E
