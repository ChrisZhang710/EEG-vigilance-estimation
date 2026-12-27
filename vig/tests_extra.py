"""
P9: every paired test of the additional analyses (P4, P7, P8) in one supplementary table, with the uncorrected and the
Holm-adjusted p (Holm within the family named in the first column, as computed where the test was run).

  written by `python run_all.py paper` -> report/generated/tab_tests_extra.tex (longtable)

Sources (runs/<date>/): tests.csv (families starting with P4 / P7 / P8), alarm_tests.csv (family P4-1),
p8_alarm_tests.csv, p8_symvm_tests.csv, p7_artefact_tests.csv (uncorrected, descriptive: no Holm p).
"""
from pathlib import Path

import numpy as np
import pandas as pd

MET = {'macroF1': 'macro-F1', 'balAcc': r'bal.\ acc.', 'r': '$r$', 'ccc': 'CCC', 'rmse': 'RMSE', 'acc': 'accuracy',
       'det_rate': 'detect.', 'fa_h': 'FA/h', 'skill': 'skill', 'sdratio': r'$\sigma$ ratio'}


def _rows(out_dir):
    out_dir = Path(out_dir)
    R = []
    if not (out_dir / 'tests.csv').exists():         # written by `python run_all.py report`
        return pd.DataFrame()
    T = pd.read_csv(out_dir / 'tests.csv')
    T = T[T.family.str.match(r'P[478] ')]
    order = list(dict.fromkeys(T.family))
    for fam in sorted(order, key=lambda f: (f[:2], order.index(f))):
        for r in T[T.family == fam].itertuples():
            R.append(dict(family=fam, metric=r.metric, A=r.A, B=r.B, mean_A=r.mean_A, mean_B=r.mean_B,
                          wins=f'{r.A_better}/{r.B_better}', p=r.p, p_holm=r.p_holm))
    f = out_dir / 'alarm_tests.csv'
    if f.exists():
        A = pd.read_csv(f)
        A = A[A.family == 'P4-1']
        for r in A.itertuples():
            ev = 'PERCLOS $\\geq$ 0.70' if r.events == 'abs' else 'baseline + 0.30'
            R.append(dict(family=f'P4 alarms ({ev}), real-time', metric=r.metric, A=r.A, B=r.B, mean_A=r.mean_A,
                          mean_B=r.mean_B, wins='', p=r.p, p_holm=r.p_holm))
    f = out_dir / 'p8_alarm_tests.csv'
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            R.append(dict(family='P8 alarms vs Ridge-8 relative, real-time', metric=r.metric, A='Ridge-8, relative',
                          B=r.system, mean_A=r.ref, mean_B=r.value, wins='', p=r.p, p_holm=r.p_holm))
    f = out_dir / 'p8_symvm_tests.csv'
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            R.append(dict(family=f'P8 same VM for every regressor ({r.vm}), real-time', metric=r.metric,
                          A='Ridge-8 + VM', B=f'{r.run} + VM', mean_A=r.ridge, mean_B=r.model, wins='', p=r.p,
                          p_holm=r.p_holm))
    f = out_dir / 'p7_artefact_tests.csv'
    if f.exists():
        for r in pd.read_csv(f).itertuples():
            R.append(dict(family=f'P7 calibration artefacts ({100 * r.p:.0f}% of windows), real-time',
                          metric=r.metric, A='mean / SD', B='median / MAD', mean_A=r.std, mean_B=r.rob, wins='',
                          p=r.p_value, p_holm=np.nan))
    return pd.DataFrame(R)


def tests_extra_assets(out_dir, gen):
    from .paper import fmt_p, tex_escape
    D = _rows(out_dir)
    if D.empty:
        return D
    head = (r'Family & Metric & A & B & $\bar{A}$ & $\bar{B}$ & A/B & $p$ & $p_{\text{Holm}}$ \\')
    # sized for the supplement (article, 2.2-cm margins, needs the array package); text columns ragged-right
    rr = r'>{\raggedright\arraybackslash}'
    body = [r'{\scriptsize\setlength{\tabcolsep}{2.5pt}',
            r'\begin{longtable}{' + rr + 'p{3.0cm}l' + rr + 'p{2.0cm}' + rr + 'p{3.1cm}rrrrr}',
            r'\caption{All paired tests of the additional analyses in SEED-VIG (newer and pretrained models, alignment, '
            r'fine-tuning, calibration, baselines, eye signals, normalisation, variance matching, training checks). Wilcoxon '
            r'signed-rank over subjects, Holm within the family in the first column (as run); $\bar{A}$, $\bar{B}$: '
            r'means; A/B: subjects better with A / with B (for RMSE lower is better). Bold: $p_{\text{Holm}}<0.05$. '
            r'The artefact-injection rows are '
            r'descriptive (no Holm correction).}\label{tab:tests_extra}\\', r'\toprule', head, r'\midrule\endfirsthead',
            r'\toprule', head, r'\midrule\endhead']
    last = None
    for r in D.itertuples():
        if r.family != last and last is not None:
            body.append(r'\midrule')
        fam = tex_escape(r.family) if r.family != last else ''
        last = r.family
        ph = '--' if not np.isfinite(r.p_holm) else '$' + fmt_p(r.p_holm) + '$'
        if np.isfinite(r.p_holm) and r.p_holm < 0.05:
            ph = r'{\boldmath' + ph + '}'
        body.append(f'{fam} & {MET.get(r.metric, tex_escape(r.metric))} & {tex_escape(r.A)} & {tex_escape(r.B)} & '
                    f'{r.mean_A:.3f} & {r.mean_B:.3f} & {r.wins} & ${fmt_p(r.p)}$ & {ph} \\\\')
    body += [r'\bottomrule', r'\end{longtable}}']
    (Path(gen) / 'tab_tests_extra.tex').write_text('\n'.join(body) + '\n', encoding='utf-8')
    return D
