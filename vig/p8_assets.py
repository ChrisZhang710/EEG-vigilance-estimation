"""
P8 (2026-11-30, answers to the mock review) tables and macros for the paper; called by vig.paper.paper(). Every part is
skipped (with a note) when its results do not exist yet.

  report/generated/tab_p8_baselines.tex, tab_p8_norm.tex, tab_p8_deep.tex, tab_p8_alarms.tex, p8.tex (macros \\pe{key})
  runs/<date>/p8_macros.csv

Macro keys (\\pe{...}): tr@<run>@<col> (tracking controls), trp@<run>@<metric> (Holm vs Ridge-8 / LR-8),
lv@<mode>@<run>@<col> (between-subject level), nm@<mode>@<run>@<metric>, nmp@<mode>@<run>@<metric>,
vm@<run>@<metric>, vmp@<run>@<metric>, sym@<run>@<vm>@<metric>, symp@<run>@<metric>, dp@<run>@<metric> (Holm against
the original deep variant), dl@<run>@<metric> (Holm against linear), ep@<run> (median epochs), seed@<model>@<metric>@...,
caovm@<run>@<metric>, al@<system>@<col>, alp@<system>, sur@<key>.
"""
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

M = {}


def _m(key, v, fmt='{:.3f}'):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '--'
    if fmt == 'P':
        from .paper import fmt_p
        s = fmt_p(float(v))
    else:
        s = fmt.format(v) if not isinstance(v, str) else v
    M[key] = s
    return s


def _mean(S, mode, run, m):
    sc = S.get((mode, run))
    if not sc:
        return None
    v = [x[m] for x in sc.values() if m in x and np.isfinite(x[m])]
    return float(np.mean(v)) if v else None


def _holm(T, fam, A, B, m):
    if not len(T):
        return None
    t = T[T.family.str.startswith(fam) & (T.A == A) & (T.B == B) & (T.metric == m)]
    return float(t.p_holm.iloc[0]) if len(t) else None


def _star(c, p, mark=r'$^{*}$'):
    return c + mark if p is not None and np.isfinite(p) and p < 0.05 else c


def _epochs(out_dir, run):
    js = Path(out_dir) / f'realtime__{run}' / 'exp.json'
    if not js.exists():
        return None
    e = [v.get('epochs') for v in json.loads(js.read_text())['folds'].values() if v.get('epochs') is not None]
    return e or None


# ----------------------------------------------------------------------------- baselines and eye signals
BASE_ROWS = [('Ridge-8', 'LR-8', r'Ridge-8 ($8\times4$ DE, learnt weights)', 'Ridge-8, relative'),
             ('Index-8', None, r'Index $z_\theta+z_\alpha-z_\gamma$ (no learnt weights)', 'Index-8, relative'),
             ('Index-8-ta', None, r'Index $z_\theta+z_\alpha$', None),
             ('Ratio-8-tab', None, r'Ratio $\log[(\theta+\alpha)/\beta]$', None),
             ('Ratio-8-tb', None, r'Ratio $\log(\theta/\beta)$', None),
             ('Time', None, 'Time on task only', 'Time on task (no EEG)'),
             None,
             ('Ridge-EOG', 'LR-EOG', 'EOG only (6 features)', 'EOG model, relative'),
             ('Ridge-8-EOG', 'LR-8-EOG', 'EEG + EOG', 'EEG + EOG, relative'),
             ('Ridge-8-EOGreg', 'LR-8-EOGreg', 'EEG after EOG regression', 'EEG after EOG regression, relative')]


def baselines_table(S, T, out_dir, tab):
    out_dir = Path(out_dir)
    tr = pd.read_csv(out_dir / 'p8_tracking_summary.csv').set_index('run')
    al = pd.read_csv(out_dir / 'p8_alarm_summary.csv').set_index('system')
    alt = pd.read_csv(out_dir / 'p8_alarm_tests.csv')
    rows = []
    for row in BASE_ROWS:
        if row is None:
            rows.append(r'\midrule')
            continue
        reg, cls, lab, alarm = row
        cells = [lab]
        fam = 'P8 eye signals' if 'EOG' in reg else 'P8 no-learning baselines'
        for m in ('r', 'ccc', 'rmse'):
            v = _mean(S, 'realtime', reg, m)
            p = None if reg == 'Ridge-8' else _holm(T, fam, 'Ridge-8', reg, m)
            if p is not None:
                _m(f'trp@{reg}@{m}', p, 'P')
            cells.append(_star(_m(f'nm@realtime@{reg}@{m}', v), p))
        t = tr.loc[reg] if reg in tr.index else None
        for col in ('partial_time', 'partial_eog', 'r_lowP'):
            v = None if t is None else float(t[col])
            c = _m(f'tr@{reg}@{col}', v) if v is not None and np.isfinite(v) else '--'
            if col == 'r_lowP' and t is not None and np.isfinite(t['p_lowP_vs_ridge']):
                _m(f'tr@{reg}@p_lowP', float(t['p_lowP_vs_ridge']), 'P')
                c = _star(c, float(t['p_lowP_vs_ridge']), r'$^{\dagger}$')
            cells.append(c)
        if t is not None:
            _m(f'tr@{reg}@npos_time', int(t['n_pos_time']), '{:d}')
            if np.isfinite(t['n_pos_eog']):
                _m(f'tr@{reg}@npos_eog', int(t['n_pos_eog']), '{:d}')
        if cls:
            v = _mean(S, 'realtime', cls, 'macroF1')
            p = None if cls == 'LR-8' else _holm(T, 'P8 eye signals', 'LR-8', cls, 'macroF1')
            if p is not None:
                _m(f'trp@{cls}@macroF1', p, 'P')
            cells.append(_star(_m(f'nm@realtime@{cls}@macroF1', v), p))
            vb = _mean(S, 'realtime', cls, 'balAcc')
            pb = None if cls == 'LR-8' else _holm(T, 'P8 eye signals', 'LR-8', cls, 'balAcc')
            _m(f'nm@realtime@{cls}@balAcc', vb)
            if pb is not None:
                _m(f'trp@{cls}@balAcc', pb, 'P')
        else:
            cells.append('--')
        if alarm and alarm in al.index:
            a = al.loc[alarm]
            pa = alt[(alt.metric == 'det_rate') & (alt.system == alarm)]
            pa = float(pa.p_holm.iloc[0]) if len(pa) else None
            cells.append(_star(f'{100 * a.det_rate:.0f}\\%', pa) + f' / {a.fa_h:.2f}')
        else:
            cells.append('--')
        rows.append(' & '.join(cells))
    tr_time = float(tr.loc['Ridge-8', 'r_time_mean'])
    _m('tr@time@r', tr_time)
    tab('tab_p8_baselines.tex',
        r'Real time & $r$ & CCC & RMSE & $r_{\cdot\mid\text{time}}$ & $r_{\cdot\mid\text{EOG}}$ & '
        r'$r$, PERCLOS$<$0.35 & macro-F1 & alarm det.\ / FA/h', rows, 'lcccccccc')


# ----------------------------------------------------------------------------- normalisation and level
NORM_ROWS = [('offline', 'Ridge-8', 'LR-8', 'LDS (offline)', 'whole session'),
             ('offline', 'Ridge-8-LDScalib', 'LR-8-LDScalib', 'LDS (offline)', 'first 5\\,min'),
             ('realtime', 'Ridge-8-wholenorm', 'LR-8-wholenorm', 'per window, causal', 'whole session'),
             ('realtime', 'Ridge-8', 'LR-8', 'per window, causal', 'first 5\\,min (real time)'),
             None,
             ('offline', 'Ridge-8-pop', 'LR-8-pop', 'LDS (offline)', 'training population'),
             ('realtime', 'Ridge-8-pop', 'LR-8-pop', 'per window, causal', 'training population'),
             ('realtime', 'Ridge-8-VM', None, 'per window, causal', 'first 5\\,min + VM'),
             ('realtime', 'Ridge-EOG', 'LR-EOG', 'EOG only, causal', 'first 5\\,min')]


def norm_table(S, T, out_dir, tab):
    lv = pd.read_csv(Path(out_dir) / 'p8_level.csv')
    rows = []
    for row in NORM_ROWS:
        if row is None:
            rows.append(r'\midrule')
            continue
        mode, reg, cls, feat, norm = row
        fam = f'P8 normalisation, regression, {"real-time" if mode == "realtime" else "offline"}'
        famc = f'P8 normalisation, classification, {"real-time" if mode == "realtime" else "offline"}'
        cells = [feat, norm]
        for m in ('r', 'ccc', 'rmse'):
            v = _mean(S, mode, reg, m)
            p = _holm(T, fam, 'Ridge-8', reg, m) if reg not in ('Ridge-8', 'Ridge-8-VM', 'Ridge-EOG') else None
            if p is not None:
                _m(f'nmp@{mode}@{reg}@{m}', p, 'P')
            cells.append(_star(_m(f'nm@{mode}@{reg}@{m}', v), p))
        for m in ('macroF1', 'balAcc'):
            if cls is None:
                cells.append(f'{_mean(S, mode, reg, m):.3f}' + r'$^{\ddagger}$')     # thresholded regression output
                continue
            v = _mean(S, mode, cls, m)
            p = _holm(T, famc, 'LR-8', cls, m) if cls not in ('LR-8', 'LR-EOG') else None
            if p is not None:
                _m(f'nmp@{mode}@{cls}@{m}', p, 'P')
            cells.append(_star(_m(f'nm@{mode}@{cls}@{m}', v), p))
        x = lv[(lv['mode'] == mode) & (lv.run == reg)]
        if len(x):
            x = x.iloc[0]
            for col in ('rho_level', 'p', 'lo', 'hi', 'sd_pred_means', 'abs_bias'):
                _m(f'lv@{mode}@{reg}@{col}', float(x[col]), 'P' if col == 'p' else ('{:.2f}' if col in
                                                                                      ('rho_level', 'lo', 'hi') else '{:.3f}'))
            _m('lv@sd_true', float(x['sd_true_means']))
            # with (almost) identical subject means the rank correlation only reflects tiny artefactual offsets
            rho = '--' if x.sd_pred_means < 0.01 else f'{x.rho_level:.2f}' + (r'$^{\dagger}$' if x.p < 0.05 else '')
            cells += [f'{x.sd_pred_means:.3f}', rho]
        else:
            cells += ['--', '--']
        rows.append(' & '.join(cells))
    tab('tab_p8_norm.tex',
        r'Features & Normalisation & $r$ & CCC & RMSE & macro-F1 & bal.\ acc. & SD of subject means & level $\rho$',
        rows, 'llccccccc')


# ----------------------------------------------------------------------------- variance matching
def vm_macros(S, T, out_dir):
    for run in ('Ridge-8-VM', 'Ridge-8-VMn', 'Ridge-8-VMw', 'Ridge-8-VMnw'):
        for m in ('r', 'ccc', 'rmse', 'sdratio', 'macroF1', 'balAcc', 'skill'):
            _m(f'vm@{run}@{m}', _mean(S, 'realtime', run, m))
            p = _holm(T, 'P8 variance matching', 'Ridge-8-VM', run, m)
            if p is not None:
                _m(f'vmp@{run}@{m}', p, 'P')
    sv = pd.read_csv(Path(out_dir) / 'p8_symvm_summary.csv')
    for _, x in sv.iterrows():
        for m in ('ccc', 'rmse', 'sdratio'):
            _m(f'sym@{x.run}@{x.vm}@{m}', float(x[m]))
    st = Path(out_dir) / 'p8_symvm_tests.csv'
    if st.exists():
        D = pd.read_csv(st)
        for _, x in D[D.vm == 'pooled'].iterrows():
            _m(f'symp@{x.run}@{x.metric}', float(x.p_holm), 'P')
    cv = Path(out_dir) / 'p8_cao_vm.csv'
    if cv.exists():
        for _, x in pd.read_csv(cv).iterrows():
            for m in ('ccc', 'rmse', 'sdratio'):
                _m(f'caovm@{x.run}@{m}', float(x[m]))
            if np.isfinite(x.p_rmse):
                _m(f'caovm@{x.run}@prmse', float(x.p_rmse), 'P')


# ----------------------------------------------------------------------------- deep-model training checks
DEEP_ROWS = [('EEGNet-8-reg-incEA', 'EEGNet-8-cls-incEA', r'EEGNet-8, incremental EA, $\le$20 epochs', None),
             ('EEGNet-8-reg-incEA-E40', 'EEGNet-8-cls-incEA-E40', r'EEGNet-8, incremental EA, $\le$40 epochs', 'P8 epoch cap 40'),
             ('Conformer-8-reg', 'Conformer-8-cls', r'EEG-Conformer-8, $\le$20 epochs', None),
             ('Conformer-8-reg-E40', 'Conformer-8-cls-E40', r'EEG-Conformer-8, $\le$40 epochs', 'P8 epoch cap 40'),
             None,
             ('LaBraM-8-reg', 'LaBraM-8-cls', 'LaBraM-8, CBraMod settings, 1/4 of windows', None),
             ('LaBraM-8-reg-recipe', 'LaBraM-8-cls-recipe', "LaBraM-8, authors' recipe, all windows", 'P8 LaBraM recipe'),
             ('CBraMod-8-reg-full', 'CBraMod-8-cls-full', r'CBraMod-8 FT, backbone lr $10^{-4}$, all windows', None),
             ('CBraMod-8-reg-full-lr1e5', 'CBraMod-8-cls-full-lr1e5', r'CBraMod-8 FT, backbone lr $10^{-5}$, all windows',
              'P8 CBraMod low backbone lr'),
             None,
             ('CBraModLP-8-reg', 'CBraModLP-8-cls', 'CBraMod-8 probe (frozen encoder)', None),
             ('Index-8', None, 'Spectral index (no learnt weights)', None),
             None,     # P9-M fatigue / vigilance networks
             ('VIGNet-8-reg', 'VIGNet-8-cls', 'VIGNet-8 (DE input)', None),
             ('ICNN-8-reg', 'ICNN-8-cls', 'InterpretableCNN-8', None)]
LINEAR_FAMS = ('P8 new deep variants vs linear', 'P7 fine-tuning vs linear', 'P4 regression, real-time',
               'P4 classification, real-time', 'P7 EA variants vs linear',
               'P9 fatigue networks vs linear, regression, real-time',
               'P9 fatigue networks vs linear, classification, real-time')


def _lin_p(T, ref, run, m):
    for f in LINEAR_FAMS:
        p = _holm(T, f, ref, run, m)
        if p is not None:
            return p
    return None


def deep_table(S, T, out_dir, tab):
    sv = pd.read_csv(Path(out_dir) / 'p8_symvm_summary.csv')
    st = pd.read_csv(Path(out_dir) / 'p8_symvm_tests.csv') if (Path(out_dir) / 'p8_symvm_tests.csv').exists() else None
    sym = {(x.run, x.vm): x for _, x in sv.iterrows()}
    rows = []
    ref = ['Ridge-8 / LR-8 (reference)', '--'] + [_m(f'nm@realtime@Ridge-8@{m}', _mean(S, 'realtime', 'Ridge-8', m))
                                                    for m in ('r', 'ccc', 'rmse')]
    ref += [f"{sym[('Ridge-8', 'pooled')].ccc:.3f}", f"{sym[('Ridge-8', 'pooled')].rmse:.3f}",
            _m('nm@realtime@LR-8@macroF1', _mean(S, 'realtime', 'LR-8', 'macroF1'))]
    rows += [' & '.join(ref), r'\midrule']
    for row in DEEP_ROWS:
        if row is None:
            rows.append(r'\midrule')
            continue
        reg, cls, lab, fam = row
        if ('realtime', reg) not in S:
            continue
        e = [x for run in (reg, cls) if run for x in (_epochs(out_dir, run) or [])]
        er = _epochs(out_dir, reg)
        if er:
            _m(f'ep@{reg}', f'{np.median(er):g}')
            _m(f'epmax@{reg}', int(sum(np.array(er) == max(er))), '{:d}')
            _m(f'eprange@{reg}', f'{min(er)}--{max(er)}')
        ec = _epochs(out_dir, cls) if cls else None
        cells = [lab, ' / '.join(f'{np.median(x):g}' for x in (er, ec) if x) or '--']
        orig = {'P8 epoch cap 40': (reg.replace('-E40', ''), cls.replace('-E40', '') if cls else None),
                'P8 LaBraM recipe': ('LaBraM-8-reg', 'LaBraM-8-cls'),
                'P8 CBraMod low backbone lr': ('CBraMod-8-reg-full', 'CBraMod-8-cls-full')}.get(fam)
        for m in ('r', 'ccc', 'rmse'):
            v = _mean(S, 'realtime', reg, m)
            pl = _lin_p(T, 'Ridge-8', reg, m) if reg != 'Index-8' else _holm(T, 'P8 no-learning', 'Ridge-8', reg, m)
            if pl is not None:
                _m(f'dl@{reg}@{m}', pl, 'P')
            c = _star(_m(f'nm@realtime@{reg}@{m}', v), pl)
            if orig:
                po = _holm(T, fam, orig[0], reg, m)
                if po is not None:
                    _m(f'dp@{reg}@{m}', po, 'P')
                c = _star(c, po, r'$^{\dagger}$')
            cells.append(c)
        for m in ('ccc', 'rmse'):
            x = sym.get((reg, 'pooled'))
            if x is None:
                cells.append('--')
                continue
            p = None
            if st is not None:
                t = st[(st.vm == 'pooled') & (st.run == reg) & (st.metric == m)]
                p = float(t.p_holm.iloc[0]) if len(t) else None
            cells.append(_star(f'{x[m]:.3f}', p))
        if cls and ('realtime', cls) in S:
            v = _mean(S, 'realtime', cls, 'macroF1')
            pl = _lin_p(T, 'LR-8', cls, 'macroF1')
            if pl is not None:
                _m(f'dl@{cls}@macroF1', pl, 'P')
            c = _star(_m(f'nm@realtime@{cls}@macroF1', v), pl)
            if orig and orig[1]:
                po = _holm(T, fam, orig[1], cls, 'macroF1')
                if po is not None:
                    _m(f'dp@{cls}@macroF1', po, 'P')
                c = _star(c, po, r'$^{\dagger}$')
            cells.append(c)
        else:
            cells.append('--')
        rows.append(' & '.join(cells))
    # seeds
    sd = Path(out_dir) / 'p8_seeds.csv'
    if sd.exists():
        D = pd.read_csv(sd)
        rows.append(r'\midrule')
        for model, lab, cls in (('EEGNet-8-reg', 'EEGNet-8, original EA, 3 seeds', 'EEGNet-8-cls'),
                                ('Conformer-8-reg', 'EEG-Conformer-8, 3 seeds', 'Conformer-8-cls')):
            cells = [lab, '--']
            for m in ('r', 'ccc', 'rmse'):
                x = D[(D.model == model) & (D.metric == m)]
                if not len(x):
                    cells.append('--')
                    continue
                x = x.iloc[0]
                vals = [float(v) for v in str(x.seed_means).split(' / ')]
                _m(f'seed@{model}@{m}@mean', float(x['mean']))
                _m(f'seed@{model}@{m}@range', f'{min(vals):.3f}--{max(vals):.3f}')
                _m(f'seed@{model}@{m}@p', float(x.p_holm), 'P')
                cells.append(_star(f'{x["mean"]:.3f}', float(x.p_holm)))
            cells += ['--', '--']
            x = D[(D.model == cls) & (D.metric == 'macroF1')]
            if len(x):
                x = x.iloc[0]
                vals = [float(v) for v in str(x.seed_means).split(' / ')]
                _m(f'seed@{cls}@macroF1@mean', float(x['mean']))
                _m(f'seed@{cls}@macroF1@range', f'{min(vals):.3f}--{max(vals):.3f}')
                _m(f'seed@{cls}@macroF1@p', float(x.p_holm), 'P')
                cells.append(_star(f'{x["mean"]:.3f}', float(x.p_holm)))
            else:
                cells.append('--')
            rows.append(' & '.join(cells))
    tab('tab_p8_deep.tex', r'Real time & epochs & $r$ & CCC & RMSE & CCC$_\text{post}$ & RMSE$_\text{post}$ & macro-F1',
        rows, 'lccccccc')
    if sd.exists():
        seeds_table(pd.read_csv(sd))


SEED_LAB = [('EEGNet-8-reg', 'EEGNet-8'), ('Shallow-8-reg', 'ShallowConvNet-8'), ('Conformer-8-reg', 'EEG-Conformer-8'),
            ('CBraMod-8-reg', 'CBraMod-8'), ('LaBraM-8-reg', 'LaBraM-8'),
            ('VIGNet-8-reg', 'VIGNet-8'), ('ICNN-8-reg', 'InterpretableCNN-8'),
            ('LaBraM-8-reg-recipe', "LaBraM-8, authors' recipe")]


def seeds_table(D):
    """P9-L: p8@seed@<model>@<r|ccc|rmse>@<mean|range|p|diff|ci_lo|ci_hi> for every regressor with >= 2 seeds
    (diff = seed mean - Ridge-8, subject bootstrap 95% CI; p = Wilcoxon, Holm over the regressors within each metric)
    and generated/tab_seeds.tex (real-time regression, SEED-VIG)."""
    from .paper import GEN, fmt_p
    R = D[D.model.isin([k for k, _ in SEED_LAB])]
    if not len(R):
        return
    for x in R.itertuples():
        vals = [float(v) for v in str(x.seed_means).split(' / ')]
        pre = f'seed@{x.model}@{x.metric}'
        _m(f'{pre}@mean', float(x.mean))
        _m(f'{pre}@range', f'{min(vals):.3f}--{max(vals):.3f}')
        _m(f'{pre}@p', float(x.p_holm), 'P')
        _m(f'{pre}@diff', float(x.diff), '{:+.3f}')
        _m(f'{pre}@ci_lo', float(x.ci_lo), '{:+.3f}')
        _m(f'{pre}@ci_hi', float(x.ci_hi), '{:+.3f}')
    fam = int(((R.metric == 'r') & (R.n_seeds >= 2) & ~R.model.str.endswith('-recipe')).sum())
    ref = R[R.metric == 'r'].ref.iloc[0]
    refc = R[R.metric == 'ccc'].ref.iloc[0]
    body = [r'{\scriptsize', r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccccc@{}}', r'\toprule',
            r' & \multicolumn{3}{c}{$r$ by seed} & & & & & \\', r'\cmidrule(lr){2-4}',
            r'Model & 0 & 1 & 2 & Mean $r$ & SD & CCC & $p_{\text{Holm}}$ & $\Delta r$ [95\% CI] \\', r'\midrule',
            f'Ridge-8 (reference) & \\multicolumn{{3}}{{c}}{{deterministic}} & {ref:.3f} & -- & {refc:.3f} & & \\\\',
            r'\midrule']
    for key, lab in SEED_LAB:
        if key.endswith('-recipe'):
            body.append(r'\midrule')
            lab += r'$^{\dagger}$'
        x = R[(R.model == key) & (R.metric == 'r')]
        c = R[(R.model == key) & (R.metric == 'ccc')]
        if not len(x):
            continue
        x = x.iloc[0]
        vals = [f'{float(v):.3f}' for v in str(x.seed_means).split(' / ')] + ['--'] * 3
        p = '$' + fmt_p(float(x.p_holm)) + '$'
        if x.p_holm < 0.05:
            p = r'{\boldmath' + p + '}'
        body.append(f'{lab} & {" & ".join(vals[:3])} & {x["mean"]:.3f} & {x.seed_sd:.3f} & '
                    f'{(c.iloc[0]["mean"] if len(c) else float("nan")):.3f} & {p} & '
                    f'{x["diff"]:+.3f} [{x.ci_lo:+.3f}, {x.ci_hi:+.3f}] \\\\')
    body += [r'\bottomrule',
             r'\end{tabular*}', r'\par\smallskip{\raggedright',
             r'SEED-VIG, real-time regression, 21 LOSO folds; seeds 0/1/2 = '
             r'\texttt{seed\_offset} 0/1/2, all other settings as in the main table. Mean and SD over the seed means; '
             r'CCC is the mean over seeds. $p_{\text{Holm}}$: paired Wilcoxon of the per-subject seed-averaged $r$ '
             f'against Ridge-8, Holm over the {fam} models. $\\Delta r$ = seed mean $-$ Ridge-8 (negative = Ridge-8 '
             r"higher), subject bootstrap 95\% CI. $^{\dagger}$Extra variant (LaBraM fine-tuned with its authors'"
             r" recipe, every training window), not in the Holm family; its $p$ is uncorrected.\par}}"]
    (GEN / 'tab_seeds.tex').write_text('\n'.join(body) + '\n', encoding='utf-8')


# ----------------------------------------------------------------------------- alarms
ALARM_LAB = [('Ridge-8, relative', r'Ridge-8, relative (deployed rule)', 'ridge'),
             ('Ridge-8, relative, fully nested operating point', r'Ridge-8, relative, fully nested operating point', 'nested'),
             ('Ridge-8, CUSUM', 'Ridge-8, CUSUM change detector', 'cusum'),
             ('Index-8, relative', 'Spectral index, relative', 'index'),
             ('EOG model, relative', 'EOG only, relative', 'eog'),
             ('EEG + EOG, relative', 'EEG + EOG, relative', 'eegeog'),
             ('EEG after EOG regression, relative', 'EEG after EOG regression, relative', 'eogreg'),
             ('Time on task (no EEG)', 'Time on task (no EEG)', 'time')]


def alarm_table(out_dir, tab):
    out_dir = Path(out_dir)
    A = pd.read_csv(out_dir / 'p8_alarm_summary.csv').set_index('system')
    Tt = pd.read_csv(out_dir / 'p8_alarm_tests.csv')
    rows = []
    for sysname, lab, key in ALARM_LAB:
        if sysname not in A.index:
            continue
        a = A.loc[sysname]
        p = Tt[(Tt.metric == 'det_rate') & (Tt.system == sysname)]
        p = float(p.p_holm.iloc[0]) if len(p) else None
        if p is not None:
            _m(f'alp@{key}', p, 'P')
        _m(f'al@{key}@det', 100 * a.det_rate, '{:.0f}')
        _m(f'al@{key}@lo', 100 * a.ci_lo, '{:.0f}')
        _m(f'al@{key}@hi', 100 * a.ci_hi, '{:.0f}')
        _m(f'al@{key}@w60', 100 * a.det_within60, '{:.0f}')
        _m(f'al@{key}@fa', a.fa_h, '{:.2f}')
        _m(f'al@{key}@nfa', int(a.n_subjects_fa), '{:d}')
        _m(f'al@{key}@maxfa', a.max_subject_fa_h, '{:.1f}')
        _m(f'al@{key}@delay', a.delay_median, '{:.0f}')
        _m(f'al@{key}@nev', int(a.n_events), '{:d}')
        _m(f'al@{key}@ndet', int(a.detected), '{:d}')
        _m(f'al@{key}@nsubev', int(a.n_subjects_events), '{:d}')
        _m(f'al@{key}@nsubone', int(a.n_subjects_one_event), '{:d}')
        rows.append(' & '.join([lab, _star(f'{100 * a.det_rate:.0f}\\%', p),
                                f'[{100 * a.ci_lo:.0f}, {100 * a.ci_hi:.0f}]', f'{100 * a.det_within60:.0f}\\%',
                                f'{a.fa_h:.2f}', f'{int(a.n_subjects_fa)}', f'{a.max_subject_fa_h:.1f}',
                                f'{a.delay_median:.0f}']))
    sj = out_dir / 'p8_alarm_surrogates.json'
    if sj.exists():
        J = json.loads(sj.read_text())
        _m('sur@circ', 100 * J['circular_mean'], '{:.0f}')
        _m('sur@circq95', 100 * J['circular_q95'], '{:.0f}')
        _m('sur@pcirc', J['p_circular'], 'P')
        _m('sur@pcircsub', J['p_circular_subjects'], 'P')
        _m('sur@cross', 100 * J['cross_session'], '{:.0f}')
        _m('sur@pcross', J['p_cross_subjects'], 'P')
        _m('sur@nested_same', int(J['nested_same_setting']), '{:d}')
        lat, within, fa = Path(out_dir) / 'p9_alarm_latency.csv', '', ''        # same values as Table 7
        if lat.exists():
            x = pd.read_csv(lat).set_index('system').loc['circular']
            within, fa = f'{100 * float(x["det_60"]):.0f}\\%', f'{float(x["fa_h"]):.2f}'
        rows += [r'\midrule',
                 ' & '.join(['Surrogate: triggers circularly shifted within each session (200$\\times$)',
                             f"{100 * J['circular_mean']:.0f}\\%", f"95th pct.\\ {100 * J['circular_q95']:.0f}\\%",
                             within, fa, '', '', '']),
                 ' & '.join(['Surrogate: trigger times of another session', f"{100 * J['cross_session']:.0f}\\%",
                             '', '', '', '', '', ''])]
    tab('tab_p8_alarms.tex', r'PERCLOS $\ge$ 0.70 episodes & detected & 95\% CI & within 60\,s & FA/h & '
                             r'subjects with FA & max FA/h & delay (s)', rows, 'lccccccc')


def p8_assets(S, T, out_dir, gen_dir):
    from .paper import _tab

    def tab(name, header, rows, spec):
        _tab(name, header, rows, spec)
    M.clear()
    for name, fn in (('baselines', lambda: baselines_table(S, T, out_dir, tab)),
                     ('norm', lambda: norm_table(S, T, out_dir, tab)),
                     ('vm', lambda: vm_macros(S, T, out_dir)),
                     ('deep', lambda: deep_table(S, T, out_dir, tab)),
                     ('alarms', lambda: alarm_table(out_dir, tab))):
        try:
            fn()
        except Exception:
            print(f'P8 {name} skipped:\n' + traceback.format_exc())
    lines = ['\\makeatletter'] + [f'\\expandafter\\def\\csname p8@{k}\\endcsname{{{v}}}' for k, v in sorted(M.items())]
    lines += ['\\makeatother',
              r'\newcommand{\pe}[1]{\ifcsname p8@#1\endcsname\csname p8@#1\endcsname\else\textbf{??}\fi}']
    (Path(gen_dir) / 'p8.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    pd.Series(M).to_csv(Path(out_dir) / 'p8_macros.csv', header=['value'])
    return M
