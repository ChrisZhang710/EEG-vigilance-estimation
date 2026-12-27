"""
P9 (2026-12-01, second mock review) tables and macros for the papers; called by vig.paper.paper(). Parts whose results
do not exist yet (python run_all.py p9) are skipped.

  report/generated/tab_alarm_latency.tex   detection within 30 / 60 / 120 s and in the full window, FA/h: deployed rule,
                                           circular-shift surrogate (mean, 95th percentile), random alarm (same count)
  report/generated/tab_deep_settings.tex   input, montage, normalisation, search, epochs, optimiser, seeds per network
  report/generated/p9.tex                  macros \\rv{key}

Macro keys (\\rv{...}):
  lat@<sys>@<col>     sys: ridge (deployed rule) | circ (circular mean) | circ95 (95th pct.) | rand (same count);
                      col: 30 | 60 | 120 | full (detection, %) | fa (false alarms per hour)
  lat@p@<col>         Holm p, deployed vs. circular, per subject (one-sided); lat@praw@<col> uncorrected;
                      lat@subj@ridge@<col> / lat@subj@circ@<col> per-subject means (%); lat@better@<col> / lat@worse@<col>
                      subjects with higher / lower detection than their circular mean; lat@nsub, lat@nev
  nosmooth@<mode>@<run>@r   mean per-subject r without the EMA; smooth@<mode>@<run>@r with it;
  nosmooth@<mode>@<run>@p   Holm p (smoothed vs. unsmoothed); nosmooth@<mode>@<run>@better (subjects with higher r
                            when smoothed); nosmooth@<mode>@<run>@alpha (EMA factor of the folds)
  caocirc@det | circ | circ95 | rand (%) ; caocirc@p (two-sided, uncorrected) | pholm (Holm over the P6-2 alarm systems)
                      | pone (one-sided) | ppool (pooled permutation)
"""
import json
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
        s = fmt.format(v)
    M[key] = s
    return s


def _pct(v):
    return f'{100 * v:.0f}'


# ----------------------------------------------------------------------------- A
def _p_sig(p):
    """P-1: two significant digits (0.35, 0.0014), more when the rounded value would read as being on the other side
    of 0.05 (0.0505, not 0.050); below 1e-4 as fmt_p."""
    from .paper import fmt_p
    if p < 1e-4:
        return fmt_p(p)
    for d in ((3, 4) if 0.05 <= p < 0.06 else (2, 3, 4)):       # just above 0.05: four decimals (0.0505)
        s = f'{p:.{max(2, d - 1 - int(np.floor(np.log10(p))))}f}'
        if (float(s) < 0.05) == (p < 0.05) and float(s) != 0.05:
            return s
    return s


def _latency(out_dir, gen):
    f, ft = out_dir / 'p9_alarm_latency.csv', out_dir / 'p9_alarm_latency_tests.csv'
    if not f.exists():
        print('  P9: no p9_alarm_latency.csv (python run_all.py p9) -- tab_alarm_latency skipped')
        return
    A = pd.read_csv(f).set_index('system')
    T = pd.read_csv(ft).astype({'column': str}).set_index('column')
    js = json.loads((out_dir / 'p9_alarm_latency.json').read_text())
    cols = ['30', '60', '120', 'full']
    for sys_, key in (('deployed', 'ridge'), ('circular', 'circ'), ('circular_q95', 'circ95'), ('random', 'rand')):
        for c in cols:
            _m(f'lat@{key}@{c}', 100 * A.loc[sys_, f'det_{c}'], '{:.0f}')
        _m(f'lat@{key}@fa', A.loc[sys_, 'fa_h'], '{:.2f}')
    for c in cols:
        _m(f'lat@p@{c}', _p_sig(T.loc[c, 'p_holm']), '{}')       # as in the table (P-1)
        _m(f'lat@praw@{c}', T.loc[c, 'p'], 'P')
        _m(f'lat@ppool@{c}', T.loc[c, 'p_pooled'], 'P')
        if 'p_holm_one_sided' in T:                 # P-1: the earlier one-sided tests (quoted in the caption)
            _m(f'lat@pone@{c}', T.loc[c, 'p_holm_one_sided'], 'P')
            _m(f'lat@praw1@{c}', T.loc[c, 'p_one_sided'], 'P')
        _m(f'lat@subj@ridge@{c}', 100 * T.loc[c, 'deployed'], '{:.0f}')
        _m(f'lat@subj@circ@{c}', 100 * T.loc[c, 'circular'], '{:.0f}')
        _m(f'lat@better@{c}', int(T.loc[c, 'better']), '{:d}')
        _m(f'lat@worse@{c}', int(T.loc[c, 'worse']), '{:d}')
    _m('lat@nsub', int(js['n_subjects_with_events']), '{:d}')
    _m('lat@nev', int(js['n_events']), '{:d}')
    from .paper import fmt_p

    def row(lab, sys_, q95=None):
        cells = []
        for c in cols:
            s = _pct(A.loc[sys_, f'det_{c}'])
            if q95 is not None:
                s += f' ({_pct(A.loc[q95, f"det_{c}"])})'
            cells.append(s + r'\%')
        fa = f'{A.loc[sys_, "fa_h"]:.2f}' + (f' ({A.loc[q95, "fa_h"]:.2f})' if q95 is not None else '')
        return f'{lab} & ' + ' & '.join(cells) + f' & {fa} \\\\'

    def pcell(c):
        p = T.loc[c, 'p_holm']
        s = '$' + _p_sig(p) + '$'
        return r'{\boldmath' + s + '}' if p < 0.05 else s

    # fits the supplement's 16.6-cm text width at \small (and the main text's column with \resizebox)
    body = [r'{\small', r'\begin{tabular}{lccccc}', r'\toprule',
            r'Alarm & $\leq$30\,s & $\leq$60\,s & $\leq$120\,s & Full window & FA/h \\', r'\midrule',
            row('Deployed rule (Ridge-8, relative)', 'deployed'),
            row('Circular-shift surrogate, mean', 'circular'),
            row(r'\quad 95th percentile of 200 draws', 'circular_q95'),
            row('Random alarm, same count', 'random'),
            r'\midrule',
            r'Deployed vs.\ surrogate, $p_{\text{Holm}}$ & ' + ' & '.join(pcell(c) for c in cols) + r' & \\',
            r'\bottomrule', r'\end{tabular}}']
    (gen / 'tab_alarm_latency.tex').write_text('\n'.join(body) + '\n', encoding='utf-8')


# ----------------------------------------------------------------------------- B
def _nosmooth(out_dir):
    f = out_dir / 'p9_nosmooth.csv'
    if not f.exists():
        return
    for r in pd.read_csv(f).itertuples():
        k = f'{r.mode}@{r.run}'
        _m(f'nosmooth@{k}@r', r.r_raw)
        _m(f'smooth@{k}@r', r.r_smooth)
        _m(f'nosmooth@{k}@p', r.p_holm, 'P')
        _m(f'nosmooth@{k}@better', int(r.smooth_better), '{:d}')
        _m(f'nosmooth@{k}@alpha', str(r.ema_alpha), '{}')


# ----------------------------------------------------------------------------- E
def _cao(out_dir):
    f = out_dir / 'p9_cao_circular.json'
    if not f.exists():
        return
    J = json.loads(f.read_text())
    _m('caocirc@det', 100 * J['real_det'], '{:.0f}')
    _m('caocirc@circ', 100 * J['circular_mean'], '{:.0f}')
    _m('caocirc@circ95', 100 * J['circular_q95'], '{:.0f}')
    _m('caocirc@rand', 100 * J['random_same_count'], '{:.0f}')
    _m('caocirc@p', J['p_subjects'], 'P')
    _m('caocirc@pholm', J['p_holm'], 'P')
    _m('caocirc@pone', J['p_subjects_one_sided'], 'P')
    _m('caocirc@ppool', J['p_pooled'], 'P')
    c = out_dir / 'p9_cao_circular.csv'      # O2: participants with events, alarm detection > / < circular surrogate
    if c.exists():
        r = pd.read_csv(c).set_index('system').loc['Ridge-ours8']
        _m('caocirc@nbetter', int(r.better), '{:d}')
        _m('caocirc@nworse', int(r.worse), '{:d}')
        _m('caocirc@ndiff', int(r.better + r.worse), '{:d}')
        _m('caocirc@nevents', int(r.n), '{:d}')


# ----------------------------------------------------------------------------- C
def _epochs(out_dir, run):
    js = Path(out_dir) / f'realtime__{run}' / 'exp.json'
    if not js.exists():
        return '--'
    e = [v['epochs'] for v in json.loads(js.read_text())['folds'].values() if v.get('epochs') is not None]
    return f'{int(np.median(e))} [{min(e)}--{max(e)}]' if e else '--'


def _lam(out_dir, run):
    js = Path(out_dir) / f'realtime__{run}' / 'exp.json'
    if not js.exists():
        return '--'
    v = [f['hp'].get('alpha') for f in json.loads(js.read_text())['folds'].values()]
    v = [x for x in v if x is not None]
    return f'median $10^{{{np.log10(np.median(v)):.0f}}}$' if v else '--'


def _sci(x):
    e = int(np.floor(np.log10(x)))
    m = x / 10 ** e
    return f'$10^{{{e}}}$' if abs(m - 1) < 1e-9 else f'${m:g}\\times10^{{{e}}}$'


def _cfg(name):
    """extra settings of an experiment in configs/experiments.yaml"""
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs' / 'experiments.yaml').read_text(encoding='utf-8'))
    for blk in cfg.values():
        for e in (blk.get('experiments', []) if isinstance(blk, dict) else []):
            if e.get('name') == name:
                return e.get('extra', {}) or {}
    return {}


def _deep_settings(out_dir, gen):
    """Every value from the code (constants imported below), configs/experiments.yaml or the runs' exp.json."""
    from .constants import BANDS, CALIB_WINDOWS
    from .metrics import ALPHAS
    from .models import DEEP_EPOCHS, DEEP_OPT, EEGNET_HP, EMOCAPS_HP, LABRAM_RECIPE, LINEAR_GRID
    win_s = 8
    n_seed = lambda run: 1 + sum((out_dir / f'realtime__{run}-s{k}').exists() for k in (2, 3))
    alphas = ', '.join(f'{a:g}' for a in ALPHAS)
    cal = f'first {CALIB_WINDOWS} windows, {CALIB_WINDOWS * win_s / 60:.0f} min'
    raw128 = (f'raw EEG, {win_s}\\,s $\\times$ 128\\,Hz (1024 samples), 1--40\\,Hz band-pass (causal in real time)')
    raw200 = (f'raw EEG, {win_s}\\,s $\\times$ 200\\,Hz = {win_s} one-second patches, 0.3--75\\,Hz + 50-Hz notch '
              f'(causal in real time), units of 100\\,$\\mu$V')
    ea = f'Euclidean alignment per session (real time: {cal}; offline: whole session)'
    search_deep = lambda E: f'epochs 1--{E}; EMA $\\alpha$: {alphas}'      # plain text, so the cell can break
    o = DEEP_OPT
    bs = EEGNET_HP['batch_size']
    opt_e = f"{o['eegnet']['cls']}, lr {_sci(o['eegnet']['lr'])}, batch {bs}, dropout {EEGNET_HP['dropout']}"
    opt_s = (f"{o['shallow']['cls']}, lr {_sci(o['shallow']['lr'])}, weight decay {o['shallow']['weight_decay']:g}, "
             f"batch {bs}")
    opt_c = (f"{o['conformer']['cls']}, lr {_sci(o['conformer']['lr'])}, $\\beta=({o['conformer']['betas'][0]:g}, "
             f"{o['conformer']['betas'][1]:g})$, batch {bs}")
    opt_fm = (f'AdamW, backbone lr $10^{{-4}}$, head lr $10^{{-3}}$, weight decay 0.05, gradient clipping 1.0, '
              f'batch {bs}')                                   # vig/models.py eegnet_train (cbramod / labram branch)
    R = LABRAM_RECIPE
    opt_lr = (f"AdamW, base lr {_sci(R['lr'])}, layer decay {R['layer_decay']:g}, weight decay {R['weight_decay']:g}, "
              f"1 warm-up epoch then cosine to {_sci(R['min_lr'])}, batch {bs}")
    H = EMOCAPS_HP
    opt_emo = (f"Adam, lr {_sci(H['lr'])} $\\times\\,{H['lr_dec']:g}$ per epoch, batch {H['batch_size']}")
    lam = [g['alpha'] for g in LINEAR_GRID['reg']]
    Cs = [g['C'] for g in LINEAR_GRID['cls']]
    de = f'DE of {len(BANDS)} bands ({BANDS["theta"][0]}--{BANDS["gamma"][1]}\\,Hz) per electrode and 8-s window'
    no_pre = 'not pre-trained'
    E0, Efm = EEGNET_HP['max_epochs'], DEEP_EPOCHS['cbramod']
    rec = _cfg('LaBraM-8-reg-recipe')
    rows = [
        ('EEGNet-8,2', raw128, no_pre, ea, search_deep(E0),
         f'{E0}; {_epochs(out_dir, "EEGNet-8-reg")}', opt_e, str(n_seed('EEGNet-8-reg'))),
        (r'Shallow\-ConvNet', raw128, no_pre, ea, search_deep(E0),
         f'{E0}; {_epochs(out_dir, "Shallow-8-reg")}', opt_s, str(n_seed('Shallow-8-reg'))),
        ('EEG-Conformer', raw128, no_pre, ea, search_deep(E0),
         f'{E0}; {_epochs(out_dir, "Conformer-8-reg")}', opt_c, str(n_seed('Conformer-8-reg'))),
        ('EmoCaps (re-impl.)', de + ', clipped to $\\pm$3 and mapped to [0, 1]', no_pre,
         f'DE z-scored per session (real time: {cal}); no alignment', f'EMA $\\alpha$ only',
         f"{H['epochs']} (stop when the training loss has not improved for {H['patience']} epochs)", opt_emo, '1'),
        ('CBraMod, fine-tuned', raw200,
         'no electrode identity: convolutional positional encoding over the electrode $\\times$ patch grid; '
         'electrodes in selection order', 'none (amplitude scaling only, as in pre-training)',
         search_deep(Efm) + '; every 4th training window',
         f'{Efm}; {_epochs(out_dir, "CBraMod-8-reg")}', opt_fm, str(n_seed('CBraMod-8-reg'))),
        ('CBraMod, frozen probe', 'frozen CBraMod embedding (200 per electrode, mean over the 8 patches)',
         'as CBraMod', f'embedding z-scored per session (real time: {cal})',
         f'ridge $\\lambda$: {len(lam)} values, {_sci(min(lam))}--{_sci(max(lam))}; logistic $C$: {len(Cs)} values, '
         f'{_sci(min(Cs))}--{_sci(max(Cs))}; EMA $\\alpha$', f'-- (closed form; $\\lambda$ {_lam(out_dir, "CBraModLP-8-reg")})',
         '--', '--'),                                     # closed-form fits: no random seed
        ('LaBraM, fine-tuned', raw200,
         'learned embedding of each electrode name in the 10--20 list (all 17 SEED-VIG electrodes present)',
         'none (amplitude scaling only, as in pre-training)', search_deep(DEEP_EPOCHS['labram']) +
         '; every 4th training window', f"{DEEP_EPOCHS['labram']}; {_epochs(out_dir, 'LaBraM-8-reg')}", opt_fm,
         str(n_seed('LaBraM-8-reg'))),
        ("LaBraM, authors' recipe", raw200, 'as LaBraM', 'as LaBraM',
         search_deep(rec['max_epochs']) + ('; every training window' if rec.get('stride') == 1 else ''),
         f"{rec['max_epochs']}; {_epochs(out_dir, 'LaBraM-8-reg-recipe')}", opt_lr, str(n_seed('LaBraM-8-reg-recipe'))),
    ]
    # P9-M fatigue / vigilance networks (vig/fatigue_nets.py)
    if (out_dir / 'realtime__VIGNet-8-reg').exists():
        rows += [
            ('VIGNet', de + r' (original: 17 electrodes $\times$ 25 2-Hz bands); output layer: 1 unit (regression) '
             r'or 3 (classes)', no_pre,
             f'DE z-scored per session (real time: {cal}); no alignment', search_deep(E0),
             f'{E0}; {_epochs(out_dir, "VIGNet-8-reg")}', f"{o['vignet']['cls']}, lr {_sci(o['vignet']['lr'])}, batch {bs}",
             str(n_seed('VIGNet-8-reg'))),
            (r'Interpretable\-CNN', raw128 + r' (original: 30 electrodes $\times$ 3\,s at 128\,Hz); output layer: '
             r'1 unit or 3 classes (original: 2); batch norm with running statistics', no_pre, ea, search_deep(E0),
             f'{E0}; {_epochs(out_dir, "ICNN-8-reg")}', f"{o['icnn']['cls']}, lr {_sci(o['icnn']['lr'])}, batch {bs}",
             str(n_seed('ICNN-8-reg')))]
    if (out_dir / 'realtime__GRU-8-reg').exists():       # 2026-12-22 temporal baseline
        rows += [('GRU (temporal baseline)', de + f' of the last {CALIB_WINDOWS} windows', no_pre,
                  f'DE z-scored per session (real time: {cal}), clipped to $\\pm$10; no alignment', search_deep(E0),
                  f'{E0}; {_epochs(out_dir, "GRU-8-reg")}',
                  f"{o['gru']['cls']}, lr {_sci(o['gru']['lr'])}, batch {bs}, dropout {EEGNET_HP['dropout']}",
                  str(n_seed('GRU-8-reg')))]
    rr = r'>{\raggedright\arraybackslash}'
    head = (r'Network & Input & Electrodes $\to$ pre-training montage & Per-session normalisation / alignment & '
            r'Chosen in the inner 4-fold CV & Epoch cap; chosen, median [range] & Optimiser & Seeds \\')
    # sized for the supplement (article, 2.2-cm margins = 16.6-cm text width; needs array and longtable: it spans two pages)
    body = [r'{\scriptsize\setlength{\tabcolsep}{3pt}',
            r'\begin{longtable}{' + rr + 'p{1.9cm}' + rr + 'p{2.2cm}' + rr + 'p{2.1cm}' + rr + 'p{2.0cm}' + rr +
            'p{2.0cm}' + rr + 'p{1.5cm}' + rr + 'p{2.1cm}c}',
            r'\caption{Training settings of the deep networks (real-time protocol unless stated). Epochs chosen: median and range '
            r'over the 21 outer folds.}\label{tab:deepsettings}\\', r'\toprule', head, r'\midrule', r'\endfirsthead',
            r'\toprule', head, r'\midrule', r'\endhead']
    body += [' & '.join(r) + r' \\ \addlinespace' for r in rows]
    body += [r'\bottomrule', r'\end{longtable}}']
    (gen / 'tab_deep_settings.tex').write_text('\n'.join(body) + '\n', encoding='utf-8')


# ----------------------------------------------------------------------------- G
def _level(out_dir):
    """lev@<key>@<rho|p>: ridge (no VM), vm (per-fold, as Table 2), vmcommon (one set of VM coefficients), vmpm (only
    the training-output mean varies), ridgeadj / eogadj / ldsadj (training-mean shift removed); lev@loo@<label|pred>
    (Spearman of the training mean label / prediction with the left-out subject's mean PERCLOS)."""
    f = out_dir / 'p9_level.csv'
    if not f.exists():
        return
    D = pd.read_csv(f).set_index('check')
    keys = {'Ridge-8 (no VM)': 'ridge', 'Ridge-8 + VM, per-fold coefficients (Table 2)': 'vm',
            'Ridge-8 + VM, one set of coefficients for all folds': 'vmcommon',
            'VM: only the training-output mean varies by fold': 'vmpm',
            'Ridge-8 (realtime), training-mean shift removed': 'ridgeadj',
            'Ridge-EOG (realtime), training-mean shift removed': 'eogadj',
            'Ridge-8-LDScalib (offline), training-mean shift removed': 'ldsadj'}
    for c, k in keys.items():
        if c in D.index:
            _m(f'lev@{k}@rho', D.loc[c, 'rho'], '{:.2f}')
            _m(f'lev@{k}@p', D.loc[c, 'p'], 'P')
    js = json.loads((out_dir / 'p9_level.json').read_text())
    _m('lev@loo@label', js['rho_trainlabelmean_vs_leftout'], '{:.2f}')
    _m('lev@loo@pred', js['rho_trainpredmean_vs_leftout'], '{:.2f}')


# ----------------------------------------------------------------------------- H
def _bw50(out_dir, gen):
    """bw50@<run>@<r|ccc|rmse> (1-50 Hz, seed mean), bw40@<run>@<metric> (the same seeds at 1-40 Hz),
    bw50@<run>@<metric>@<diff|lo|hi|p> (Ridge-8 - network, Holm), bw50vs40@<run>@<metric>@<diff|lo|hi|p>,
    bw50@<run>@seeds; run = EEGNet-8-reg / Conformer-8-reg."""
    f = out_dir / 'p9_bw50.csv'
    if not f.exists():
        print('  P9-H: no p9_bw50.csv (python run_all.py p9 after the p9_bw50 runs) -- tab_bw50 skipped')
        return
    from .p9 import BW_NETS
    from .paper import fmt_p
    D = pd.read_csv(f)
    run = BW_NETS
    for r in D.itertuples():
        k = run[r.network]
        if r.comparison == 'Ridge-8 - network':
            pre = f'bw{r.band}@{k}@{r.metric}'
            _m(pre, r.value)
            if r.band == 50:
                for c in ('diff', 'ci_lo', 'ci_hi'):
                    _m(f'{pre}@{c.replace("ci_", "")}', getattr(r, c))
                _m(f'{pre}@p', r.p_holm, 'P')
                _m(f'bw50@{k}@seeds', int(r.seeds), '{:d}')
        else:
            pre = f'bw50vs40@{k}@{r.metric}'
            for c in ('diff', 'ci_lo', 'ci_hi'):
                _m(f'{pre}@{c.replace("ci_", "")}', getattr(r, c))
            _m(f'{pre}@p', r.p_holm, 'P')
    Mn = pd.read_csv(out_dir / 'p9_bw50_means.csv')
    rg = Mn[Mn.network == 'Ridge-8'].iloc[0]

    def ci(g):
        p = '$' + fmt_p(g.p_holm) + '$'
        return f'{g["diff"]:+.3f} [{g.ci_lo:+.3f}, {g.ci_hi:+.3f}]', (r'{\boldmath' + p + '}' if g.p_holm < 0.05 else p)
    body = [r'\begin{tabular}{llccccc}', r'\toprule',
            r'Network & Band-pass & $r$ & CCC & RMSE & $\Delta r$ vs.\ Ridge-8 [95\% CI] & $p_{\text{Holm}}$ \\',
            r'\midrule', f'Ridge-8 (DE, 4--50\\,Hz) & -- & {rg.r:.3f} & {rg.ccc:.3f} & {rg.rmse:.3f} & & \\\\', r'\midrule']
    for lab in run:
        for band in (40, 50):
            x = Mn[(Mn.network == lab) & (Mn.band == band)]
            g = D[(D.comparison == 'Ridge-8 - network') & (D.network == lab) & (D.band == band) & (D.metric == 'r')]
            if not len(x) or not len(g):
                continue
            c, p = ci(g.iloc[0])
            body.append(f'{lab if band == 40 else ""} & 1--{band}\\,Hz & {x.r.iloc[0]:.3f} & {x.ccc.iloc[0]:.3f} & '
                        f'{x.rmse.iloc[0]:.3f} & {c} & {p} \\\\')
        g = D[(D.comparison != 'Ridge-8 - network') & (D.network == lab) & (D.metric == 'r')]
        if len(g):
            c, p = ci(g.iloc[0])
            body.append(f' & 50 $-$ 40\\,Hz & & & & {c} & {p} \\\\')
        body.append(r'\midrule')
    body[-1] = r'\bottomrule'
    body.append(r'\multicolumn{7}{p{0.95\linewidth}}{\footnotesize $\Delta r$: Ridge-8 $-$ network (positive = Ridge-8 '
                r"higher); ``50 $-$ 40\,Hz'': 1--50\,Hz"
                r' $-$ 1--40\,Hz for the same network and seeds. Seed means of '
                + str(int(D.seeds.max())) + r' seeds; 95\% CI by subject bootstrap; Holm over the two networks. '
                r'No notch filter, so 1--50\,Hz includes part of the 50\,Hz mains line.} \\')
    body.append(r'\end{tabular}')
    (gen / 'tab_bw50.tex').write_text('\n'.join(body) + '\n', encoding='utf-8')


FATIGUE = {'VIGNet': 'VIGNet', 'ICNN': 'InterpretableCNN'}     # P9-N: EEG-Deformer stopped, not in the paper


def _fatigue_cao(out_dir):
    """P9-M, Cao 2019 real time, our 8 electrodes: fat@cao@<VIGNet|ICNN>@<r|ccc|rmse>@<mean|diff|ci_lo|ci_hi|p>
    (diff = Ridge - network, RMSE network - Ridge, as \\eqv; subject bootstrap 95% CI; p = Wilcoxon, Holm over the
    two networks, family 'P9 fatigue networks ours8 (Ridge)' of vig/cao_report.py); fat@cao@Ridge@<metric>@mean."""
    cdir = out_dir / 'cao'
    if not any((cdir / f'realtime__{k}-ours8-reg' / 'predictions.npz').exists() for k in FATIGUE):
        return
    from .cao_data import load_meta as cao_meta
    from .cao_report import load_runs, score, tests
    from .equiv import paired
    S, _ = score(cao_meta(), load_runs(cdir))
    T = tests(S)
    ref = S[('realtime', 'Ridge-ours8')]
    for m in ('r', 'ccc', 'rmse'):
        _m(f'fat@cao@Ridge@{m}@mean', float(np.mean([v[m] for v in ref.values()])))
    for k in FATIGUE:
        b = S.get(('realtime', f'{k}-ours8-reg'))
        if b is None:
            continue
        for m in ('r', 'ccc', 'rmse'):
            d = paired(ref, b, m)
            _m(f'fat@cao@{k}@{m}@mean', d['mean_deep'])
            for f in ('diff', 'ci_lo', 'ci_hi'):
                _m(f'fat@cao@{k}@{m}@{f}', d[f], '{:+.3f}')
            t = T[(T['mode'] == 'realtime') & (T.A == 'Ridge-ours8') & (T.B == f'{k}-ours8-reg') & (T.metric == m)]
            if len(t):
                _m(f'fat@cao@{k}@{m}@p', float(t.p_holm.iloc[0]), 'P')


def p9_assets(out_dir, gen):
    out_dir, gen = Path(out_dir), Path(gen)
    M.clear()
    _latency(out_dir, gen)
    _nosmooth(out_dir)
    _cao(out_dir)
    _deep_settings(out_dir, gen)
    _level(out_dir)
    _bw50(out_dir, gen)
    _fatigue_cao(out_dir)
    lines = ['% generated by vig/p9_assets.py -- do not edit', r'\makeatletter']
    lines += [f'\\expandafter\\def\\csname rv@{k}\\endcsname{{{v}}}' for k, v in sorted(M.items())]
    lines += [r'\makeatother',
              r'\providecommand{\rv}[1]{\ifcsname rv@#1\endcsname\csname rv@#1\endcsname\else\textbf{??}\fi}']
    (gen / 'p9.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    pd.DataFrame(sorted(M.items()), columns=['key', 'value']).to_csv(out_dir / 'p9_macros.csv', index=False)
