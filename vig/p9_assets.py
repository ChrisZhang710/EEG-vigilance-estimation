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
        _m(f'lat@p@{c}', T.loc[c, 'p_holm'], 'P')
        _m(f'lat@praw@{c}', T.loc[c, 'p'], 'P')
        _m(f'lat@ppool@{c}', T.loc[c, 'p_pooled'], 'P')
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
        s = '$' + fmt_p(p) + '$'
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
         f'{Efm}; {_epochs(out_dir, "CBraMod-8-reg")}', opt_fm, '1'),
        ('CBraMod, frozen probe', 'frozen CBraMod embedding (200 per electrode, mean over the 8 patches)',
         'as CBraMod', f'embedding z-scored per session (real time: {cal})',
         f'ridge $\\lambda$: {len(lam)} values, {_sci(min(lam))}--{_sci(max(lam))}; logistic $C$: {len(Cs)} values, '
         f'{_sci(min(Cs))}--{_sci(max(Cs))}; EMA $\\alpha$', f'-- (closed form; $\\lambda$ {_lam(out_dir, "CBraModLP-8-reg")})',
         '--', '--'),                                     # closed-form fits: no random seed
        ('LaBraM, fine-tuned', raw200,
         'learned embedding of each electrode name in the 10--20 list (all 17 SEED-VIG electrodes present)',
         'none (amplitude scaling only, as in pre-training)', search_deep(DEEP_EPOCHS['labram']) +
         '; every 4th training window', f"{DEEP_EPOCHS['labram']}; {_epochs(out_dir, 'LaBraM-8-reg')}", opt_fm, '1'),
        ("LaBraM, authors' recipe", raw200, 'as LaBraM', 'as LaBraM',
         search_deep(rec['max_epochs']) + ('; every training window' if rec.get('stride') == 1 else ''),
         f"{rec['max_epochs']}; {_epochs(out_dir, 'LaBraM-8-reg-recipe')}", opt_lr, '1'),
    ]
    rr = r'>{\raggedright\arraybackslash}'
    head = (r'Network & Input & Electrodes $\to$ pre-training montage & Per-session normalisation / alignment & '
            r'Chosen in the inner 4-fold CV & Epoch cap; chosen, median [range] & Optimiser & Seeds \\')
    # sized for the supplement (article, 2.2-cm margins = 16.6-cm text width; needs the array package)
    body = [r'{\scriptsize\setlength{\tabcolsep}{3pt}',
            r'\begin{tabular}{' + rr + 'p{1.9cm}' + rr + 'p{2.2cm}' + rr + 'p{2.1cm}' + rr + 'p{2.0cm}' + rr +
            'p{2.0cm}' + rr + 'p{1.5cm}' + rr + 'p{2.1cm}c}', r'\toprule', head, r'\midrule']
    body += [' & '.join(r) + r' \\' for r in rows]
    body += [r'\bottomrule', r'\end{tabular}}']
    (gen / 'tab_deep_settings.tex').write_text('\n'.join(body) + '\n', encoding='utf-8')


def p9_assets(out_dir, gen):
    out_dir, gen = Path(out_dir), Path(gen)
    M.clear()
    _latency(out_dir, gen)
    _nosmooth(out_dir)
    _cao(out_dir)
    _deep_settings(out_dir, gen)
    lines = ['% generated by vig/p9_assets.py -- do not edit', r'\makeatletter']
    lines += [f'\\expandafter\\def\\csname rv@{k}\\endcsname{{{v}}}' for k, v in sorted(M.items())]
    lines += [r'\makeatother',
              r'\providecommand{\rv}[1]{\ifcsname rv@#1\endcsname\csname rv@#1\endcsname\else\textbf{??}\fi}']
    (gen / 'p9.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    pd.DataFrame(sorted(M.items()), columns=['key', 'value']).to_csv(out_dir / 'p9_macros.csv', index=False)
