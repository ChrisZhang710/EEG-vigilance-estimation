"""
LaTeX assets of P6-2 (Cao 2019 full protocol) and P6-3 (ds004902 topography), written by `python run_all.py paper`:
  report/generated/tab_cao_bench.tex, tab_cao_montage.tex, tab_cao_frontal.tex, tab_replication.tex, cao.tex
  (macros \\cao{key}); report/figures/cao_montage.pdf, cao_topo.pdf, ds_topo.pdf.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .cao_data import CH30, load_meta
from .cao_report import MT_ORDER, ridge_all30

LAB = {'ours8': 'our 8 (Unicorn positions)', 'cao8': 're-selected 8 (nested greedy)', 'frontal': 'frontal (8)',   # P9: readable
       'frontal-noFp': 'frontal without Fp1/Fp2 (6)', 'unicorn-default': 'Unicorn default (8)', 'all30': 'all 30'}
BAND_LAB = {'d1_4': '1--4 Hz', 'b14_31': '14--31 Hz', 'g31_40': '31--40 Hz', 'g40_50': '40--50 Hz'}


def _f(v, d=3):
    return '--' if v is None or not np.isfinite(v) else f'{v:.{d}f}'


def cao_assets(S_seed, out_dir, gen, fig_dir, plt, col):
    from .paper import _tab, fmt_p
    out_dir, gen, fig_dir = Path(out_dir), Path(gen), Path(fig_dir)
    cdir = out_dir / 'cao'
    L = ['\\makeatletter']

    def put(k, v):
        L.append(f'\\expandafter\\def\\csname cao@{k}\\endcsname{{{v}}}')

    def finish():
        L.extend(['\\makeatother',
                  r'\newcommand{\cao}[1]{\ifcsname cao@#1\endcsname\csname cao@#1\endcsname\else\textbf{??}\fi}'])
        (gen / 'cao.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')

    # ---- P6-3: ds004902 topography
    dsf = out_dir / 'ds004902_topo.csv'
    if dsf.exists():
        from .ds_topo import fig_topo, summary
        Tt = pd.read_csv(dsf)
        for k, v in summary(Tt).items():
            put(f'ds@{k}', f'{v:.2f}' if isinstance(v, float) else v)
        put('ds@n', int(Tt.n.iloc[0]))
        fig_topo(plt, Tt, fig_dir / 'ds_topo.pdf')
    if not (cdir / 'cao_summary.csv').exists():
        return finish()
    M = pd.read_csv(cdir / 'cao_summary.csv')
    T = pd.read_csv(cdir / 'cao_tests.csv')
    E = pd.read_csv(cdir / 'cao_equiv.csv') if (cdir / 'cao_equiv.csv').stat().st_size > 5 else pd.DataFrame()
    A = pd.read_csv(cdir / 'cao_alarm_summary.csv')
    AT = pd.read_csv(cdir / 'cao_alarm_tests.csv')
    F = pd.read_csv(cdir / 'cao_frontal_checks.csv')
    leak = json.loads((cdir / 'cao_leakage.json').read_text())

    def g(mode, run, m):
        r = M[(M['mode'] == mode) & (M.run == run)]
        return float(r[m].iloc[0]) if len(r) and m in M and np.isfinite(r[m].iloc[0]) else np.nan

    def ph(mode, a, b, m):
        r = T[(T['mode'] == mode) & (T.A == a) & (T.B == b) & (T.metric == m)]
        return float(r.p_holm.iloc[0]) if len(r) else np.nan

    for r in M.itertuples():
        for m in ('r', 'ccc', 'rmse', 'sdratio', 'skill', 'macroF1', 'balAcc'):
            v = getattr(r, m, np.nan)
            if v is not None and np.isfinite(v):
                put(f'{r.mode}@{r.run}@{m}', f'{v:.3f}' if m != 'sdratio' else f'{v:.2f}')
    for r in T.itertuples():
        put(f'p@{r.mode}@{r.A}@{r.B}@{r.metric}', fmt_p(r.p_holm))
    for k, v in leak.items():
        put(f'leak@{k}', f'{100 * v:.1f}')
    for r in A.itertuples():
        put(f'alarm@{r.system}@det', f'{100 * r.det_rate:.0f}')
        put(f'alarm@{r.system}@fa', f'{r.fa_h:.2f}')
        put(f'alarm@{r.system}@rand', f'{100 * r.rand_det_rate:.0f}')
    for r in AT.itertuples():
        put(f'alarmp@{r.A}@{r.B}@{r.metric}', fmt_p(r.p_holm))
    for r in F.itertuples():
        put(f'eye@{r.region}@{r.band}@rho', f'{r.mean_rho:+.2f}')
        put(f'eye@{r.region}@{r.band}@p', fmt_p(r.p_holm))
        put(f'eye@{r.region}@{r.band}@pos', f'{r.n_pos}/{r.n}')
    if len(E):
        for r in E.itertuples():
            k = f'eqv@{r.mode}@{r.reference}@{r.model}@{r.metric}'
            put(k + '@diff', f'{r.diff:+.3f}'); put(k + '@minm', f'{r.min_margin:.3f}')
            put(k + '@pni', fmt_p(r.p_noninf_holm)); put(k + '@ptost', fmt_p(r.p_tost_holm))

    # ---- electrode sets
    rows = []
    for mode, ml in (('realtime', 'Real time'), ('offline', 'Offline')):
        for i, mt in enumerate(MT_ORDER):
            cells = []
            for run, m in ((f'Ridge-{mt}', 'r'), (f'Ridge-{mt}', 'ccc'), (f'Ridge-{mt}', 'rmse'),
                           (f'LR-{mt}', 'macroF1'), (f'LR-{mt}', 'balAcc')):
                ref = 'Ridge-ours8' if run.startswith('Ridge') else 'LR-ours8'
                p = ph(mode, ref, run, m) if mt != 'ours8' else np.nan
                cells.append(_f(g(mode, run, m)) + (r'$^{*}$' if np.isfinite(p) and p < 0.05 else ''))
            rows.append(f'{ml if i == 0 else ""} & {LAB[mt]} & ' + ' & '.join(cells))
        if mode == 'realtime':
            rows.append(r'\midrule')
    _tab('tab_cao_montage.tex', r'Mode & Electrodes & $r$ & CCC & RMSE & macro-F1 & bal.\ acc.', rows, 'llccccc')

    # ---- models on ours8 / all30
    rows = []
    for mode, ml in (('realtime', 'Real time'), ('offline', 'Offline')):
        first = True
        for mt in ('ours8', 'all30'):
            for name, reg, cls in (('Ridge / LR', f'Ridge-{mt}', f'LR-{mt}'), ('Ridge + VM', f'Ridge-{mt}-VM', None),
                                   ('EEGNet', f'EEGNet-{mt}-reg', f'EEGNet-{mt}-cls'),
                                   ('EEGNet, incremental EA', f'EEGNet-{mt}-reg-incEA', f'EEGNet-{mt}-cls-incEA'),
                                   ('EEG-Conformer', f'Conformer-{mt}-reg', f'Conformer-{mt}-cls'),
                                   ('CBraMod probe', f'Probe-{mt}-reg', f'Probe-{mt}-cls'),
                                   # P9-M fatigue networks (regression only)
                                   ('VIGNet', f'VIGNet-{mt}-reg', None), ('InterpretableCNN', f'ICNN-{mt}-reg', None)):
                cells = []
                for run, m, ref in ((reg, 'r', f'Ridge-{mt}'), (reg, 'ccc', f'Ridge-{mt}'), (reg, 'rmse', f'Ridge-{mt}'),
                                    (reg, 'sdratio', None), (cls, 'macroF1', f'LR-{mt}'), (cls, 'balAcc', f'LR-{mt}')):
                    v = g(mode, run, m) if run else np.nan
                    p = ph(mode, ref, run, m) if (ref and run and run != ref) else np.nan
                    cells.append((_f(v, 2) if m == 'sdratio' else _f(v)) + (r'$^{*}$' if np.isfinite(p) and p < 0.05 else ''))
                if all(c == '--' for c in cells):
                    continue
                rows.append(f'{ml if first else ""} & {name} ({mt}) & ' + ' & '.join(cells))
                first = False
        if mode == 'realtime':
            rows.append(r'\midrule')
    _tab('tab_cao_bench.tex', r'Mode & Model & $r$ & CCC & RMSE & $\sigma_{\hat y}/\sigma_y$ & macro-F1 & bal.\ acc.',
         rows, 'llcccccc')

    # ---- eye / muscle checks
    rows = [f'{r.region} & {BAND_LAB.get(r.band, r.band)} & {r.mean_rho:+.2f} & {r.n_pos}/{r.n} & ${fmt_p(r.p_holm)}$'
            for r in F.itertuples()]
    _tab('tab_cao_frontal.tex', r'Region & Band (log power) & mean $\rho$ with log RT & $\rho>0$ & $p_{\text{Holm}}$',
         rows, 'llccc')

    # ---- replication: SEED-VIG vs Cao 2019
    def seed(mode, run, m):
        sc = S_seed.get((mode, run))
        return float(np.mean([v[m] for v in sc.values()])) if sc else np.nan
    s_det = s_rand = np.nan
    sa = out_dir / 'alarm_extra_summary.csv'
    if sa.exists():
        sa = pd.read_csv(sa)
        sa = sa[sa.analysis == 'classifiers / random']        # the block where both were run with the same rule
        x = sa[(sa.events == 'abs') & (sa.system == 'Ridge-8, relative')]
        y = sa[(sa.events == 'abs') & (sa.system == 'Random alarm, same rate')]
        s_det = float(x.det_rate.iloc[0]) if len(x) else np.nan
        s_rand = float(y.det_rate.iloc[0]) if len(y) else np.nan
    sl = {}
    txt = (gen / 'numbers.tex').read_text(encoding='utf-8') if (gen / 'numbers.tex').exists() else ''
    for k in ('LR-8-random10fold', 'LR-8-LOSubO', 'EEGNet-8-random10fold', 'EEGNet-8-LOSubO'):
        m_ = re.search(r'res@leak@' + re.escape(k) + r'@acc\}\{([0-9.]+)\}', txt)
        sl[k] = float(m_.group(1)) if m_ else np.nan
    cr = A[A.system == 'Ridge-ours8']
    c_det = float(cr.det_rate.iloc[0]) if len(cr) else np.nan
    c_rand = float(cr.rand_det_rate.iloc[0]) if len(cr) else np.nan
    lk = lambda k: 100 * leak.get(k, np.nan)
    # P9 (second mock review, minor 4): one primary random comparator, the circular-shift surrogate, in both datasets
    # (SEED-VIG: P8, runs/<date>/p8_alarm_surrogates.json; Cao 2019: P9, p9_cao_circular.json, Holm over the P6-2 alarm
    # systems as the earlier random-alarm family); falls back to the random alarm with the same count if either is missing.
    sj, cj = out_dir / 'p8_alarm_surrogates.json', out_dir / 'p9_cao_circular.json'
    if sj.exists() and cj.exists():
        J8, J9 = json.loads(sj.read_text()), json.loads(cj.read_text())
        alarm_row = (r'Alarm: detection vs.\ circular-shift surrogate$^\dagger$',
                     f'{_f(100 * J8["real_det"], 0)} vs {_f(100 * J8["circular_mean"], 0)}\\%',
                     f'{_f(100 * J9["real_det"], 0)} vs {_f(100 * J9["circular_mean"], 0)}\\%')
        # O1 (2026-12-14): 'weakly' = same direction and significant per participant before Holm, not after
        # (Cao: 12 better / 4 worse, p = 0.007, Holm over the P6-2 alarm systems p = 0.079)
        alarm_verdict = ('yes' if J9['p_holm'] < 0.05 else
                         'weakly' if J9['p_subjects'] < 0.05 and J9['real_det'] > J9['circular_mean'] else 'no')
    else:
        alarm_row = (r'Alarm: detection vs.\ random alarms (same count)', f'{_f(100 * s_det, 0)} vs {_f(100 * s_rand, 0)}\\%',
                     f'{_f(100 * c_det, 0)} vs {_f(100 * c_rand, 0)}\\%')
        alarm_verdict = 'no'
    claims = [
        ('Random window splits inflate accuracy (LR)', f'{_f(sl["LR-8-random10fold"], 1)} vs {_f(sl["LR-8-LOSubO"], 1)}\\%',
         f'{_f(lk("LR-ours8-random10fold"), 1)} vs {_f(lk("LR-ours8-LOSubO"), 1)}\\%'),
        ('Random window splits inflate accuracy (EEGNet)',
         f'{_f(sl["EEGNet-8-random10fold"], 1)} vs {_f(sl["EEGNet-8-LOSubO"], 1)}\\%',
         f'{_f(lk("EEGNet-ours8-random10fold"), 1)} vs {_f(lk("EEGNet-ours8-LOSubO"), 1)}\\%'),
        (r'Real time keeps the trend (Ridge $r$, offline $\to$ real time)',
         f'{_f(seed("offline", "Ridge-8", "r"))} $\\to$ {_f(seed("realtime", "Ridge-8", "r"))}',
         f'{_f(g("offline", "Ridge-ours8", "r"))} $\\to$ {_f(g("realtime", "Ridge-ours8", "r"))}'),
        ('Real time loses the classes (LR macro-F1)',
         f'{_f(seed("offline", "LR-8", "macroF1"))} $\\to$ {_f(seed("realtime", "LR-8", "macroF1"))}',
         f'{_f(g("offline", "LR-ours8", "macroF1"))} $\\to$ {_f(g("realtime", "LR-ours8", "macroF1"))}'),
        (r'Scale collapse in real time ($\sigma_{\hat y}/\sigma_y$, Ridge)', _f(seed('realtime', 'Ridge-8', 'sdratio'), 2),
         _f(g('realtime', 'Ridge-ours8', 'sdratio'), 2)),
        ('Variance matching raises CCC (real time)',
         f'{_f(seed("realtime", "Ridge-8", "ccc"))} $\\to$ {_f(seed("realtime", "Ridge-8-VM", "ccc"))}',
         f'{_f(g("realtime", "Ridge-ours8", "ccc"))} $\\to$ {_f(g("realtime", "Ridge-ours8-VM", "ccc"))}'),
        (r'Linear vs.\ EEGNet (real-time $r$)',
         f'{_f(seed("realtime", "Ridge-8", "r"))} vs {_f(seed("realtime", "EEGNet-8-reg", "r"))}',
         f'{_f(g("realtime", "Ridge-ours8", "r"))} vs {_f(g("realtime", "EEGNet-ours8-reg", "r"))}'),
        (r'Linear vs.\ EEGNet with incremental EA (real-time $r$)',
         f'{_f(seed("realtime", "Ridge-8", "r"))} vs {_f(seed("realtime", "EEGNet-8-reg-incEA", "r"))}',
         f'{_f(g("realtime", "Ridge-ours8", "r"))} vs {_f(g("realtime", "EEGNet-ours8-reg-incEA", "r"))}'),
        (r'Linear vs.\ EEG-Conformer (real-time $r$)',
         f'{_f(seed("realtime", "Ridge-8", "r"))} vs {_f(seed("realtime", "Conformer-8-reg", "r"))}',
         f'{_f(g("realtime", "Ridge-ours8", "r"))} vs {_f(g("realtime", "Conformer-ours8-reg", "r"))}'),
        alarm_row,
    ]
    # replicated? (judgement from the tests reported in the paper, Section "What replicates")
    def deep(run):                        # 2026-12-27: say so when the network is higher, if not significantly
        return ('yes (deep higher, n.s.)' if g('realtime', run, 'r') > g('realtime', 'Ridge-ours8', 'r')
                else 'yes (no deep advantage)')
    verdict = ['weaker', 'weaker', 'mostly', 'yes', 'yes', 'yes, but RMSE worse', deep('EEGNet-ours8-reg'), deep('EEGNet-ours8-reg-incEA'),
               deep('Conformer-ours8-reg'), alarm_verdict]   # P9-I: no non-inferiority claim in the main text
    # mock review 3 (2026-12-14), major 1: the same post hoc output correction for every model, CCC, both datasets
    # (SEED-VIG: p8_symvm_*.csv; Cao 2019: p8_cao_symvm_*.csv, our 8 electrodes; pooled SD of the other subjects)
    s8, s9, t9 = out_dir / 'p8_symvm_summary.csv', out_dir / 'p8_cao_symvm_summary.csv', out_dir / 'p8_cao_symvm_tests.csv'
    if s8.exists() and s9.exists() and t9.exists():
        S8 = pd.read_csv(s8)
        S8 = S8[S8.vm == 'pooled'].set_index('run').ccc
        S9 = pd.read_csv(s9)
        S9 = S9[(S9.montage == 'ours8') & (S9.vm == 'pooled')].set_index('run').ccc
        T9 = pd.read_csv(t9)
        T9 = T9[(T9.montage == 'ours8') & (T9.vm == 'pooled') & (T9.metric == 'ccc')]
        d8 = S8.drop([k for k in ('Ridge-8', 'Index-8') if k in S8.index])
        d9 = S9.drop([k for k in ('Ridge-ours8',) if k in S9.index])
        # mock review 2026-12-22, major 5: the fixed spectral index (Cao: learning curve at n = 26, all training subjects)
        lcs = out_dir / 'lc' / 'lc_tests.csv'
        if lcs.exists():
            LC = pd.read_csv(lcs)
            LC = LC[(LC.dataset == 'cao') & (LC.n == 26) & (LC.metric == 'r') & (LC.model == 'Index-8')]
            claims.insert(len(claims) - 1, (r'Linear vs.\ fixed spectral index (real-time $r$)$^\dagger$',
                          f'{_f(seed("realtime", "Ridge-8", "r"))} vs {_f(seed("realtime", "Index-8", "r"))}',
                          f'{_f(g("realtime", "Ridge-ours8", "r"))} vs {_f(float(LC.value.iloc[0]))}'))
            verdict.insert(len(verdict) - 1, 'yes (index close)' if float(LC.p.iloc[0]) > 0.05 else 'no')
        claims.insert(len(claims) - 1, (r'Linear vs.\ best deep model, same output correction (CCC)$^\dagger$',
                       f'{_f(S8["Ridge-8"])} vs {_f(d8.max())}', f'{_f(S9["Ridge-ours8"])} vs {_f(d9.max())}'))
        nm = {'Probe-ours8-reg': 'probe', 'VIGNet-ours8-reg': 'VIGNet', 'EEGNet-ours8-reg': 'EEGNet',
              'Conformer-ours8-reg': 'EEG-Conformer', 'ICNN-ours8-reg': 'InterpretableCNN'}
        hi = T9[(T9.p_holm < 0.05) & (T9.model > T9.ridge)].sort_values('model', ascending=False)
        verdict.insert(len(verdict) - 1, f'no ({", ".join(nm.get(r_, r_) for r_ in hi.run)} higher)' if len(hi) else 'yes (no deep advantage)')
    # mock review 4 (2026-12-14), minor 2: report the planned control (random alarm, same count) before the post hoc
    # circular-shift surrogate; same verdict rule (Holm over the P6-2 alarm systems)
    if sj.exists() and cj.exists():
        rt_ = AT[(AT.metric == 'det_rate vs random') & (AT.A == 'Ridge-ours8')]
        if len(rt_):
            rp_, rh_ = float(rt_.p.iloc[0]), float(rt_.p_holm.iloc[0])
            claims.insert(len(claims) - 1, (r'Alarm: detection vs.\ random alarm, same count',
                                            f'{_f(100 * s_det, 0)} vs {_f(100 * s_rand, 0)}\\%',
                                            f'{_f(100 * c_det, 0)} vs {_f(100 * c_rand, 0)}\\%'))
            verdict.insert(len(verdict) - 1, 'yes' if rh_ < 0.05 else
                           'weakly' if rp_ < 0.05 and c_det > c_rand else 'no')
    _tab('tab_replication.tex', r'Finding & SEED-VIG (21 people, PERCLOS) & Cao 2019 (27 people, log RT) & Replicated?',
         [f'{a} & {b} & {c} & {v}' for (a, b, c), v in zip(claims, verdict)], 'p{5.6cm}ccl')

    # ---- figures
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    for ax, (pref, m, ttl) in zip(axes, (('Ridge', 'r', 'Ridge: $r$ with log RT'), ('LR', 'macroF1', 'LR: macro-F1'))):
        for k_, (mode, c) in enumerate((('realtime', col['rt']), ('offline', col['off']))):
            ax.barh(np.arange(len(MT_ORDER)) + (k_ - 0.5) * 0.38, [g(mode, f'{pref}-{mt}', m) for mt in MT_ORDER],
                    height=0.36, color=c, label='real time' if mode == 'realtime' else 'offline')
        ax.set_yticks(range(len(MT_ORDER)), [LAB[mt] for mt in MT_ORDER] if pref == 'Ridge' else [''] * len(MT_ORDER),
                      fontsize=7)
        ax.invert_yaxis(); ax.set_title(ttl, fontsize=9); ax.grid(axis='y', visible=False)
    axes[0].legend(frameon=False, fontsize=7, loc='lower right')
    fig.tight_layout(); fig.savefig(fig_dir / 'cao_montage.pdf'); plt.close(fig)
    try:
        import mne
        W, Ap, lam = ridge_all30(load_meta(), cdir)
        put('topo@lambda', f'{lam:g}')
        mont = mne.channels.make_standard_montage('standard_1005')
        lut = {n.upper(): n for n in mont.ch_names}
        info = mne.create_info([lut[c] for c in CH30], 500.0, 'eeg')
        info.set_montage(mont)
        fig, axes = plt.subplots(2, 4, figsize=(8.5, 4.4))
        for i, (Mx, name) in enumerate(((W, 'weight'), (Ap, 'activation pattern'))):
            vmax = float(np.abs(Mx).max())
            for b, band in enumerate(('theta', 'alpha', 'beta', 'gamma')):
                im, _ = mne.viz.plot_topomap(Mx[:, b], info, axes=axes[i, b], show=False, cmap='RdBu_r',
                                             vlim=(-vmax, vmax), contours=0)
                if i == 0:
                    axes[i, b].set_title(band, fontsize=9)
            axes[i, 0].set_ylabel(name, fontsize=8)
            fig.colorbar(im, ax=list(axes[i]), shrink=0.7, pad=0.02)
        fig.savefig(fig_dir / 'cao_topo.pdf', bbox_inches='tight'); plt.close(fig)
        fp = [CH30.index(c) for c in ('FP1', 'FP2')]
        po = [CH30.index(c) for c in ('O1', 'OZ', 'O2', 'PZ')]
        for b, band in enumerate(('theta', 'alpha', 'beta', 'gamma')):
            put(f'topo@fp@{band}', f'{Ap[fp, b].mean():+.2f}')
            put(f'topo@post@{band}', f'{Ap[po, b].mean():+.2f}')
    except Exception as ex:                                     # figure only; never break the build
        print('cao topo skipped:', ex)
    return finish()
