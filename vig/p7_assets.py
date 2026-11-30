"""
P7 (2026-11-27) tables, macros and figures for the paper; called by vig.paper.paper(). Every part is skipped (with a
note) when its results do not exist yet, so `paper` never fails because a P7 run is missing.

  report/generated/tab_ea.tex, tab_fm_fair.tex, tab_calib_robust.tex, tab_artefact.tex, tab_alarm_timing.tex,
  tab_cao_raw.tex, tab_cao_ref.tex, tab_nested_freq.tex, p7.tex (macros \\psv{key}); figures/fm_curves.pdf
  runs/<date>/p7_alarms.csv (alarm operating points of the P7 regression runs)

Macro keys (\\psv{...}): ea@<run>@<metric>, fm@<run>@<metric>, rob@..., art@<p>@<std|rob>@<metric>, tim@..., ovl@<step>@...,
caoraw@..., caoref@<variant>@..., nf@<electrode>, alm@<run>@<det|fa>.
"""
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

M = {}          # macro key -> text
MLAB = {'r': '$r$', 'ccc': 'CCC', 'rmse': 'RMSE', 'macroF1': 'macro-F1', 'balAcc': r'bal.\ acc.'}


def _m(key, v, fmt='{:.3f}'):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '--'
    if fmt == 'P':                                   # p-value, math-mode string (use inside $...$)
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


def _holm_p(T, fam_prefix, A, B, m):
    t = T[T.family.str.startswith(fam_prefix) & (T.A == A) & (T.B == B) & (T.metric == m)] if len(T) else T
    return float(t.p_holm.iloc[0]) if len(t) else None


def _star(cell, p):
    return cell + r'$^{*}$' if p is not None and p < 0.05 else cell


# ----------------------------------------------------------------------------- alarms of the P7 regression runs
P7_ALARM_RUNS = ['EEGNet-8-reg-noEA', 'EEGNet-8-reg-incEA', 'EEGNet-8-reg-EAtr-incEAte', 'Conformer-8-reg-noEA',
                 'Conformer-8-reg-incEA', 'Conformer-8-reg-EAtr-incEAte',
                 'CBraMod-8-reg-partial', 'CBraMod-8-reg-full']


def p7_alarms(out_dir):
    """Relative rule, PERCLOS >= 0.70 events, nested operating point (P1-7) for every finished P7 regression run;
    the reference systems are read from alarm_summary.csv."""
    from .alarms import nested_operating_point, sessions, sweep
    from .data import load_meta
    out_dir = Path(out_dir)
    path = out_dir / 'p7_alarms.csv'
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=['run'])
    meta = None
    rows = [r for r in done.to_dict('records')]
    for n in P7_ALARM_RUNS:
        if n in set(done.run) or not (out_dir / f'realtime__{n}' / 'predictions.npz').exists():
            continue
        meta = meta if meta is not None else load_meta()
        out = np.load(out_dir / f'realtime__{n}' / 'predictions.npz')['out']
        info = json.loads((out_dir / f'realtime__{n}' / 'exp.json').read_text())
        op = nested_operating_point(sweep(sessions(meta, {n: out}, {n: info}), n, 'rel', 'abs'))
        d = np.concatenate([np.asarray(x, float) for x in op.delays]) if op.delays.map(len).sum() else np.array([])
        rows.append(dict(run=n, n_events=int(op.n_ev.sum()), detected=int(op.det.sum()),
                         det_rate=op.det.sum() / op.n_ev.sum(), fa_h=op.fa.sum() / op.hours.sum(),
                         delay_median_s=float(np.median(d)) if len(d) else np.nan))
        pd.DataFrame(rows).to_csv(path, index=False)
    A = pd.DataFrame(rows)
    ref = pd.read_csv(out_dir / 'alarm_summary.csv')
    ref = ref[ref.events == 'abs']
    for sysname, run in (('Ridge-8, relative', 'Ridge-8'), ('EEGNet-8-reg, relative', 'EEGNet-8-reg'),
                         ('EEG-Conformer-8-reg, relative', 'Conformer-8-reg'),
                         ('CBraMod-8-reg, relative', 'CBraMod-8-reg'), ('CBraMod probe-8-reg, relative', 'CBraModLP-8-reg')):
        r = ref[ref.system == sysname]
        if len(r):
            A = pd.concat([A, pd.DataFrame([dict(run=run, n_events=int(r.n_events.iloc[0]),
                                                 detected=int(r.detected.iloc[0]), det_rate=r.det_rate.iloc[0],
                                                 fa_h=r.fa_h.iloc[0], delay_median_s=r.delay_median_s.iloc[0])])])
    return A.set_index('run') if len(A) else A


def _alarm_cells(A, run):
    if len(A) and run in A.index:
        r = A.loc[run]
        return [_m(f'alm@{run}@det', 100 * r.det_rate, '{:.0f}') + r'\%', _m(f'alm@{run}@fa', r.fa_h, '{:.2f}')]
    return ['--', '--']


# ----------------------------------------------------------------------------- P7-1
def ea_table(S, T, out_dir, A, tab):
    rows = []
    lin = ['Ridge / LR-8 (reference)'] + [_m(f'ea@Ridge-8@{m}', _mean(S, 'realtime', 'Ridge-8', m))
                                          for m in ('r', 'ccc', 'rmse')] \
        + [_m(f'ea@LR-8@{m}', _mean(S, 'realtime', 'LR-8', m)) for m in ('macroF1', 'balAcc')] + _alarm_cells(A, 'Ridge-8')
    rows.append(' & '.join(lin)); rows.append(r'\midrule')
    for arch, lab in (('EEGNet', 'EEGNet-8'), ('Conformer', 'EEG-Conformer-8')):
        for suf, name in (('', 'EA, 5-min calibration (original)'), ('-noEA', 'no EA'),
                          ('-incEA', 'incremental EA (training and test)'),
                          ('-EAtr-incEAte', 'EA training, incremental EA test')):
            reg, cls = f'{arch}-8-reg{suf}', f'{arch}-8-cls{suf}'
            if ('realtime', reg) not in S and ('realtime', cls) not in S:
                continue
            cells = [f'{lab}: {name}']
            for run, mets, ref in ((reg, ('r', 'ccc', 'rmse'), f'{arch}-8-reg'), (cls, ('macroF1', 'balAcc'), f'{arch}-8-cls')):
                for m in mets:
                    v = _mean(S, 'realtime', run, m)
                    c = _m(f'ea@{run}@{m}', v) if v is not None else '--'
                    if suf:
                        p = _holm_p(T, 'P7 EA ablation', ref, run, m)
                        if p is not None:
                            _m(f'eap@{run}@{m}', p, 'P')
                        pl = _holm_p(T, 'P7 EA variants vs linear', 'Ridge-8' if m in ('r', 'ccc', 'rmse') else 'LR-8', run, m)
                        if pl is not None:
                            _m(f'eapl@{run}@{m}', pl, 'P')
                        c = _star(c, p)
                    cells.append(c)
            cells += _alarm_cells(A, reg)
            rows.append(' & '.join(cells))
        rows.append(r'\midrule')
    # Cao 2019 ours8 (optional part of P7-1)
    cdir = Path(out_dir) / 'cao'
    if (cdir / 'realtime__EEGNet-ours8-reg-noEA' / 'predictions.npz').exists():
        from .cao_data import load_meta as cao_meta
        from .cao_report import load_runs, score
        CS, _ = score(cao_meta(), load_runs(cdir))
        from scipy import stats as _st
        from .metrics import holm as _holm
        cp = {}                                      # Holm over the two variants, per metric, vs the original EA run
        for task, mets in (('reg', ('r', 'ccc', 'rmse')), ('cls', ('macroF1', 'balAcc'))):
            ref = CS.get(('realtime', f'EEGNet-ours8-{task}'), {})
            for m in mets:
                ps, keys = [], []
                for suf in ('-noEA', '-incEA'):
                    g = CS.get(('realtime', f'EEGNet-ours8-{task}{suf}'), {})
                    k = sorted(set(g) & set(ref))
                    d = np.array([g[x][m] - ref[x][m] for x in k])
                    if len(k) > 5:
                        ps.append(float(_st.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
                        keys.append(f'EEGNet-ours8-{task}{suf}')
                for kk, q in zip(keys, _holm(np.array(ps)) if ps else []):
                    cp[(kk, m)] = float(q)
                    _m(f'eap@cao@{kk}@{m}', float(q), 'P')
        for suf, name in (('', 'EA (original)'), ('-noEA', 'no EA'), ('-incEA', 'incremental EA')):
            reg, cls = f'EEGNet-ours8-reg{suf}', f'EEGNet-ours8-cls{suf}'
            cells = [f'Driving dataset, EEGNet (ours8): {name}']
            for run, mets in ((reg, ('r', 'ccc', 'rmse')), (cls, ('macroF1', 'balAcc'))):
                for m in mets:
                    v = _mean(CS, 'realtime', run, m)
                    cells.append(_star(_m(f'ea@cao@{run}@{m}', v), cp.get((run, m))) if v is not None else '--')
            rows.append(' & '.join(cells + ['', '']))
        rows.append(r'\midrule')
    tab('tab_ea.tex', r'Real time & $r$ & CCC & RMSE & macro-F1 & bal.\ acc. & detected & FA/h', rows[:-1],
        'lccccccc')


# ----------------------------------------------------------------------------- P7-2
def fm_table(S, T, out_dir, A, tab, plt, col, fig_dir):
    rows = []
    names = [('Ridge-8', 'LR-8', 'Ridge / LR-8'), ('CBraMod-8-reg', 'CBraMod-8-cls', 'CBraMod FT (original: 1/4 of windows)'),
             ('CBraModLP-8-reg', 'CBraModLP-8-cls', 'CBraMod probe (frozen)'),
             ('CBraMod-8-reg-partial', 'CBraMod-8-cls-partial', 'CBraMod FT, last 2 layers + head, all windows'),
             ('CBraMod-8-reg-full', 'CBraMod-8-cls-full', 'CBraMod FT, all layers, all windows')]
    for reg, cls, lab in names:
        if ('realtime', reg) not in S and ('realtime', cls) not in S:
            continue
        cells = [lab]
        for run, mets, fam_lin, ref_lin, ref_ft in ((reg, ('r', 'ccc', 'rmse'), 'P7 fine-tuning vs linear', 'Ridge-8', 'CBraMod-8-reg'),
                                                    (cls, ('macroF1', 'balAcc'), 'P7 fine-tuning vs linear', 'LR-8', 'CBraMod-8-cls')):
            for m in mets:
                v = _mean(S, 'realtime', run, m)
                c = _m(f'fm@{run}@{m}', v) if v is not None else '--'
                p = _holm_p(T, fam_lin, ref_lin, run, m)
                if p is not None:
                    _m(f'fmp@{run}@{m}', p, 'P')
                p2 = _holm_p(T, 'P7 fine-tuning vs original', ref_ft, run, m)
                if p2 is not None:
                    _m(f'fmpo@{run}@{m}', p2, 'P')
                cells.append(_star(c, p))
        cells += _alarm_cells(A, reg)
        ep = []
        for run in (reg, cls):
            js = Path(out_dir) / f'realtime__{run}' / 'exp.json'
            if js.exists():
                f = json.loads(js.read_text())['folds']
                e = [v.get('epochs') for v in f.values() if v.get('epochs') is not None]
                if e:
                    ep.append(f'{np.median(e):g}')
                    _m(f'fm@{run}@epochs', f'{np.median(e):g} ({min(e)}--{max(e)})')
        cells.append(' / '.join(ep) if ep else '--')
        rows.append(' & '.join(cells))
    if rows:
        tab('tab_fm_fair.tex', r'Real time & $r$ & CCC & RMSE & macro-F1 & bal.\ acc. & detected & FA/h & epochs',
            rows, 'lcccccccc')
    fc = Path(out_dir) / 'fm_curves.csv'
    if fc.exists():
        from .fm_curves import fig
        D = pd.read_csv(fc)
        fig(plt, D, fig_dir / 'fm_curves.pdf', col)
        for arch, g in D.groupby('model'):
            m = g.groupby('epoch').val_loss.mean()
            _m(f'fmc@{arch}@bestepoch', int(m.idxmin()), '{:d}')
            _m(f'fmc@{arch}@nfolds', g.test_subject.nunique(), '{:d}')
            per = g.loc[g.groupby('test_subject').val_loss.idxmin()].epoch
            _m(f'fmc@{arch}@bestepoch_median', float(per.median()), '{:g}')
            tl = g.groupby('epoch').train_loss.mean()
            _m(f'fmc@{arch}@trainloss_drop', 100 * (1 - tl.iloc[-1] / tl.iloc[0]), '{:.0f}')
            _m(f'fmc@{arch}@valloss_rise', 100 * (m.iloc[-1] / m.min() - 1), '{:.0f}')


# ----------------------------------------------------------------------------- P7-3
def calib_tables(S, T, out_dir, tab):
    R = json.loads((Path(out_dir) / 'p7_results.json').read_text()) if (Path(out_dir) / 'p7_results.json').exists() else {}
    rows = []
    for lab, a, b, mets in (('Ridge-8', 'Ridge-8', 'Ridge-8-rob', ('r', 'ccc', 'rmse')),
                            ('Ridge-8 + VM', 'Ridge-8-VM', 'Ridge-8-rob-VM', ('ccc', 'rmse', 'macroF1', 'balAcc')),
                            ('LR-8', 'LR-8', 'LR-8-rob', ('macroF1', 'balAcc'))):
        if ('realtime', b) not in S:
            continue
        for m in mets:
            va, vb = _mean(S, 'realtime', a, m), _mean(S, 'realtime', b, m)
            p = _holm_p(T, 'P7 robust calibration', a, b, m)
            rows.append(f'{lab} & {MLAB[m]} & {_m(f"rob@{a}@{m}", va)} & {_m(f"rob@{b}@{m}", vb)} & '
                        + (f'${_m(f"robp@{b}@{m}", p, "P")}$' if p is not None else '--'))
    ra = R.get('robust_alarm')
    if ra:
        rows.append(r'\midrule')
        rows.append(f'Alarm (Ridge-8, relative rule) & detected & {_m("rob@alarm@std_det", 100 * ra["std_det"], "{:.0f}")}\\% & '
                    f'{_m("rob@alarm@rob_det", 100 * ra["rob_det"], "{:.0f}")}\\% & ${_m("robp@alarm@det", ra["p_det"], "P")}$')
        rows.append(f' & FA/h & {_m("rob@alarm@std_fa", ra["std_fa"], "{:.2f}")} & {_m("rob@alarm@rob_fa", ra["rob_fa"], "{:.2f}")} & '
                    f'${_m("robp@alarm@fa", ra["p_fa"], "P")}$')
    if rows:
        tab('tab_calib_robust.tex', r'System & metric & mean / SD & median / MAD & $p$ (Holm)', rows, 'llccc')
    art = Path(out_dir) / 'p7_artefact_summary.csv'
    if art.exists():
        A = pd.read_csv(art); Tt = pd.read_csv(Path(out_dir) / 'p7_artefact_tests.csv')
        rows = []
        for p in sorted(A.p.unique()):
            cells = [f'{100 * p:.0f}\\%']
            for kind in ('std', 'rob'):
                r = A[(A.p == p) & (A.kind == kind)].iloc[0]
                key = f'art@{100 * p:.0f}@{kind}'
                cells += [_m(f'{key}@r', r.r), _m(f'{key}@ccc', r.ccc), _m(f'{key}@det', 100 * r.det_rate, '{:.0f}') + r'\%',
                          _m(f'{key}@fa', r.fa_h, '{:.2f}')]
            for mtr in ('r', 'ccc'):
                t = Tt[(Tt.p == p) & (Tt.metric == mtr)]
                cells.append(f'${_m(f"artp@{100 * p:.0f}@{mtr}", float(t.p_value.iloc[0]), "P")}$' if len(t) else '--')
            rows.append(' & '.join(cells))
        tab('tab_artefact.tex', r'Artefact share & \multicolumn{4}{c}{mean / SD: $r$, CCC, detected, FA/h} & '
            r'\multicolumn{4}{c}{median / MAD: $r$, CCC, detected, FA/h} & $p_r$ & $p_{\mathrm{CCC}}$', rows, 'lcccccccccc')
    cp = R.get('calib_perclos')
    if cp:
        for k in ('rho_det', 'p_det', 'rho_miss', 'p_miss'):
            _m(f'cp@{k}', cp[k], '{:.2f}' if k.startswith('rho') else '{:.2f}')
        _m('cp@n_hi', cp['n_hi'], '{:d}'); _m('cp@hi_misses', cp['hi_misses'], '{:d}'); _m('cp@all_misses', cp['all_misses'], '{:d}')
        _m('cp@hi_subjects', cp['hi_subjects'].replace(';', '; ').replace(':', '\\,:\\,'))
    cs = R.get('cross_session')
    if cs:
        D = pd.DataFrame(cs)
        for b, g in D.groupby('baseline'):
            k = b.replace(' ', '')
            _m(f'xs@{k}@r', g.r.mean()); _m(f'xs@{k}@ccc', g.ccc.mean()); _m(f'xs@{k}@absbias', g.bias.abs().mean())


# ----------------------------------------------------------------------------- P7-4
def timing_tables(out_dir, tab):
    R = json.loads((Path(out_dir) / 'p7_results.json').read_text()) if (Path(out_dir) / 'p7_results.json').exists() else {}
    tm, ov = R.get('timing'), R.get('overlap')
    rows = []
    if tm:
        _m('tim@n', tm['n_detected'], '{:d}')
        rows.append(f'Trigger before the event start & {_m("tim@before", 100 * tm["before"], "{:.0f}")}\\%')
        rows.append(f'Trigger 0--30 s after the start & {_m("tim@within30", 100 * tm["within30"], "{:.0f}")}\\%')
        rows.append(f'Trigger time after the start, median [IQR] (s) & {_m("tim@median", tm["median"], "{:.0f}")} '
                    f'[{_m("tim@q1", tm["q1"], "{:.0f}")}, {_m("tim@q3", tm["q3"], "{:.0f}")}]')
        rows.append(r'\midrule')
        for k, lab in (('start-64 s .. end', 'start $-$64 s to event end (primary definition)'),
                       ('start-64 s .. start+60 s', 'start $-$64 s to start $+$60 s'),
                       ('start-64 s .. middle', 'start $-$64 s to the middle of the event')):
            key = {'start-64 s .. end': 'end', 'start-64 s .. start+60 s': 'start60', 'start-64 s .. middle': 'middle'}[k]
            rows.append(f'Detected, window {lab} & {_m(f"tim@det@{key}", 100 * tm[f"det@{k}"], "{:.0f}")}\\%')
    if ov:
        rows.append(r'\midrule')
        for st in ('8', '2'):
            if st in ov:
                o = ov[st]
                rows.append(f'8-s windows every {st} s: detected / FA/h / median delay (s) & '
                            f'{_m(f"ovl@{st}@det", 100 * o["det_rate"], "{:.0f}")}\\% / {_m(f"ovl@{st}@fa", o["fa_h"], "{:.2f}")} / '
                            f'{_m(f"ovl@{st}@delay", o["delay_median"], "{:.0f}")}')
    if rows:
        tab('tab_alarm_timing.tex', r'Ridge-8, relative alarm (operating points chosen on the other subjects) & ',
            rows, 'lc')


# ----------------------------------------------------------------------------- P7-5 / P7-6
def cao_raw_tables(out_dir, tab):
    d = Path(out_dir) / 'cao_raw'
    if not (d / 'p7_cao_raw_summary.csv').exists():
        return
    Sm = pd.read_csv(d / 'p7_cao_raw_summary.csv'); T = pd.read_csv(d / 'p7_cao_raw_tests.csv')
    F = pd.read_csv(d / 'p7_cao_raw_frontal.csv'); K = pd.read_csv(d / 'p7_cao_raw_tracking.csv')
    rows = []
    for mt in ('ours8', 'cao8', 'frontal', 'frontal-noFp', 'unicorn-default', 'all30'):
        cells = [{'ours8': 'ours8 (Unicorn positions)', 'cao8': 'cao8 (nested greedy)', 'frontal': 'frontal (8)',
                  'frontal-noFp': 'frontal without Fp1/Fp2 (6)', 'unicorn-default': 'Unicorn default (8)',
                  'all30': 'all 30'}[mt]]
        for task, m in (('Ridge', 'r'), ('Ridge', 'ccc'), ('LR', 'macroF1')):
            for rel in ('pre', 'raw'):
                g = Sm[(Sm.run == f'{task}-{mt}') & (Sm.release == rel)]
                c = _m(f'caoraw@{rel}@{task}-{mt}@{m}', float(g[m].iloc[0])) if len(g) else '--'
                if rel == 'raw':  # raw vs AAR release, Holm within metric (macro only)
                    tv = T[(T.run == f'{task}-{mt}') & (T.metric == m) & (T.family == 'raw vs pre')]
                    if len(tv) and 'p_holm' in tv and pd.notna(tv.p_holm.iloc[0]):
                        _m(f'caorawvp@{task}-{mt}@{m}', float(tv.p_holm.iloc[0]), 'P')
                        if tv.p_holm.iloc[0] < 0.05:
                            c += r'$^{\dagger}$'
                if rel == 'raw' and mt != 'ours8':
                    t = T[(T.run == f'{task}-{mt}') & (T.metric == m) & T.family.str.startswith('raw montage')]
                    if len(t):
                        _m(f'caorawp@{task}-{mt}@{m}', float(t.p_holm.iloc[0]), 'P')
                        c = _star(c, float(t.p_holm.iloc[0]))
                cells.append(c)
        rows.append(' & '.join(cells))
    rows.append(r'\midrule')
    for reg in ('frontopolar', 'frontal', 'temporal', 'posterior'):
        cells = [f'{reg}: power vs log RT, 1--4 / 14--31 / 40--50 Hz']
        for rel in ('pre', 'raw'):
            vals = []
            for b in ('d1_4', 'b14_31', 'g40_50'):
                g = F[(F.region == reg) & (F.band == b) & (F.release == rel)]
                if len(g):
                    v = _m(f'caoraw@{rel}@{reg}@{b}', float(g.mean_rho.iloc[0]), '{:.2f}')
                    _m(f'caorawp@{rel}@{reg}@{b}', float(g.p_holm.iloc[0]), 'P')
                    vals.append(v + (r'$^{*}$' if g.p_holm.iloc[0] < 0.05 else ''))
            cells.append(' / '.join(vals))
        rows.append(f'\\multicolumn{{3}}{{l}}{{{cells[0]}}} & \\multicolumn{{2}}{{c}}{{{cells[1]}}} & '
                    f'\\multicolumn{{2}}{{c}}{{{cells[2]}}}')
    rows.append(r'\midrule')
    for r in K.itertuples():
        rows.append(f'\\multicolumn{{3}}{{l}}{{Deployed model ({"CPz" if r.variant == "A_cpz" else "mastoid"} ref.), tracking $\\rho$}} & '
                    f'\\multicolumn{{2}}{{c}}{{{_m(f"caoraw@pre@{r.variant}@rho", r.rho_pre)}}} & '
                    f'\\multicolumn{{2}}{{c}}{{{_m(f"caoraw@raw@{r.variant}@rho", r.rho_raw)} '
                    f'($p_{{>0}} = {_m(f"caorawp@raw@{r.variant}@gt0", r.p_raw_gt0, "P")}$, '
                    f'vs AAR $p = {_m(f"caorawp@{r.variant}@vspre", r.p_raw_vs_pre, "P")}$)}}')
    tab('tab_cao_raw.tex', r'Electrode set & \multicolumn{2}{c}{Ridge $r$} & \multicolumn{2}{c}{Ridge CCC} & '
        r'\multicolumn{2}{c}{LR macro-F1} \\ & AAR & raw & AAR & raw & AAR & raw', rows, 'lcccccc')


def cao_ref_table(out_dir, tab):
    p = Path(out_dir) / 'p7_cao_variants.csv'
    if not p.exists():
        return
    O = pd.read_csv(p)
    lab = {'cpz_neighbours': 'CPz ref., missing electrodes = mean of neighbours (primary)',
           'cpz_nearest': 'CPz ref., missing electrodes = nearest single electrode',
           'avg_neighbours': 'average reference (30 electrodes), mean of neighbours'}
    rows = []
    for v in ('cpz_neighbours', 'cpz_nearest', 'avg_neighbours'):
        r = O[O.variant == v]
        if not len(r):
            continue
        r = r.iloc[0]
        rows.append(f'{lab[v]} & {_m(f"caoref@{v}@rho", r.rho)} & {_m(f"caoref@{v}@rhop", r.rho_partial)} & '
                    f'{int(r.n_pos)}/{int(r.n)} & '
                    + (f'${_m(f"caoref@{v}@p", r.p_vs_primary, "P")}$' if np.isfinite(r.p_vs_primary) else '--'))
    tab('tab_cao_ref.tex', r'Deployed model, driving dataset & $\rho$ & partial $\rho$ & $\rho>0$ & $p$ vs primary', rows, 'lcccc')


# ----------------------------------------------------------------------------- P7-7
def nested_freq_table(out_dir, tab):
    p = Path(out_dir) / 'p7_nested_freq.csv'
    if not p.exists():
        return
    D = pd.read_csv(p)
    n_f = len(json.loads((Path(out_dir) / 'nested_channels.json').read_text()))
    rows = []
    for r in D.itertuples():
        _m(f'nf@{r.electrode}', int(r.folds), '{:d}')
        rows.append(f'{r.electrode} & {int(r.folds)}/{n_f} & {"yes" if r.greedy8 else ""}')
    tab('tab_nested_freq.tex', r'Electrode & folds selected & in greedy 8', rows, 'lcc')


# ----------------------------------------------------------------------------- driver
def p7_assets(S, T, out_dir, gen_dir, fig_dir, plt, col):
    from .paper import _tab

    def tab(name, header, rows, spec):
        _tab(name, header, rows, spec)
    M.clear()
    A = pd.DataFrame()
    for name, fn in (('alarms', lambda: p7_alarms(out_dir)),):
        try:
            A = fn()
        except Exception:
            print(f'P7 {name} skipped:\n' + traceback.format_exc())
    for name, fn in (('ea', lambda: ea_table(S, T, out_dir, A, tab)),
                     ('fm', lambda: fm_table(S, T, out_dir, A, tab, plt, col, fig_dir)),
                     ('calib', lambda: calib_tables(S, T, out_dir, tab)),
                     ('timing', lambda: timing_tables(out_dir, tab)),
                     ('cao_raw', lambda: cao_raw_tables(out_dir, tab)),
                     ('cao_ref', lambda: cao_ref_table(out_dir, tab)),
                     ('nested_freq', lambda: nested_freq_table(out_dir, tab))):
        try:
            fn()
        except Exception:
            print(f'P7 {name} skipped:\n' + traceback.format_exc())
    lines = ['\\makeatletter'] + [f'\\expandafter\\def\\csname p7@{k}\\endcsname{{{v}}}' for k, v in sorted(M.items())]
    lines += ['\\makeatother',
              r'\newcommand{\psv}[1]{\ifcsname p7@#1\endcsname\csname p7@#1\endcsname\else\textbf{??}\fi}']
    (Path(gen_dir) / 'p7.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    pd.Series(M).to_csv(Path(out_dir) / 'p7_macros.csv', header=['value'])
    return M
