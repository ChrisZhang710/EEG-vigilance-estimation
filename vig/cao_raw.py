"""
P7-5 (2026-11-27): Cao et al. 2019, RAW release (figshare 6427334, no artefact removal), causal pre-processing only.

  python run_all.py caoraw --date 2026-11-23
      -> data/cao_cache_raw/ (same layout as data/cao_cache, DE / band power only),
         runs/<date>/cao_raw/<run>/ (real-time Ridge / LR, 6 electrode sets), runs/<date>/cao_raw/p7_cao_raw_*.csv

Fixed before running (TODO P7-5):
  * the raw files have 30 EEG electrodes + A1, A2 + 'vehicle position'; reference = (A1 + A2) / 2 (as the pre-processed
    release), then a CAUSAL 4th-order Butterworth band-pass 1-50 Hz (sosfilt) on the whole recording; nothing else
    (no artefact removal, no notch: the 50 Hz edge of the band-pass and the DE bands up to 50 Hz as before).
  * labels, windows, DE, band log powers, derived electrodes: exactly vig/cao_data.py (from each raw file's own events).
  * the offline DE cache (centred 5-window mean of the causal DE) is written only because the nested cao8 selection
    uses it; only the REAL-TIME condition is evaluated.
  * runs: realtime Ridge / LR for ours8, cao8, frontal, frontal-noFp, unicorn-default, all30 (+ Ridge-VM ours8 / all30),
    the protocol of vig/cao_bench.py unchanged; region x band Spearman with log RT (cao_report.frontal_checks);
    deployed model A (CPz reference, neighbour means; and mastoid reference) tracking rho per session, as
    vig/external_cao2019.analyse_session.
  * reading (written before the results): if, in the raw data, the FP1 / FP2 low-frequency (1-4 Hz) correlation with
    log RT becomes stronger and the frontal electrode sets catch up with ours8, the frontal effect contains eye
    movement and the paper must say so.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .constants import DATA

RAW_ROOT = DATA / 'external' / 'cao2019_raw'
RAW_CACHE = DATA / 'cao_cache_raw'
SUB = 'cao_raw'


def preprocess(data, labels, fs):
    from scipy.signal import butter, sosfilt
    up = [l.upper() for l in labels]
    mast = 0.5 * (data[:, up.index('A1')] + data[:, up.index('A2')])
    keep = [i for i, l in enumerate(up) if l not in ('A1', 'A2') and 'VEHICLE' not in l]
    x = data[:, keep] - mast[:, None]
    x = sosfilt(butter(4, [1, 50], btype='band', fs=fs, output='sos'), x, axis=0)
    return x, [labels[i] for i in keep]


def prepare(root=RAW_ROOT, cache=RAW_CACHE):
    """Per-session checkpoint (tmp_<i>.npz): an interrupted preparation resumes."""
    from .cao_data import ALL, POW_BANDS, de_windows, files, montage_data, smooth, window_labels, FS
    from .deploy import MODEL_PATH, window_de
    from .external_cao2019 import _events, analyse_session, channels_for, trials
    from .external_ds004902 import read_set
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    fl = files(root)
    assert len(fl) == 62, f'{len(fl)} raw files (expected 62)'
    model = json.loads(Path(MODEL_PATH).read_text(encoding='utf-8'))
    for si, f in enumerate(fl):
        tmp = cache / f'tmp_{si:02d}.npz'
        if tmp.exists():
            continue
        data, labels, fs = read_set(f)
        assert fs == FS, (f, fs)
        x, lab_ = preprocess(data, labels, fs)
        del data
        x35 = montage_data(x, lab_)
        typ, lat = _events(f)
        T = trials(typ, lat, fs)
        de, pw = de_windows(x35)
        k = len(de)
        logrt, lab, ev, rt0, miss = window_labels(T, k)
        track = []
        for ref in ('cpz', 'mastoid'):
            xm = channels_for(x, lab_, model['channels'], ref)
            n = int(round(8 * fs))
            F = np.stack([window_de(xm[i * n:(i + 1) * n], fs) for i in range(len(xm) // n)])
            r = analyse_session(F, T, model, np.random.default_rng(0))
            track.append(json.dumps(dict(variant=f'A_{ref}', session=f.stem, subject=f.stem.split('_')[0],
                                         **{kk: v for kk, v in r.items() if kk != 'delays'}), default=float))
        np.savez(cache / f'tmp_{si:02d}.part.npz', de=de, pw=pw, logrt=logrt.astype(np.float32), label=lab, event=ev,
                 miss=miss, rt0=rt0, n_trials=len(T), track=np.array(track))
        os.replace(cache / f'tmp_{si:02d}.part.npz', tmp)
        print(f'{si + 1}/{len(fl)} {f.stem}: {k} windows, {len(T)} trials, RT0 {rt0:.2f} s, '
              f'rho A {json.loads(track[0])["rho"]:.2f}', flush=True)
    rows, parts, track = [], {k: [] for k in ('de', 'pow', 'logrt', 'label', 'event', 'miss')}, []
    k_tot = 0
    for si, f in enumerate(fl):
        z = np.load(cache / f'tmp_{si:02d}.npz')
        k = len(z['de'])
        rows.append(dict(session=si, name=f.stem, subject=int(f.stem.split('_')[0][1:]), n_win=k, start=k_tot,
                         rt0=float(z['rt0']), n_trials=int(z['n_trials']),
                         platform='motion' if f.stem.endswith('m') else 'static'))
        for key, zk in (('de', 'de'), ('pow', 'pw'), ('logrt', 'logrt'), ('label', 'label'), ('event', 'event'),
                        ('miss', 'miss')):
            parts[key].append(z[zk])
        track += [json.loads(s) for s in z['track']]
        k_tot += k
    S = pd.DataFrame(rows)
    S.to_csv(cache / 'sessions.csv', index=False)
    sess = np.concatenate([np.full(r.n_win, r.session) for r in S.itertuples()])
    t = np.concatenate([np.arange(r.n_win) for r in S.itertuples()])
    subj = np.concatenate([np.full(r.n_win, r.subject) for r in S.itertuples()])
    np.savez(cache / 'meta.npz', session=sess, t=t, subject=subj, logrt=np.concatenate(parts['logrt']),
             label=np.concatenate(parts['label']), event=np.concatenate(parts['event']),
             miss=np.concatenate(parts['miss']))
    np.save(cache / 'de_causal.npy', np.concatenate(parts['de']))
    np.save(cache / 'de_offline.npy', np.concatenate([smooth(d) for d in parts['de']]))
    np.save(cache / 'pow.npy', np.concatenate(parts['pow']))
    pd.DataFrame(track).to_csv(cache / 'tracking_modelA.csv', index=False)
    (cache / 'info.json').write_text(json.dumps(dict(channels_de=ALL, pow_bands=POW_BANDS, windows=int(k_tot),
                                                     sessions=len(fl), preprocessing='mastoid ref, causal 1-50 Hz'),
                                                indent=1))
    return S


def compare(out_dir):
    """Raw (causal) vs pre-processed (AAR) release: montage scores, frontal checks, model A tracking."""
    from .cao_bench import experiments
    from .cao_data import load_meta
    from .cao_report import MT_ORDER, frontal_checks, load_runs, score
    out_dir = Path(out_dir)
    rows = []
    per = {}
    for kind, cache, sub in (('raw', RAW_CACHE, SUB), ('pre', DATA / 'cao_cache', 'cao')):
        meta = load_meta(cache)
        S, _ = score(meta, load_runs(out_dir / sub))
        for (mode, n), sc in S.items():
            if mode != 'realtime':
                continue
            for s, v in sc.items():
                per[(kind, n, s)] = v
                rows.append(dict(release=kind, run=n, subject=s, **v))
    P = pd.DataFrame(rows)
    P.to_csv(out_dir / SUB / 'p7_cao_raw_per_subject.csv', index=False)
    summ, tests = [], []
    for n, g in P.groupby('run'):
        for kind, h in g.groupby('release'):
            summ.append(dict(run=n, release=kind, n=len(h), **{m: h[m].mean() for m in ('r', 'ccc', 'rmse', 'macroF1',
                                                                                      'balAcc') if m in h}))
    Sm = pd.DataFrame(summ)
    # (a) raw vs pre per run; (b) within raw: each electrode set vs ours8 (Holm within metric)
    for n in P.run.unique():
        a = P[(P.run == n) & (P.release == 'raw')].set_index('subject')
        b = P[(P.run == n) & (P.release == 'pre')].set_index('subject')
        k = sorted(set(a.index) & set(b.index))
        for m in ('r', 'ccc', 'macroF1', 'balAcc'):
            if m in a and a[m].notna().any() and len(k) > 5:
                d = a.loc[k, m] - b.loc[k, m]
                tests.append(dict(family='raw vs pre', run=n, metric=m, raw=a.loc[k, m].mean(), ref=b.loc[k, m].mean(),
                                  p=float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0))
    from .metrics import holm
    for m in ('r', 'ccc', 'macroF1', 'balAcc'):  # Holm within metric over the model runs (baselines excluded)
        fam = [x for x in tests if x['metric'] == m and x['run'] not in ('Chance', 'Majority', 'Mean')]
        if fam:
            for x, q in zip(fam, holm(np.array([x['p'] for x in fam]))):
                x['p_holm'] = float(q)
    for task, m_list in (('Ridge', ('r', 'ccc')), ('LR', ('macroF1', 'balAcc'))):
        ref = P[(P.run == f'{task}-ours8') & (P.release == 'raw')].set_index('subject')
        for m in m_list:
            fam = []
            for mt in MT_ORDER[1:]:
                g = P[(P.run == f'{task}-{mt}') & (P.release == 'raw')].set_index('subject')
                k = sorted(set(g.index) & set(ref.index))
                if len(k) < 6:
                    continue
                d = g.loc[k, m] - ref.loc[k, m]
                fam.append(dict(family=f'raw montage vs ours8 ({m})', run=f'{task}-{mt}', metric=m,
                                raw=g.loc[k, m].mean(), ref=ref.loc[k, m].mean(),
                                p=float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0))
            if fam:
                from .metrics import holm
                ph = holm(np.array([x['p'] for x in fam]))
                for x, q in zip(fam, ph):
                    x['p_holm'] = float(q)
                tests += fam
    T = pd.DataFrame(tests)
    # frontal checks on both releases
    import vig.cao_report as cr
    F = []
    for kind, cache in (('raw', RAW_CACHE), ('pre', DATA / 'cao_cache')):
        old = cr.CACHE
        cr.CACHE = Path(cache)
        try:
            F.append(frontal_checks(load_meta(cache)).assign(release=kind))
        finally:
            cr.CACHE = old
    F = pd.concat(F, ignore_index=True)
    # model A tracking
    tr = pd.read_csv(RAW_CACHE / 'tracking_modelA.csv').assign(release='raw')
    pre = pd.read_csv(out_dir / 'external_cao2019_sessions.csv')
    pre = pre[pre.variant.isin(['A_cpz', 'A_mastoid'])].assign(release='pre')
    TR = pd.concat([tr, pre[tr.columns.intersection(pre.columns)]], ignore_index=True)
    trk = []
    for v in ('A_cpz', 'A_mastoid'):
        g = TR[TR.variant == v].groupby(['release', 'subject']).rho.mean().unstack(0).dropna()
        trk.append(dict(variant=v, n=len(g), rho_raw=g.raw.mean(), rho_pre=g.pre.mean(), n_pos_raw=int((g.raw > 0).sum()),
                        p_raw_gt0=float(stats.wilcoxon(g.raw, alternative='greater').pvalue),
                        p_raw_vs_pre=float(stats.wilcoxon(g.raw, g.pre).pvalue)))
    K = pd.DataFrame(trk)
    d = out_dir / SUB
    Sm.to_csv(d / 'p7_cao_raw_summary.csv', index=False)
    T.to_csv(d / 'p7_cao_raw_tests.csv', index=False)
    F.to_csv(d / 'p7_cao_raw_frontal.csv', index=False)
    K.to_csv(d / 'p7_cao_raw_tracking.csv', index=False)
    md = ['# P7-5: Cao 2019 raw release (mastoid ref., causal 1-50 Hz, no AAR) vs pre-processed release', '',
          '## Real-time scores (means over people)', '', Sm.to_markdown(index=False, floatfmt='.3f'), '',
          '## Tests', '', T.to_markdown(index=False, floatfmt='.3g'), '',
          '## Region x band Spearman with log RT', '', F.to_markdown(index=False, floatfmt='.3g'), '',
          '## Deployed model A tracking', '', K.to_markdown(index=False, floatfmt='.3g')]
    (d / 'p7_cao_raw.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    return Sm, T, F, K


def run(out_dir):
    """Called by `run_all.py caoraw` with VIG_CAO_CACHE / VIG_CAO_SUB set before vig.cao_* are imported."""
    from .cao_bench import run_all_exps
    if not (RAW_CACHE / 'meta.npz').exists():
        prepare()
    only = [f'realtime__{m}-' for m in ('Ridge', 'LR')]
    run_all_exps(out_dir, only, 'linear')
    return compare(out_dir)
