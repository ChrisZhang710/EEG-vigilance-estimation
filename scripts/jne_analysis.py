"""All numbers of the JNE manuscript that are computed from saved predictions or from the linear model.  CPU only.
Each part writes runs/2026-12-28/jne/<part>.json; the numbers and tables of the manuscript are filled in from these files.

  python scripts/tangent_space.py                  # features of the Riemannian baseline
  python scripts/frozen_probes.py embed fit curve nested   # frozen encoders on eight electrodes
  python scripts/jne_analysis.py models scale trend features level published curves calibration driving sensitivity
  python scripts/jne_analysis.py alarm             # 5 min: fully nested settings for every alarm
  python scripts/jne_analysis.py alarm_driving

Scores are computed within a session and averaged over the sessions of a subject (scripts/jne_core.py)."""
import json
import sys

import numpy as np
from scipy import stats

from jne_core import (ALPHAS, CAL, Data, GREEDY8, Gram, LAMS, OUT, ROOT, RUNS, add_holm, bootstrap_ci, causal_ema, ccc, compare, holm, inner_choice, load, mean_ci, nested_ridge,
                      outer_splits, paired_wilcoxon, pearson, rmse, save)

from vig.constants import ALL_CHANNELS, DATA                                                             # noqa: E402

NEW = ROOT / 'runs' / '2026-12-28'
S3 = lambda n: [n, n + '-s2', n + '-s3']
# name: regression runs (scores averaged over the seeds), classification run.  For every network the training configuration with the highest r in SEED-VIG.
NETS = {'seed': {'VIGNet': (S3('VIGNet-8-reg'), 'VIGNet-8-cls'), 'EmoCaps': (['EmoCaps-8-reg'], 'EmoCaps-8'), 'GRU': (S3('GRU-8-reg'), None),
                 'MLP': ('dg', 0), 'DG-DANN': ('dg', 1), 'DResNet': ('dg', 2), 'DANN-calib': ('dg', 3),
                 'EEGNet': (['EEGNet-8-reg-incEA-E40'], 'EEGNet-8-cls-incEA-E40'), 'ShallowConvNet': (S3('Shallow-8-reg'), 'Shallow-8-cls'),
                 'EEG-Conformer': (['Conformer-8-reg-noEA'], 'Conformer-8-cls-noEA'), 'InterpretableCNN': (S3('ICNN-8-reg'), 'ICNN-8-cls'),
                 'CBraMod FT': (['CBraMod-8-reg-partial'], 'CBraMod-8-cls-partial'), 'LaBraM FT': (S3('LaBraM-8-reg-recipe'), 'LaBraM-8-cls-recipe'),
                 'CBraMod frozen': (['probe:seed_cbramod_spatial'], 'probe:seed_cbramod_spatial'), 'LaBraM frozen': (['probe:seed_labram'], 'probe:seed_labram')},
        'drv': {'VIGNet': (['VIGNet-ours8-reg'], None), 'GRU': (S3('GRU-ours8-reg'), None), 'MLP': ('dg', 0), 'DG-DANN': ('dg', 1), 'DResNet': ('dg', 2), 'DANN-calib': ('dg', 3),
                'EEGNet': (['EEGNet-ours8-reg-incEA'], 'EEGNet-ours8-cls-incEA'), 'EEG-Conformer': (['Conformer-ours8-reg'], 'Conformer-ours8-cls'),
                'InterpretableCNN': (['ICNN-ours8-reg'], None), 'CBraMod frozen': (['probe:drv_cbramod_spatial'], 'probe:drv_cbramod_spatial'),
                'LaBraM frozen': (['probe:drv_labram'], 'probe:drv_labram')}}
REF = {'seed': ('Ridge-8', 'LR-8'), 'drv': ('Ridge-ours8', 'LR-ours8')}
METRICS = ('r', 'ccc', 'rmse', 'sd', 'ccc_cs', 'rmse_cs', 'f1', 'bacc')
# every other configuration, for the supplement: name -> (regression runs, classification run)
CONFIGS = {'EEGNet': [('alignment from the first 5 min', S3('EEGNet-8-reg'), 'EEGNet-8-cls'), ('updated alignment', ['EEGNet-8-reg-incEA'], 'EEGNet-8-cls-incEA'),
                      ('updated alignment, at most 40 epochs', ['EEGNet-8-reg-incEA-E40'], 'EEGNet-8-cls-incEA-E40'), ('no alignment', ['EEGNet-8-reg-noEA'], 'EEGNet-8-cls-noEA'),
                      ('1--50 Hz', S3('EEGNet-8-reg-bw50'), None), ('24 s of input', ['EEGNet-8-reg-ctx3'], None)],
           'ShallowConvNet': [('alignment from the first 5 min', S3('Shallow-8-reg'), 'Shallow-8-cls')],
           'EEG-Conformer': [('alignment from the first 5 min', S3('Conformer-8-reg'), 'Conformer-8-cls'), ('updated alignment', ['Conformer-8-reg-incEA'], 'Conformer-8-cls-incEA'),
                             ('no alignment', ['Conformer-8-reg-noEA'], 'Conformer-8-cls-noEA'), ('at most 40 epochs', ['Conformer-8-reg-E40'], 'Conformer-8-cls-E40'),
                             ('1--50 Hz', S3('Conformer-8-reg-bw50'), None)],
           'InterpretableCNN': [('alignment from the first 5 min', S3('ICNN-8-reg'), 'ICNN-8-cls')],
           'VIGNet': [('', S3('VIGNet-8-reg'), 'VIGNet-8-cls')], 'EmoCaps': [('', ['EmoCaps-8-reg'], 'EmoCaps-8')], 'GRU': [('last 5 min', S3('GRU-8-reg'), None)],
           'CBraMod': [('fine-tuned, a quarter of the windows', S3('CBraMod-8-reg'), 'CBraMod-8-cls'), ('fine-tuned, all windows', ['CBraMod-8-reg-full'], 'CBraMod-8-cls-full'),
                       ('same, learning rate $10^{-5}$', ['CBraMod-8-reg-full-lr1e5'], 'CBraMod-8-cls-full-lr1e5'), ('last two layers only', ['CBraMod-8-reg-partial'], 'CBraMod-8-cls-partial'),
                       ('per-user scaling, spatial order', S3('CBraMod-8-reg-calib'), None), ('frozen, electrodes in the order of selection', ['CBraModLP-8-reg'], 'CBraModLP-8-cls'),
                       ('frozen, spatial order', ['probe:seed_cbramod_spatial'], 'probe:seed_cbramod_spatial')],
           'LaBraM': [('fine-tuned like CBraMod', S3('LaBraM-8-reg'), 'LaBraM-8-cls'), ("its authors' recipe, all windows", S3('LaBraM-8-reg-recipe'), 'LaBraM-8-cls-recipe'),
                      ('recipe, per-user scaling, spatial order', S3('LaBraM-8-reg-recipe-calib'), None), ('frozen', ['probe:seed_labram'], 'probe:seed_labram')]}
ALL17 = {'EEGNet': 'EEGNet', 'ShallowConvNet': 'Shallow', 'EEG-Conformer': 'Conformer', 'CBraMod FT': 'CBraMod', 'LaBraM FT': 'LaBraM', 'CBraMod frozen': 'CBraModLP'}
OFF8 = {'EEGNet': 'EEGNet', 'ShallowConvNet': 'Shallow', 'EEG-Conformer': 'Conformer', 'CBraMod FT': 'CBraMod', 'LaBraM FT': 'LaBraM', 'CBraMod frozen': 'CBraModLP', 'VIGNet': 'VIGNet',
        'InterpretableCNN': 'ICNN'}


def dg(D, k, setting=None):
    setting, P = setting or {'seed': 'realtime', 'drv': 'driving'}[D.name], [np.full(len(D.y), np.nan) for _ in range(3)]
    for f in (NEW / f'dg_{setting}').glob('fold_*_*.npz'):
        q = np.load(f)
        P[int(f.stem.split('_')[2])][q['te']] = q['out'][k]
    return P


def outputs(D, spec, mode='realtime', task='reg'):
    if isinstance(spec, tuple) and spec[0] == 'dg':
        return dg(D, spec[1])
    spec = [spec] if isinstance(spec, str) else spec
    return [np.load(NEW / f'r7_probe_{n[6:]}_{task}.npz')['out'].astype(float) if n.startswith('probe:') else D.pred(n, mode) for n in spec]


def evaluate(D, reg, cls=None, mode='realtime', t=None):
    """per-subject scores, averaged over the seeds"""
    A = [D.reg(o, t) for o in outputs(D, reg, mode)] if reg is not None else []
    R = {k: np.mean([a[k] for a in A], 0) for k in A[0]} if A else {}
    if cls is not None and not (cls.startswith('probe:') and not (NEW / f'r7_probe_{cls[6:]}_cls.npz').exists()):
        R |= D.cls(outputs(D, cls, mode, 'cls')[0])
    return R


def summary(R):
    return {k: float(np.mean(v)) for k, v in R.items()}


def versus(R, B, keys=METRICS):
    return {k: compare(R[k], B[k]) for k in keys if k in R and k in B}


def models():
    from vig.data import to_class
    out, per = {}, {}
    for ds in ('seed', 'drv'):
        D = Data(ds)
        base = evaluate(D, *REF[ds])
        R = {'ridge': {'mean': summary(base)}, 'nets': {}}
        per[f'{ds}|ridge'] = base['r']
        for n, spec in NETS[ds].items():
            a = evaluate(D, spec, None) if spec[0] == 'dg' else evaluate(D, *spec)
            per[f'{ds}|{n}'] = a['r']
            R['nets'][n] = dict(mean=summary(a), vs=versus(a, base))
        for k in METRICS:
            add_holm({n: q['vs'][k] for n, q in R['nets'].items() if k in q['vs']}, [n for n, q in R['nets'].items() if k in q['vs']])
        # reference models that are not networks
        X = {'tangent': (np.load(OUT / f'ts_{ds}.npy').astype(float), f'ts_{ds}')}
        o, _ = nested_ridge(X['tangent'][0], D)
        a = D.reg(o['out'])
        f = OUT / f'ts_{ds}_cls.npz'
        if f.exists():
            a |= D.cls(np.load(f)['out'].astype(float))
        R['tangent'] = dict(mean=summary(a), vs=versus(a, base))
        per[f'{ds}|tangent'] = a['r']
        i = evaluate(D, {'seed': 'Index-8', 'drv': 'Index-ours8'}[ds])
        R['index'] = dict(mean=summary(i), vs=versus(i, base))
        per[f'{ds}|index'] = i['r']
        # offline
        b0 = evaluate(D, *REF[ds], mode='offline')
        R['offline'] = {'ridge': {'mean': summary(b0), 'realtime_minus_offline': versus(base, b0)}, 'nets': {}}
        off = {n: (f'{v}-8-reg', f'{v}-8-cls') for n, v in OFF8.items()} | {'EmoCaps': ('EmoCaps-8-reg', 'EmoCaps-8')} if ds == 'seed' else {
            'EEGNet': ('EEGNet-ours8-reg', 'EEGNet-ours8-cls'), 'EEG-Conformer': ('Conformer-ours8-reg', 'Conformer-ours8-cls')}
        for n, (g, c) in off.items():
            a = evaluate(D, g, c if D.runs(c, 'offline').exists() else None, mode='offline')
            R['offline']['nets'][n] = dict(mean=summary(a), vs=versus(a, b0))
        for k in METRICS:
            q = {n: x['vs'][k] for n, x in R['offline']['nets'].items() if k in x['vs']}
            add_holm(q, list(q))
        # every recorded electrode
        w = ('Ridge-17', 'LR-17') if ds == 'seed' else ('Ridge-all30', 'LR-all30')
        b1 = evaluate(D, *w)
        R['all'] = {'ridge': {'mean': summary(b1), 'vs8': versus(b1, base)}, 'nets': {}}
        L = {n: (f'{v}-17-reg', f'{v}-17-cls') for n, v in ALL17.items()} if ds == 'seed' else {
            'EEGNet': ('EEGNet-all30-reg', 'EEGNet-all30-cls'), 'EEG-Conformer': ('Conformer-all30-reg', 'Conformer-all30-cls'), 'CBraMod frozen': ('Probe-all30-reg', 'Probe-all30-cls')}
        for n, (g, c) in L.items():
            a = evaluate(D, g, c)
            R['all']['nets'][n] = dict(mean=summary(a), vs=versus(a, b1))
        for k in METRICS:
            q = {n: x['vs'][k] for n, x in R['all']['nets'].items()}
            add_holm(q, list(q))
        if ds == 'seed':
            R['configs'] = {n: [dict(name=lab, seeds=len(g), mean=summary(a), vs=versus(a, base), by_seed=[float(D.score(pearson, o).mean()) for o in outputs(D, g)])
                                for lab, g, c in v for a in [evaluate(D, g, c)]] for n, v in CONFIGS.items()}
            nb = evaluate(D, 'Ridge-nested8', 'LR-nested8')
            R['nested_montage'] = dict(mean=summary(nb), vs=versus(nb, base))
            R['chance'] = {k: float(np.mean(v)) for k, v in D.cls(np.eye(3)[np.random.default_rng(0).choice(3, len(D.lab), p=np.bincount(D.lab) / len(D.lab))]).items()}
            R['train_mean_rmse'] = float(D.score(rmse, np.concatenate([np.full((D.sub == s).sum(), D.y[D.mask & (D.sub != s)].mean()) for s in D.S])[np.argsort(np.concatenate([np.where(D.sub == s)[0] for s in D.S]))]).mean())
            z = D.pred('Ridge-8-VMn')
            R['ridge_vm_classes'] = versus(D.cls(z), base)
        else:
            R['montages'] = {}
            for mt in ('cao8', 'frontal', 'frontal-noFp', 'unicorn-default', 'all30'):
                a = evaluate(D, f'Ridge-{mt}', f'LR-{mt}')
                R['montages'][mt] = dict(mean=summary(a), vs=versus(a, base))
            for k in ('r', 'f1'):
                add_holm({n: q['vs'][k] for n, q in R['montages'].items()}, list(R['montages']))
        out[ds] = R
    # domain generalization networks in the other settings
    D, g = Data('seed'), {}
    for setting, ref, X in (('realtime', 'Ridge-8', None), ('eog', 'Ridge-8-EOG', D.feat('X_p8_eeg8_eog')), ('offline', 'Ridge-8', D.de('offline'))):
        mode = 'offline' if setting == 'offline' else 'realtime'
        X = D.de() if X is None else X
        rg = {'ridge': D.reg(D.pred(ref, mode)), 'ridge_rmse': D.reg(nested_ridge(np.clip(X, -10, 10), D, 'rmse')[0]['out']), 'ridge_ls': D.reg(np.clip(nested_ridge(np.clip(X, -10, 10), D)[0]['ls'], 0, 1))}
        q = {n: summary(v) for n, v in rg.items()}
        for k, n in enumerate(('MLP', 'DG-DANN', 'DResNet', 'DANN-calib')):
            A = [D.reg(o) for o in dg(D, k, setting)]
            a = {m: np.mean([x[m] for x in A], 0) for m in A[0]}
            q[n] = dict(mean=summary(a), vs=versus(a, rg['ridge']), vs_rmse=versus(a, rg['ridge_rmse']), vs_ls=versus(a, rg['ridge_ls']))
        for m in ('r', 'ccc_cs', 'rmse'):
            add_holm({n: q[n]['vs'][m] for n in ('MLP', 'DG-DANN', 'DResNet', 'DANN-calib')}, ('MLP', 'DG-DANN', 'DResNet', 'DANN-calib'))
        g[setting] = q
    out['dg'] = g
    np.savez(OUT / 'per_subject_r.npz', **per)
    save('models', out)


def scale():
    """how the scale is lost and what the corrections do"""
    from vig.data import to_class
    R = {}
    for ds in ('seed', 'drv'):
        D = Data(ds)
        G = Gram(D.de(), D)
        o, info = nested_ridge(G, D)
        S = {'none': o['out'], 'vm': o['vm'], 'vm_n': o['vm_n'], 'ls': o['ls']}
        for c in ('rmse', 'ccc'):
            S['lam_' + c] = nested_ridge(G, D, c)[0]['out']
        S['offline'] = D.pred(REF[ds][0], 'offline')
        if ds == 'seed':
            S |= {k + '_clip': np.clip(S[k], 0, 1) for k in ('vm', 'vm_n', 'ls')}
            S['VIGNet'] = D.pred('VIGNet-8-reg')
        parts = lambda v: D.reg(v) | dict(level=D.score(lambda a, b: (a.mean() - b.mean()) ** 2, v), within=D.score(lambda a, b: np.mean((a - a.mean() - b + b.mean()) ** 2), v))
        P = {n: parts(v) for n, v in S.items()}
        if ds == 'seed':                                             # mean over the three seeds, as in models()
            q = [parts(D.pred(n)) for n in S3('VIGNet-8-reg')]
            P['VIGNet'] = {k: np.mean([x[k] for x in q], 0) for k in q[0]}
        for n in P:
            if ds == 'seed':
                P[n] |= D.cls(S[n])
        Q = {n: summary(p) for n, p in P.items()}
        for n, v in S.items():
            Q[n]['pred'] = float(np.mean((v[D.mask] < 0) | (v[D.mask] > 1)))
        kap, r = P['none']['sd'], P['none']['r']
        K = ('r', 'ccc', 'rmse', 'level', 'within')
        Q['tests'] = {f'{a}|{b}': {k: compare(P[a][k], P[b][k]) for k in K} for a, b in [(n, 'none') for n in P if n not in ('none', 'offline')] + [('vm_n', 'vm'), ('ls', 'vm_n'), ('ls', 'lam_rmse')]}
        if ds == 'seed':
            Q['tests']['VIGNet|ls'] = {k: compare(P['VIGNet'][k], P['ls'][k]) for k in ('r', 'ccc', 'rmse')}
            Q['tests']['VIGNet|lam_rmse'] = {k: compare(P['VIGNet'][k], P['lam_rmse'][k]) for k in ('r', 'ccc', 'rmse')}
            Q['tests']['VIGNet|vm_n'] = {k: compare(P['VIGNet'][k], P['vm_n'][k]) for k in ('r', 'ccc', 'rmse')}
            lr = D.cls(D.pred('LR-8'))
            Q['f1_vs_LR'] = {n: compare(P[n]['f1'], lr['f1']) for n in ('vm', 'vm_n', 'ls')}
        q = lambda f: float(np.mean([f(i) for i in info.values()]))
        Q['info'] = dict(lam=sorted({i['lam'] for i in info.values()}), ema=sorted({i['ema'] for i in info.values()}), slope_vm=q(lambda i: i['slope_vm']), slope_ls=q(lambda i: i['slope_ls']),
                         negative_ls=int(sum(i['slope_ls'] < 0 for i in info.values())), within_must_rise=int((kap > 2 * r - 1).sum()), n=len(r), sd_median=float(np.median(kap)),
                         vm_n_sd_median=float(np.median(P['vm_n']['sd'])))
        F = D.de().reshape(len(D.y), -1)[D.valid]
        yy = D.y[D.valid]
        c = ((F - F.mean(0)) * (yy - yy.mean())[:, None]).mean(0)
        w = [np.linalg.solve((F - F.mean(0)).T @ (F - F.mean(0)) + l * np.eye(F.shape[1]), c * len(yy)) for l in (1e4, 1e6)]
        Q['weights_vs_covariance'] = [float(np.corrcoef(v, c)[0, 1]) for v in w]
        R[ds] = Q
        if ds == 'seed':
            s = sorted(D.S, key=lambda u: P['none']['r'][list(D.S).index(u)])[len(D.S) // 2]
            i = D.mask & (D.sess == np.unique(D.sess[D.sub == s])[0])
            Q['example'] = dict(subject=int(s)) | {n: float(np.mean(v[i] >= .7)) for n, v in S.items() if n in ('vm_n', 'ls', 'none')} | dict(perclos=float(np.mean(D.y[i] >= .7)))
            np.savez(OUT / 'scale_outputs.npz', **{k: S[k] for k in ('none', 'ls', 'vm_n', 'lam_rmse', 'lam_ccc', 'offline')})
    save('scale', R)


def partial(a, b, C):
    C = np.column_stack([np.ones(len(a))] + list(C))
    q = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
    return pearson(q(a), q(b))


def smooth(v, w):
    return np.convolve(np.pad(v, w // 2, mode='edge'), np.ones(w) / w, 'valid')[:len(v)]


def trend():
    """is it tracking, and at which time scale"""
    R = {}
    for ds in ('seed', 'drv'):
        D = Data(ds)
        o, y = D.pred(REF[ds][0]), D.y
        raw = nested_ridge(D.de(), D)[0]['raw']
        r = D.score(pearson, o)
        Q = dict(r=mean_ci(r), above_05=int((r > .5).sum()), n=len(r), positive=int((r > 0).sum()), unsmoothed=mean_ci(D.score(pearson, raw)))
        off = D.score(pearson, D.pred(REF[ds][0], 'offline'))
        Q['offline'] = compare(r, off)
        t = D.t.astype(float)
        Q['time'] = mean_ci(D.score(lambda a, b: pearson(a, b), t))
        Q['partial_time'] = mean_ci(np.array([np.mean([partial(o[i], y[i], [t[i]]) for i in g]) for g in D.groups['reg']]))
        Q['partial_time']['positive'] = int(sum(np.mean([partial(o[i], y[i], [t[i]]) for i in g]) > 0 for g in D.groups['reg']))
        rng, null = np.random.default_rng(20261231), []
        for _ in range(1000):
            z = []
            for g in D.groups['reg']:
                q = []
                for i in g:
                    k = rng.integers(CAL, len(i) - CAL)
                    q.append(pearson(np.roll(o[i], k), y[i]))
                z.append(np.mean(q))
            null.append(np.mean(z))
        Q['circular'] = dict(mean=float(np.mean(null)), max=float(np.max(null)))
        Q['spearman'] = mean_ci(D.score(lambda a, b: float(stats.spearmanr(a, b)[0]), o))
        if ds == 'seed':
            Q['faster'] = {str(m): float(np.mean([np.mean([pearson(o[i] - smooth(o[i], w), y[i] - smooth(y[i], w)) for i in g]) for g in D.groups['reg']])) for m, w in ((30, 225), (8, 60))}
            L = range(0, 31)
            c = [np.mean([np.mean([pearson(o[i][k:], y[i][:len(i) - k]) for i in g]) for g in D.groups['reg']]) for k in L]
            Q['lag'] = dict(seconds=int(np.argmax(c)) * 8, r=float(np.max(c)))
        R[ds] = Q
    save('trend', R)


def features():
    """which features carry the trend; eyes and elapsed time"""
    R = {}
    for ds in ('seed', 'drv'):
        D = Data(ds)
        X, t, Q = D.de(), D.t.astype(float), {}
        T = [i for i, c in enumerate(GREEDY8) if c in ('T7', 'TP7', 'TP8')]
        P = [i for i in range(8) if i not in T]
        O = {'ridge': D.pred(REF[ds][0])}
        for n, c, b in (('no_gamma', range(8), (0, 1, 2)), ('temporal', T, range(4)), ('posterior', P, range(4)), ('temporal_no_gamma', T, (0, 1, 2)), ('posterior_no_gamma', P, (0, 1, 2)),
                        ('theta', range(8), (0,)), ('alpha', range(8), (1,)), ('beta', range(8), (2,)), ('gamma', range(8), (3,)), ('theta_alpha', range(8), (0, 1))):
            O[n] = nested_ridge(X[:, list(c)][:, :, list(b)], D)[0]['out']
        O['index'] = D.pred({'seed': 'Index-8', 'drv': 'Index-ours8'}[ds])
        if ds == 'seed':
            O |= {'index_ta': D.pred('Index-8-ta'), 'ratio_tab': D.pred('Ratio-8-tab'), 'ratio_tb': D.pred('Ratio-8-tb'), 'time': D.pred('Time'), 'eog': D.pred('Ridge-EOG'), 'eeg_eog': D.pred('Ridge-8-EOG'),
                  'eog_regressed': D.pred('Ridge-8-EOGreg')}
        A = {n: D.reg(o) for n, o in O.items()}
        if ds == 'seed':
            for n, c in (('ridge', D.pred('LR-8')), ('eog', D.pred('LR-EOG')), ('eeg_eog', D.pred('LR-8-EOG')), ('eog_regressed', D.pred('LR-8-EOGreg')), ('no_gamma', np.load(NEW / 'no_gamma_cls.npz')['out'])):
                A[n] |= D.cls(c)
            e, low = O['eog'], {}
            for n, o in O.items():
                A[n]['partial_time'] = np.array([np.mean([partial(o[i], D.y[i], [t[i]]) for i in g]) if n != 'time' else 0 for g in D.groups['reg']])
                if n != 'eog':
                    A[n]['partial_eog'] = np.array([np.mean([partial(o[i], D.y[i], [e[i]]) for i in g]) for g in D.groups['reg']])
                    A[n]['partial_both'] = np.array([np.mean([partial(o[i], D.y[i], [e[i], t[i]] if n != 'time' else [e[i]]) for i in g]) for g in D.groups['reg']])
            for th in (0.35, 0.2):
                g2 = [[j for i in g for j in [i[D.y[i] < th]] if len(j) > 30 and D.y[j].std() > 0] for g in D.groups['reg']]
                keep = [g for g in g2 if g]
                v = {n: np.array([np.mean([pearson(o[i], D.y[i]) for i in g]) for g in keep]) for n, o in O.items()}
                low[str(th)] = dict(n_subjects=len(keep), n_windows=int(sum(len(i) for g in keep for i in g)), mean={n: float(x.mean()) for n, x in v.items()}, ridge_vs_eog=compare(v['ridge'], v['eog']),
                                    ridge_gt0=float(paired_wilcoxon(v['ridge'], 0 * v['ridge'])), vs={n: compare(x, v['ridge']) for n, x in v.items() if n != 'ridge'})
            Q['low_perclos'] = low
        Q['mean'] = {n: summary(a) for n, a in A.items()}
        Q['vs_ridge'] = {n: versus(a, A['ridge'], METRICS + ('partial_time', 'partial_eog')) for n, a in A.items() if n != 'ridge'}
        fam = ['index', 'index_ta', 'ratio_tab', 'ratio_tb', 'time'] if ds == 'seed' else ['index']
        for k in ('r', 'ccc', 'rmse'):
            add_holm({n: Q['vs_ridge'][n][k] for n in fam}, fam)
            if ds == 'seed':
                add_holm({n: Q['vs_ridge'][n][k] for n in ('eog', 'eeg_eog', 'eog_regressed')}, ['eog', 'eeg_eog', 'eog_regressed'])
        Q['temporal_vs_posterior'] = {k: compare(A['temporal' + k]['r'], A['posterior' + k]['r']) for k in ('', '_no_gamma')}
        if ds == 'seed':
            for n in ('ridge', 'eeg_eog'):
                Q[f'partial_{n}'] = {k: mean_ci(A[n][k]) | dict(positive=int((A[n][k] > 0).sum())) for k in ('partial_time', 'partial_eog', 'partial_both')}
        # signs of the weights over the fold models, and the final model
        G = Gram(X, D)
        W = np.array([G.fit([u for u in D.S if u != s], np.array([0]), [1e6], coef=True)[1][:, 0].reshape(8, 4) for s in D.S])
        Q['sign_theta_alpha_positive'], Q['sign_gamma_negative'] = float((W[:, :, :2] > 0).mean()), float((W[:, :, 3] < 0).mean())
        if ds == 'seed':
            i = inner_choice(G, D, np.arange(len(D.y)))
            o, w, _ = G.fit(list(D.S), np.arange(len(D.y)), [LAMS[i[0]]], coef=True)
            mu = X.reshape(len(X), -1)[D.valid].mean(0)
            Q['final_model'] = dict(channels=list(GREEDY8), lam=float(LAMS[i[0]]), ema=float(i[1]), weights=w[:, 0].reshape(8, 4).tolist(), intercept=float(D.y.mean() - mu @ w[:, 0]))
        R[ds] = Q
    save('features', R)


def level():
    """does the mean output of a subject follow the subject's mean PERCLOS"""
    D = Data('seed')
    mean = lambda o: np.array([np.mean([o[i].mean() for i in g]) for g in D.groups['reg']])
    y = mean(D.y)
    rho = lambda o: dict(zip(('rho', 'p'), map(float, stats.spearmanr(mean(o), y))), sd=float(mean(o).std()))
    R = {'sd_true': float(y.std()), 'ridge': rho(D.pred('Ridge-8')), 'eog': rho(D.pred('Ridge-EOG'))}
    R['nets'] = {n: float(np.mean([rho(o)['rho'] for o in outputs(D, s if s[0] == 'dg' else s[0])])) for n, s in NETS['seed'].items()}
    R['nets17'] = {n: rho(D.pred(f'{v}-17-reg'))['rho'] for n, v in ALL17.items()} | {'ridge': rho(D.pred('Ridge-17'))['rho']}
    X = D.de('realtime', norm='pop')                                 # features without any per-user normalisation, z-scored with the training subjects
    for c in ('r', 'ccc'):
        o = np.full(len(D.y), np.nan)
        for s, tr, te in outer_splits(D.sub):
            Z = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
            o[te] = nested_ridge(Z, D, c, only=[s])[0]['out'][te]
        a = D.reg(o)
        R['population_' + c] = summary(a) | rho(o)
    R['eeg_eog_rmse'] = rho(nested_ridge(D.feat('X_p8_eeg8_eog'), D, 'rmse')[0]['out'])
    R['mlp_eog'] = float(np.mean([rho(o)['rho'] for o in dg(D, 0, 'eog')]))
    # features x normalisation
    T = {}
    for f, n, reg, cls in (('offline', 'whole', ('Ridge-8', 'offline'), ('LR-8', 'offline')), ('offline', '5min', ('Ridge-8-LDScalib', 'offline'), ('LR-8-LDScalib', 'offline')),
                           ('window', 'whole', ('Ridge-8-wholenorm', 'realtime'), ('LR-8-wholenorm', 'realtime')), ('window', '5min', ('Ridge-8', 'realtime'), ('LR-8', 'realtime')),
                           ('window', 'population', ('Ridge-8-pop', 'realtime'), ('LR-8-pop', 'realtime'))):
        T[f'{f}|{n}'] = D.reg(D.pred(*reg)) | D.cls(D.pred(*cls))
    R['ablation'] = {k: summary(v) for k, v in T.items()}
    R['ablation_tests'] = {k: versus(T[k], T['offline|whole'], ('r', 'ccc', 'f1')) for k in T if k != 'offline|whole'}
    # median and MAD instead of mean and SD
    a, b = D.reg(D.pred('Ridge-8-rob')) | D.cls(D.pred('LR-8-rob')), D.reg(D.pred('Ridge-8')) | D.cls(D.pred('LR-8'))
    R['robust'] = versus(a, b, ('r', 'ccc', 'rmse', 'f1'))
    save('level', R)


def published():
    """means over the 23 sessions, the convention of the published SEED-VIG studies"""
    D = Data('seed')
    f = lambda o: dict(zip(('r', 'rmse'), (float(np.mean([m(o[i], D.y[i]) for g in D.groups['reg'] for i in g])) for m in (pearson, rmse))))
    mean = lambda O: {k: float(np.mean([f(o)[k] for o in O])) for k in ('r', 'rmse')}
    R = {'offline|ridge': f(D.pred('Ridge-8', 'offline')), 'offline|VIGNet': f(D.pred('VIGNet-8-reg', 'offline')), 'realtime|ridge': f(D.pred('Ridge-8')),
         'realtime|ridge_ls': f(nested_ridge(D.de(), D)[0]['ls']), 'eog|ridge': f(D.pred('Ridge-8-EOG')), 'eog|ridge_rmse': f(nested_ridge(D.feat('X_p8_eeg8_eog'), D, 'rmse')[0]['out']),
         'eog|MLP': mean(dg(D, 0, 'eog')), 'eog|DResNet': mean(dg(D, 2, 'eog'))}
    for n in ('VIGNet', 'DResNet', 'LaBraM FT', 'CBraMod FT', 'LaBraM frozen'):
        s = NETS['seed'][n]
        R[f'realtime|{n}'] = mean(outputs(D, s if s[0] == 'dg' else s[0]))
    save('published', R)


def curves():
    """number of training subjects (saved runs of vig/lcurve.py; three draws)"""
    R = {}
    for ds, runs, full in (('seed', {'ridge': 'Ridge-8', 'index': 'Index-8', 'EEG-Conformer': 'Conformer-8-reg'}, 20), ('drv', {'ridge': 'Ridge-ours8', 'index': 'Index-ours8', 'EEG-Conformer': 'Conformer-ours8-reg'}, 26)):
        D, d = Data(ds), RUNS / 'lc' / {'seed': 'seedvig', 'drv': 'cao'}[ds]
        C, V = {}, {}
        ns = (5, 10, 15, 20)
        for n, r in runs.items():
            for k in ns:
                q = [d / f'realtime__{r}-n{k}-d{i}' for i in range(3)]
                P = [np.load(x / 'predictions.npz')['out'].astype(float).ravel() for x in q if (x / 'predictions.npz').exists()] if k != full else [D.pred(r)]
                V[n, k] = np.mean([D.score(pearson, o) for o in P], 0)
            if full not in ns:
                V[n, full] = D.score(pearson, D.pred(r))
            C[n] = {str(k): float(V[n, k].mean()) for k in ns + ((full,) if full not in ns else ())}
        # frozen encoders on the same draws
        for n, e in (('CBraMod frozen', 'cbramod_spatial'),):
            f = OUT / f'curve_{ds}_{e}.npz'
            if f.exists():
                q = np.load(f)
                for k in ns:
                    V[n, k] = np.mean([D.score(pearson, o) for o in q[f'n{k}']], 0) if f'n{k}' in q.files else None
                V[n, full] = D.score(pearson, outputs(D, NETS[ds][n][0])[0])
                C[n] = {str(k): float(V[n, k].mean()) for k in sorted({k2 for m, k2 in V if m == n and V[m, k2] is not None})}
        T = {f'{n}|{a}-{b}': compare(V[n, b] - V[n, a], V['ridge', b] - V['ridge', a]) for n in C if n != 'ridge' for a, b in ((10, 20),)}
        add_holm(T, list(T))
        R[ds] = dict(curve=C, gain_vs_ridge=T)
    save('curves', R)


def calibration():
    """length of the calibration: every length scored on the windows after the first 20 min"""
    from vig.data import channel_idx, load_de, zscore_sessions
    D = Data('seed')
    X = load_de('causal', 'pop')[:, channel_idx(GREEDY8)]
    V, late = {}, 150
    g = [[i[D.t[i] >= late] for i in q] for q in D.groups['reg']]
    for n in (8, 15, 38, 75, 150):
        Z = zscore_sessions(X.copy(), D.sess, 'calib', calib=n)
        o = nested_ridge(Z, D)[0]['out']
        V[n] = np.array([np.mean([pearson(o[i], D.y[i]) for i in q]) for q in g])
    T = {str(n): compare(V[n], V[38]) for n in V if n != 38}
    add_holm(T, list(T))
    save('calibration', dict(minutes={str(n): round(n * 8 / 60, 1) for n in V}, r={str(n): float(v.mean()) for n, v in V.items()}, vs_5min=T))


def driving():
    """scores of the main models on the label as it is and with implausible reaction times limited: trials below 0.2 s left out, medians above 10 s set to 10 s"""
    from jne_checks import CENTRED, FASTEST, rt_median
    D = Data('drv')
    L = np.minimum(np.log(rt_median(D, *CENTRED, FASTEST)), np.log(10.))
    L = np.where(np.isfinite(L), L, D.y)                             # a few windows hold only trials below 0.2 s
    R = {}
    ls = nested_ridge(D.de(), D)[0]
    for lab, t in (('all', None), ('limited', L)):
        base = D.reg(D.pred('Ridge-ours8'), t)
        Q = {'ridge': dict(mean=summary(base)), 'vm_n': dict(mean=summary(D.reg(ls['vm_n'], t))), 'ls': dict(mean=summary(D.reg(ls['ls'], t)))}
        for n, s in NETS['drv'].items():
            a = evaluate(D, s if s[0] == 'dg' else s[0], None, t=t)
            Q[n] = dict(mean=summary(a), vs=versus(a, base))
        for k in ('r', 'ccc_cs', 'rmse'):
            add_holm({n: Q[n]['vs'][k] for n in NETS['drv']}, list(NETS['drv']))
        R[lab] = Q
    o = nested_ridge(D.de(), D, y=L)[0]['out']
    R['trained_on_limited'] = summary(D.reg(o, L)) | versus(D.reg(o, L), D.reg(D.pred('Ridge-ours8'), L), ('r', 'rmse'))
    save('driving', R)


def sensitivity():
    """checks of single choices: delta band, mains filter, alignment, stopped network, uncleaned driving recordings, tuning of the reference in the driving dataset"""
    from vig.data import zscore_sessions
    R = {'seed': {}, 'drv': {}}
    D = Data('seed')
    base = D.reg(D.pred('Ridge-8'))
    ch, w, f, bands = [ALL_CHANNELS.index(c) for c in GREEDY8], np.hanning(1600), np.fft.rfftfreq(1600, 1 / 200), [(1, 4), (4, 8), (8, 14), (14, 31), (31, 50)]
    raw, E = np.load(DATA / 'raw_cache/raw200_causal.npy', mmap_mode='r'), np.zeros((len(D.y), 8, 5))
    for i in range(0, len(raw), 885):
        x = np.asarray(raw[i:i + 885][:, ch], float)
        P = np.abs(np.fft.rfft((x - x.mean(2, keepdims=True)) * w)) ** 2
        E[i:i + 885] = np.stack([0.5 * np.log(P[:, :, (f >= lo) & (f < hi)].mean(2) + 1e-12) for lo, hi in bands], -1)
    z = lambda X, S: zscore_sessions(X.copy(), S, 'calib')
    ridge = lambda X: D.reg(nested_ridge(X, D)[0]['out'])
    R['seed']['delta'] = versus(ridge(z(E, D.sess)), ridge(z(E[:, :, 1:], D.sess)), ('r', 'ccc', 'rmse'))
    for n in ('notch50', 'notch45'):
        R['seed'][n] = versus(ridge(z(np.load(DATA / f'X_{n}.npy').astype(float), D.sess)), base, ('r', 'ccc', 'rmse'))
    for n, a, b in (('EEGNet', 'EEGNet-8-reg-EAtr-incEAte', 'EEGNet-8-reg'), ('Conformer', 'Conformer-8-reg-EAtr-incEAte', 'Conformer-8-reg')):
        R['seed'][f'mixed_alignment_{n}'] = versus(D.reg(D.pred(a)), D.reg(D.pred(b)), ('r',))
    R['seed']['deformer'] = [float(D.score(pearson, D.pred(n)).mean()) for n in ('Deformer-8-reg', 'Deformer-8-reg-s2')]
    pooled = lambda D, o: float(np.mean([pearson(o[i], D.y[i]) for i in (np.concatenate(g) for g in D.groups['reg'])]))
    R['seed']['pooled_r'] = pooled(D, D.pred('Ridge-8'))
    D = Data('drv')
    base, X = D.reg(D.pred('Ridge-ours8')), D.de()
    R['drv']['pooled_r'] = pooled(D, D.pred('Ridge-ours8'))
    P = np.load(ROOT / 'data/cao_cache/pow.npy', mmap_mode='r')
    from vig.cao_bench import ALL
    c = [ALL.index(k) for k in GREEDY8]
    dl = zscore_sessions(0.5 * np.asarray(P[:, c, :1]).astype(float), D.sess, 'calib')
    R['drv']['delta'] = versus(D.reg(nested_ridge(np.concatenate([dl, X], 2), D)[0]['out']), base, ('r', 'ccc', 'rmse'))
    G = Gram(X, D)
    ref = {'rmse': D.reg(nested_ridge(G, D, 'rmse')[0]['out']), 'no_gamma': D.reg(nested_ridge(X[:, :, :3], D)[0]['out'])}
    for n in ('CBraMod frozen', 'LaBraM frozen'):
        a = evaluate(D, NETS['drv'][n][0])
        R['drv'][n] = {k: versus(a, v, ('r', 'ccc_cs', 'rmse', 'ccc')) for k, v in ref.items()}
    for n in ('CBraMod frozen',):                                    # same encoder on the two datasets: gain against the ridge
        S = Data('seed')
        R['drv'][n]['seed_gain'] = float((S.score(pearson, outputs(S, NETS['seed'][n][0])[0]) - S.score(pearson, S.pred('Ridge-8'))).mean())
    raw = lambda n: np.load(RUNS / 'cao_raw' / f'realtime__{n}' / 'predictions.npz')['out'].astype(float)
    M, B = {}, None
    for mt in ('ours8', 'cao8', 'frontal', 'frontal-noFp', 'unicorn-default', 'all30'):
        a = D.reg(raw(f'Ridge-{mt}').ravel()) | D.cls(raw(f'LR-{mt}'))
        b = evaluate(D, f'Ridge-{mt}', f'LR-{mt}')
        B = B or a
        M[mt] = dict(cleaned=summary(b), raw=summary(a), raw_vs_cleaned=versus(a, b, ('r', 'ccc', 'f1')), vs_ours_raw=versus(a, B, ('r', 'f1')) if mt != 'ours8' else {})
    for k in ('r', 'ccc', 'f1'):
        add_holm({n: q['raw_vs_cleaned'][k] for n, q in M.items()}, list(M))
        if k != 'ccc':
            add_holm({n: q['vs_ours_raw'][k] for n, q in M.items() if n != 'ours8'}, [n for n in M if n != 'ours8'])
    R['drv']['raw'] = M
    save('sensitivity', R)


if __name__ == '__main__':
    from jne_alarm import alarm, alarm_driving                                                              # noqa: F401
    OUT.mkdir(parents=True, exist_ok=True)
    for part in sys.argv[1:]:
        globals()[part]()
        print(part, 'done', flush=True)
