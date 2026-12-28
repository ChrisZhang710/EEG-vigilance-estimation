"""Post hoc checks written down (TODO_Q.md, R-5) before they were run; CPU only.  Each part writes runs/2026-12-28/ec_<part>.json

  python scripts/error_and_controls.py scale     # error decomposition; least-squares recalibration (inner out-of-fold outputs); limits 0-1
  python scripts/error_and_controls.py nets      # networks of domain_generalization.py against the rescaled ridge on the same input
  python scripts/error_and_controls.py post      # RMSE after the common output correction, all networks; VIGNet against the re-tuned ridge
  python scripts/error_and_controls.py tost      # non-inferiority / equivalence of the ridge against the frozen CBraMod probe
  python scripts/error_and_controls.py rt        # driving dataset with the reaction time limited to 0.2-10 s
  python scripts/error_and_controls.py bands     # driving dataset: regional theta and alpha power against log RT, both releases
  python scripts/error_and_controls.py sites     # temporal or posterior electrodes only, with and without gamma
  python scripts/error_and_controls.py eyes      # partial correlation given time AND the EOG model; stricter eyes-open windows
  python scripts/error_and_controls.py alarm     # fully nested alarm against its own surrogate; detection against the allowed delay
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vig.constants import BANDS, CALIB_WINDOWS, GREEDY8                                                      # noqa: E402
from vig.metrics import bal_acc, bootstrap_ci, causal_ema, ccc, holm, macro_f1, paired_wilcoxon, pearson     # noqa: E402

RUNS, OUT = ROOT / 'runs' / '2026-11-23', ROOT / 'runs' / '2026-12-28'
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))


def seed_vig():
    from vig.data import channel_idx, load_de, load_meta
    m = load_meta()
    X = load_de('causal', 'calib')[:, channel_idx(GREEDY8)]
    y = m['perclos'].astype(float)
    return X, y, np.ones(len(y), bool), m, m['t'] >= CALIB_WINDOWS, lambda n: RUNS / f'realtime__{n}'


def driving():
    from vig.cao_bench import ALL, MONTAGES, de_features, load_meta
    m = load_meta()
    X = de_features('realtime', m)[:, [ALL.index(c) for c in MONTAGES['ours8']]]
    y = m['perclos'].astype(float)
    v = np.isfinite(y)
    return X, y, v, m, v & (m['t'] >= CALIB_WINDOWS), lambda n: RUNS / 'cao' / f'realtime__{n}'


def pred(d):
    return np.load(d / 'predictions.npz')['out'].astype(float).ravel()


def correct(o, y, sub, mask):
    z = o.copy()
    for s in np.unique(sub[mask]):
        j = mask & (sub != s)
        z[sub == s] = y[j].mean() + y[j].std() / o[j].std() * (o[sub == s] - o[j].mean())
    return z


def subj(f, sub, mask):
    return np.array([f(mask & (sub == s)) for s in np.unique(sub[mask])])


def cmp_(a, b):
    """a minus b, paired over subjects"""
    return dict(a=float(np.mean(a)), b=float(np.mean(b)), diff=float(np.mean(a - b)), ci=[float(v) for v in bootstrap_ci(a - b, 10000)],
                p=paired_wilcoxon(a, b), a_higher=int((a > b).sum()), n=len(a))


def recalibrated(X, y, valid, m, mask, run):
    """Ridge-8 with the settings of the saved run; per fold the slope (least squares) and the SD ratio (variance matching) of the
    training subjects' inner out-of-fold outputs, applied to the test subject"""
    from vig.models import linear_fit_predict
    from vig.splits import inner_splits, outer_splits
    sub, sess = m['subject'], m['session']
    X = X.reshape(len(y), -1)
    folds = json.loads((run / 'exp.json').read_text())['folds']
    base, Z, k = pred(run), {n: np.full(len(y), np.nan) for n in ('vm', 'ols')}, []
    for s, tr, te in outer_splits(sub):
        f = folds[str(int(s))]
        oof = np.full(len(y), np.nan)
        for itr, iva in inner_splits(sub, tr):
            g = itr[valid[itr]]
            oof[iva] = linear_fit_predict(X[g], y[g], [X[iva]], 'reg', f['hp'])[0]
        sm = causal_ema(oof[tr], f['alpha'], sess[tr])
        a, b = sm[mask[tr]], y[tr][mask[tr]]
        cov = np.mean((a - a.mean()) * (b - b.mean()))
        q = dict(vm=b.std() / a.std(), ols=cov / a.var())
        k.append((q['vm'], q['ols'], np.corrcoef(a, b)[0, 1]))
        for n in Z:
            Z[n][te] = b.mean() + q[n] * (base[te] - a.mean())
    return base, Z, np.array(k)


def scale():
    from vig.data import to_class
    R = {}
    for name, D in (('seedvig', seed_vig), ('driving', driving)):
        X, y, valid, m, mask, d = D()
        r8 = 'Ridge-8' if name == 'seedvig' else 'Ridge-ours8'
        base, Z, k = recalibrated(X, y, valid, m, mask, d(r8))
        sub = m['subject']
        S = {'none': base, 'vm': pred(d(r8 + '-VM')), 'vm_n': pred(d(r8 + '-VMn')), 'ols': Z['ols']}
        assert np.nanmax(np.abs(S['vm'] - Z['vm'])[mask]) < 1e-6 * max(1, np.nanmax(np.abs(S['vm'][mask]))), 'VM not reproduced'
        if name == 'seedvig':
            S |= {'ols_clip': np.clip(Z['ols'], 0, 1), 'vm_clip': np.clip(S['vm'], 0, 1), 'vm_n_clip': np.clip(S['vm_n'], 0, 1),
                  'lambda_rmse': pred(d('Ridge-8-selRMSE')), 'VIGNet': pred(d('VIGNet-8-reg'))}
        else:
            S |= {'VIGNet': pred(d('VIGNet-ours8-reg')), 'Probe': pred(d('Probe-ours8-reg'))}
        Q, T = {}, {}
        for n, o in S.items():
            f = lambda i: (pearson(o[i], y[i]), ccc(o[i], y[i]), rmse(o[i], y[i]), o[i].std() / y[i].std(), (o[i].mean() - y[i].mean()) ** 2,
                           np.mean((o[i] - o[i].mean() - y[i] + y[i].mean()) ** 2), y[i].var())
            T[n] = subj(f, sub, mask)
            t = T[n]
            Q[n] = dict(zip(('r', 'ccc', 'rmse', 'sd_ratio', 'mse_level', 'mse_within', 'var_y'), t.mean(0).tolist()))
            kk, rr, vv = t[:, 3], t[:, 0], t[:, 6]
            assert np.allclose(t[:, 5], vv * (1 + kk ** 2 - 2 * kk * rr)) and np.allclose(t[:, 2] ** 2, t[:, 4] + t[:, 5])
            Q[n]['pooled_rmse'] = float(np.sqrt((t[:, 4] + t[:, 5]).mean()))
            if name == 'seedvig':
                lab = to_class(y)
                Q[n]['bal_acc'] = float(subj(lambda i: bal_acc(to_class(o[i]), lab[i]), sub, mask).mean())
                Q[n]['macro_f1'] = float(subj(lambda i: macro_f1(to_class(o[i]), lab[i]), sub, mask).mean())
        Q['slope_vm'], Q['slope_ols'], Q['oof_r_pooled'] = k.mean(0).tolist()
        r, kk = T['none'][:, 0], T['none'][:, 3]
        Q['n_subjects_within_error_must_rise'] = int((kk > 2 * r - 1).sum())      # rescaling to k = 1 raises the within-subject error
        Q['n_subjects'] = len(r)
        Q['tests'] = {f'{a}_vs_{b}': {c: cmp_(T[a][:, i], T[b][:, i]) for i, c in ((1, 'ccc'), (2, 'rmse'), (4, 'mse_level'), (5, 'mse_within'))}
                      for a, b in ([('vm', 'none'), ('ols', 'none'), ('ols', 'vm'), ('VIGNet', 'ols')] + (
                          [('ols_clip', 'none'), ('VIGNet', 'ols_clip'), ('ols', 'lambda_rmse'), ('vm_n', 'none')] if name == 'seedvig' else [('Probe', 'ols')]))}
        Q['n_negative_slopes'] = int((k[:, 1] < 0).sum())
        R[name] = Q
    return R


NETS8 = {'EEGNet': 'EEGNet-8-reg', 'ShallowConvNet': 'Shallow-8-reg', 'EEG-Conformer': 'Conformer-8-reg', 'CBraMod FT': 'CBraMod-8-reg', 'LaBraM FT': 'LaBraM-8-reg',
         'CBraMod probe': 'CBraModLP-8-reg', 'VIGNet': 'VIGNet-8-reg', 'InterpretableCNN': 'ICNN-8-reg', 'EEGNet, incremental EA': 'EEGNet-8-reg-incEA',
         'LaBraM recipe': 'LaBraM-8-reg-recipe', 'EmoCaps': 'EmoCaps-8-reg', 'Ridge lambda RMSE': 'Ridge-8-selRMSE', 'Ridge lambda CCC': 'Ridge-8-selCCC',
         'Ridge-17': 'Ridge-17', 'EEGNet-17': 'EEGNet-17-reg', 'ShallowConvNet-17': 'Shallow-17-reg', 'EEG-Conformer-17': 'Conformer-17-reg', 'CBraMod FT-17': 'CBraMod-17-reg',
         'LaBraM FT-17': 'LaBraM-17-reg', 'CBraMod probe-17': 'CBraModLP-17-reg'}
FAMILY = ('EEGNet', 'ShallowConvNet', 'EEG-Conformer', 'CBraMod FT', 'LaBraM FT', 'CBraMod probe', 'VIGNet', 'InterpretableCNN', 'EEGNet-17', 'ShallowConvNet-17', 'EEG-Conformer-17',
          'CBraMod FT-17', 'LaBraM FT-17', 'CBraMod probe-17')


def nets():
    """MLP and domain generalization networks against the ridge on the same input (limited to +-10, lambda chosen by r) whose output is
    rescaled with the least-squares slope of the inner out-of-fold outputs; SEED-VIG outputs limited to 0-1 like those of the networks"""
    sys.path.insert(0, str(ROOT / 'scripts'))
    from domain_generalization import MODELS, load
    from vig.metrics import ALPHAS, select_score
    from vig.splits import inner_splits, outer_splits
    R = {}
    for name in ('realtime', 'eog', 'offline', 'driving'):
        X, y, valid, m, mask, _ = load(name)
        X, sub, sess, lams = X.astype(np.float64), m['subject'], m['session'], 10.0 ** np.arange(0, 8)

        def fit(tr, te):
            mu, ym = X[tr].mean(0), y[tr].mean()
            w, V = np.linalg.eigh((X[tr] - mu).T @ (X[tr] - mu))
            return ((X[te] - mu) @ V) @ ((V.T @ ((X[tr] - mu).T @ (y[tr] - ym)))[:, None] / (w[:, None] + lams)) + ym
        o, neg = np.full(len(y), np.nan), 0
        for _, tr, te in outer_splits(sub):
            oof = np.full((len(y), len(lams)), np.nan)
            for itr, iva in inner_splits(sub, tr):
                oof[iva] = fit(itr[valid[itr]], iva)
            sc = [[select_score(np.nan_to_num(causal_ema(oof[tr][:, i], a, sess[tr])), 'reg', None, np.nan_to_num(y[tr]), sub[tr], mask[tr], 'r') for a in ALPHAS]
                  for i in range(len(lams))]
            i, a = np.unravel_index(np.argmax(sc), (len(lams), len(ALPHAS)))
            u, v = causal_ema(oof[tr][:, i], ALPHAS[a], sess[tr])[mask[tr]], y[tr][mask[tr]]
            b = np.mean((u - u.mean()) * (v - v.mean())) / u.var()
            neg += b < 0
            o[te] = v.mean() + b * (causal_ema(fit(tr[valid[tr]], te)[:, i], ALPHAS[a], sess[te]) - u.mean())
        if name != 'driving':
            o = np.clip(o, 0, 1)
        net = np.full((len(MODELS), 3, len(y)), np.nan)
        for g in sorted((OUT / f'dg_{name}').glob('fold_*_*.npz')):
            q = np.load(g)
            net[:, int(g.stem.split('_')[2]), q['te']] = q['out']
        E = lambda p, h: subj(lambda i: h(p[i], y[i]), sub, mask)
        K = (('r', pearson), ('ccc', ccc), ('rmse', rmse))
        z = correct(o, y, sub, mask)
        R[name] = dict(ridge_ols={h: float(E(o, f).mean()) for h, f in K} | dict(ccc_post=float(E(z, ccc).mean()), n_negative_slopes=int(neg)))
        for h, f in K:
            c = {n: cmp_(np.mean([E(net[i, s], f) for s in range(3)], 0), E(o, f)) for i, n in enumerate(MODELS)}
            for n, p in zip(MODELS, holm([c[n]['p'] for n in MODELS])):
                c[n]['p_holm'] = float(p)
            R[name][h] = c
    return R


def post():
    X, y, valid, m, mask, d = seed_vig()
    sub = m['subject']
    E = lambda o, f: subj(lambda i: f(o[i], y[i]), sub, mask)
    ref = correct(pred(d('Ridge-8')), y, sub, mask)
    a = {'rmse': E(ref, rmse), 'ccc': E(ref, ccc)}
    R = {'Ridge-8': {k: float(v.mean()) for k, v in a.items()}}
    for n, f in NETS8.items():
        if not d(f).exists():
            print('missing', f)
            continue
        z = correct(pred(d(f)), y, sub, mask)
        R[n] = {'rmse': cmp_(E(z, rmse), a['rmse']), 'ccc': cmp_(E(z, ccc), a['ccc'])}
    for k in ('rmse', 'ccc'):
        fam = [n for n in FAMILY if n in R]
        for n, p in zip(fam, holm([R[n][k]['p'] for n in fam])):
            R[n][k]['p_holm'] = float(p)
    g = [pred(d(f'GRU-8-reg{x}')) for x in ('', '-s2', '-s3')]
    R['GRU'] = {'rmse': cmp_(np.mean([E(correct(o, y, sub, mask), rmse) for o in g], 0), a['rmse'])}
    v, l = pred(d('VIGNet-8-reg')), pred(d('Ridge-8-selRMSE'))
    R['VIGNet_vs_lambda_rmse'] = {k: cmp_(E(v, f), E(l, f)) for k, f in (('r', pearson), ('ccc', ccc), ('rmse', rmse))}
    sess, o = m['session'], pred(d('LaBraM-8-reg-recipe'))                       # mean over sessions, the convention of the published studies
    q = pred(d('LaBraM-8-reg'))
    R['per_session'] = {n: {k: float(np.mean([f(p[mask & (sess == u)], y[mask & (sess == u)]) for u in np.unique(sess)])) for k, f in (('r', pearson), ('rmse', rmse))}
                        for n, p in (('LaBraM recipe', o), ('LaBraM FT', q), ('Ridge-8', pred(d('Ridge-8'))))}
    return R


def tost():
    from vig.equiv import paired
    X, y, valid, m, mask, d = seed_vig()
    sub = m['subject']
    R = {}

    def table(o):
        z = correct(o, y, sub, mask)
        return {int(s): dict(r=pearson(o[i], y[i]), ccc=ccc(o[i], y[i]), rmse=rmse(o[i], y[i]), ccc_post=ccc(z[i], y[i]))
                for s in np.unique(sub) for i in [mask & (sub == s)]}
    A = table(pred(d('Ridge-8')))
    for n in ('CBraModLP-8-reg', 'CBraModLP-17-reg', 'VIGNet-8-reg', 'EEGNet-8-reg'):
        B = table(pred(d(n)))
        R[n] = {k: paired(A, B, k) for k in ('r', 'ccc', 'rmse')}
        R[n]['ccc_post'] = paired({s: {'ccc': v['ccc_post']} for s, v in A.items()}, {s: {'ccc': v['ccc_post']} for s, v in B.items()}, 'ccc')
    from vig.data import to_class
    lab, load = to_class(y), lambda n: np.load(d(n) / 'predictions.npz')['out'].astype(float)

    def classes(o):
        c = np.argmax(o, 1) if o.ndim == 2 else to_class(o)
        return {int(s): dict(macroF1=macro_f1(c[i], lab[i]), balAcc=bal_acc(c[i], lab[i])) for s in np.unique(sub) for i in [mask & (sub == s)]}
    R['classes'] = {f'{a}|{n}|{k}': paired(classes(load(a)), classes(load(n)), k)
                    for a in ('LR-8', 'Ridge-8-VM') for n in ('CBraModLP-8-cls', 'CBraModLP-17-cls') for k in ('macroF1', 'balAcc')}
    return R


def rt():
    from vig.metrics import ALPHAS                                                                                                   # noqa: F401
    from vig.models import LINEAR_GRID, linear_fit_predict
    from vig.experiment import _choose_alpha
    from vig.splits import inner_splits, outer_splits
    X, y, valid, m, mask, d = driving()
    sub, sess = m['subject'], m['session']
    lo, hi = np.log(0.2), np.log(10.0)
    L = np.where(valid, np.clip(y, lo, hi), np.nan)
    P = {n: pred(d(f)) for n, f in (('Ridge', 'Ridge-ours8'), ('EEGNet', 'EEGNet-ours8-reg'), ('EEG-Conformer', 'Conformer-ours8-reg'), ('CBraMod probe', 'Probe-ours8-reg'),
                                    ('VIGNet', 'VIGNet-ours8-reg'), ('InterpretableCNN', 'ICNN-ours8-reg'))}
    F = X.reshape(len(y), -1)

    def refit(kind):
        out = np.full(len(y), np.nan)
        for s, tr, te in outer_splits(sub):
            g = tr[valid[tr]]
            a, b = (lo, hi) if kind == 'limited' else np.percentile(y[g], [1, 99])
            t = np.where(valid, np.clip(y, a, b), np.nan)
            best = (None, None, -np.inf)
            for hp in LINEAR_GRID['reg']:
                oof = np.full(len(tr), np.nan)
                for itr, iva in inner_splits(sub, tr):
                    q = itr[valid[itr]]
                    oof[np.searchsorted(tr, iva)] = linear_fit_predict(F[q], t[q], [F[iva]], 'reg', hp)[0]
                al, sc = _choose_alpha(oof, tr, 'reg', dict(m, perclos=t), mask, None)
                if sc > best[2]:
                    best = (hp, al, sc)
            out[te] = causal_ema(linear_fit_predict(F[g], t[g], [F[te]], 'reg', best[0])[0], best[1], sess[te])
        return out
    P['Ridge, trained on the limited RT'] = refit('limited')
    P['Ridge, trained on the networks\' target'] = refit('percentile')
    P['Ridge + VM'] = pred(d('Ridge-ours8-VM'))
    R = {}
    for lab, t in (('full', y), ('limited', L)):
        E = lambda o, f: subj(lambda i: f(o[i], t[i]), sub, mask)
        T = {n: dict(r=E(o, pearson), ccc=E(o, ccc), rmse=E(o, rmse), sd_ratio=subj(lambda i: o[i].std() / t[i].std(), sub, mask),
                     ccc_post=E(correct(o, t, sub, mask), ccc), rmse_post=E(correct(o, t, sub, mask), rmse)) for n, o in P.items()}
        R[lab] = {n: {k: float(v.mean()) for k, v in q.items()} for n, q in T.items()}
        R[lab]['versus_ridge'] = {}
        nets = ('EEGNet', 'EEG-Conformer', 'CBraMod probe', 'VIGNet', 'InterpretableCNN')
        for k in ('r', 'ccc', 'rmse', 'ccc_post', 'rmse_post'):
            c = {n: cmp_(T[n][k], T['Ridge'][k]) for n in T if n != 'Ridge'}
            for n, p in zip(nets, holm([c[n]['p'] for n in nets])):
                c[n]['p_holm'] = float(p)
            R[lab]['versus_ridge'][k] = c
        sd = subj(lambda i: t[i].std(), sub, mask)
        R[lab]['sd_label'] = [float(sd.min()), float(np.median(sd)), float(sd.max())]
    return R


def bands():
    from vig.cao_data import ALL, CACHE, CALIB, load_meta
    from vig.cao_report import REGIONS, frontal_checks
    import vig.cao_report as cr
    R = {}
    for rel, cache in (('cleaned', CACHE), ('raw', Path(str(CACHE) + '_raw'))):
        m = load_meta(cache)
        E = np.load(Path(cache) / 'de_causal.npy', mmap_mode='r')                  # 0.5 log power + constant, per 8-s window, not normalised
        y, sess, sub, t = m['perclos'], m['session'], m['subject'], m['t']
        rows = []
        for reg, chs in REGIONS.items():
            ci = [ALL.index(c) for c in chs]
            for b, band in enumerate(('theta', 'alpha', 'beta', 'gamma')):
                v = np.asarray(E[:, ci, b], float).mean(1)
                per = {}
                for s in np.unique(sess):
                    i = (sess == s) & (t >= CALIB) & np.isfinite(y)
                    if i.sum() > 20:
                        per.setdefault(int(sub[i][0]), []).append(stats.spearmanr(v[i], y[i])[0])
                r = np.array([np.mean(x) for x in per.values()])
                rows.append(dict(region=reg, band=band, rho=float(r.mean()), n_pos=int((r > 0).sum()), n=len(r), p=float(stats.wilcoxon(r).pvalue)))
        old, cr.CACHE = cr.CACHE, Path(cache)
        F = frontal_checks(m)
        cr.CACHE = old
        allp = [q['p'] for q in rows if q['band'] in ('theta', 'alpha')] + F.p.tolist()
        ph = holm(allp)                                                            # one family: the 16 tests of the table plus these 8
        for q, p in zip([q for q in rows if q['band'] in ('theta', 'alpha')], ph):
            q['p_holm24'] = float(p)
        R[rel] = dict(de=rows, table=[dict(region=a.region, band=a.band, rho=a.mean_rho, p=a.p, p_holm=a.p_holm, p_holm24=float(q)) for a, q in zip(F.itertuples(), ph[8:])])
    return R


def sites():
    from vig.experiment import _choose_alpha
    from vig.models import LINEAR_GRID, linear_fit_predict
    from vig.splits import inner_splits, outer_splits
    X, y, valid, m, mask, d = seed_vig()
    sub, sess = m['subject'], m['session']
    T = [i for i, c in enumerate(GREEDY8) if c in ('T7', 'TP7', 'TP8')]
    P = [i for i in range(8) if i not in T]
    V = {'all': pred(d('Ridge-8'))}
    B = [b for b in range(4) if BANDS and list(BANDS)[b] != 'gamma']
    for n, c, b in (('temporal', T, range(4)), ('posterior', P, range(4)), ('temporal_no_gamma', T, B), ('posterior_no_gamma', P, B)):
        F = X[:, c][:, :, list(b)].reshape(len(y), -1)
        out = np.full(len(y), np.nan)
        for s, tr, te in outer_splits(sub):
            best = (None, None, -np.inf)
            for hp in LINEAR_GRID['reg']:
                oof = np.full(len(y), np.nan)
                for itr, iva in inner_splits(sub, tr):
                    oof[iva] = linear_fit_predict(F[itr], y[itr], [F[iva]], 'reg', hp)[0]
                a, sc = _choose_alpha(oof[tr], tr, 'reg', m, mask, None)
                if sc > best[2]:
                    best = (hp, a, sc)
            out[te] = causal_ema(linear_fit_predict(F[tr], y[tr], [F[te]], 'reg', best[0])[0], best[1], sess[te])
        V[n] = out
    r = {n: subj(lambda i: pearson(o[i], y[i]), sub, mask) for n, o in V.items()}
    return dict(r={n: float(v.mean()) for n, v in r.items()}, tests={f'{a}_vs_{b}': cmp_(r[a], r[b]) for a, b in (
        ('temporal', 'posterior'), ('temporal_no_gamma', 'posterior_no_gamma'), ('temporal', 'temporal_no_gamma'), ('posterior', 'posterior_no_gamma'),
        ('temporal', 'all'), ('posterior', 'all'), ('temporal_no_gamma', 'all'), ('posterior_no_gamma', 'all'))})


def eyes():
    X, y, valid, m, mask, d = seed_vig()
    sub, t = m['subject'], m['t'].astype(float)
    o, e, g = pred(d('Ridge-8')), pred(d('Ridge-EOG')), pred(d('Ridge-8-EOGreg'))

    def part(a, b, C):
        C = np.column_stack([np.ones(len(a))] + C)
        q = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
        return pearson(q(a), q(b))
    R = {'partial_time_and_eog': {}}
    for n, p in (('Ridge-8', o), ('EEG after EOG regression', g)):
        v = subj(lambda i: part(p[i], y[i], [t[i], e[i]]), sub, mask)
        R['partial_time_and_eog'][n] = dict(mean=float(v.mean()), ci=[float(x) for x in bootstrap_ci(v, 10000)], n_pos=int((v > 0).sum()), p=paired_wilcoxon(v, 0 * v))
    for th in (0.35, 0.2, 0.1, 0.05):
        K = [s for s in np.unique(sub) if (mask & (sub == s) & (y < th)).sum() > 30 and y[mask & (sub == s) & (y < th)].std() > 0]
        a, b = (np.array([pearson(p[i], y[i]) for s in K for i in [mask & (sub == s) & (y < th)]]) for p in (o, e))
        n_win = int(sum((mask & (sub == s) & (y < th)).sum() for s in K))
        R[f'below_{th}'] = dict(n_subjects=len(K), n_windows=n_win, eeg=float(a.mean()), eog=float(b.mean()), p_eeg_gt0=paired_wilcoxon(a, 0 * a), eeg_vs_eog=cmp_(a, b))
    return R


def alarm():
    from vig.alarms import alarm_triggers, choose, nested_operating_point, sweep, true_events
    from vig.p8 import _alarm_inputs, _nested_nested_raw
    from vig.p9 import SEED_CIRC, _first_delays
    meta, S = _alarm_inputs(RUNS, ['Ridge-8'])
    ev = {s['session']: true_events(s['y'], 'abs') for s in S}
    op = nested_operating_point(sweep(S, 'Ridge-8', 'rel', 'abs')).set_index('subject')
    sets = {'deployed': {int(s): (op.loc[s].alpha, op.loc[s].level, int(op.loc[s].m)) for s in op.index}}
    N, sess, t = _nested_nested_raw(), meta['session'], meta['t']
    sets['nested'] = {}
    for k in sets['deployed']:
        Sk = []
        for s in S:
            if s['subject'] != k:
                te, raw, _ = N[(k, int(s['subject']))]
                i = np.where(sess == s['session'])[0]
                i = i[np.argsort(t[i])]
                Sk.append(dict(subject=s['subject'], session=s['session'], y=s['y'], raw={'R': raw[np.searchsorted(te, i)]}))
        a, l, q = choose(sweep(Sk, 'R', 'rel', 'abs'))
        sets['nested'][k] = (a, l, int(q))
    TAU = list(range(0, 601, 10))
    subs = sorted(sets['deployed'])
    n_ev = {k: sum(len(ev[s['session']]) for s in S if s['subject'] == k) for k in subs}
    hours = sum((len(s['y']) - CALIB_WINDOWS) * 8 / 3600 for s in S)
    K = [k for k in subs if n_ev[k]]

    def count(trains):
        """per subject: detections with a delay of at most tau, the full window, false alarms"""
        c = {k: np.zeros(len(TAU) + 2) for k in subs}
        for s in S:
            dl, fa = _first_delays(ev[s['session']], trains[s['session']])
            c[s['subject']] += np.array([np.sum(dl <= x) for x in TAU] + [np.isfinite(dl).sum(), fa], float)
        return c
    R = dict(tau=TAU, n_events=int(sum(n_ev.values())))
    for name, st in sets.items():
        tr = {s['session']: alarm_triggers(s['raw']['Ridge-8'], 'rel', *st[int(s['subject'])])[0] for s in S}
        real, rng = count(tr), np.random.default_rng(SEED_CIRC)
        circ, pool = {k: np.zeros(len(TAU) + 2) for k in subs}, []
        for _ in range(200):
            q = {}
            for s in S:
                T = len(s['y']) - CALIB_WINDOWS
                q[s['session']] = np.sort(CALIB_WINDOWS + (tr[s['session']] - CALIB_WINDOWS + rng.integers(1, T)) % T)
            c = count(q)
            pool.append(sum(c.values()))
            for k in subs:
                circ[k] += c[k] / 200
        tot, pool = sum(real.values()), np.array(pool)
        rate = lambda c, j: np.array([c[k][j] / n_ev[k] for k in K])
        idx = {'60': TAU.index(60), '120': TAU.index(120), '180': TAU.index(180), 'full': len(TAU)}
        R[name] = dict(detected=int(tot[-2]), det_rate=tot[-2] / R['n_events'], fa_h=tot[-1] / hours, circular=float(pool[:, -2].mean() / R['n_events']),
                       curve=(tot[:-2] / R['n_events']).tolist(), circ_curve=(pool[:, :-2].mean(0) / R['n_events']).tolist(),
                       circ_q95=(np.quantile(pool[:, :-2], 0.95, axis=0) / R['n_events']).tolist(),
                       vs_circular={k: dict(rate=float(tot[j] / R['n_events']), circ=float(pool[:, j].mean() / R['n_events']), p=paired_wilcoxon(rate(real, j), rate(circ, j))) for k, j in idx.items()})
    return R


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for part in sys.argv[1:]:
        q = globals()[part]()
        (OUT / f'ec_{part}.json').write_text(json.dumps(q, indent=1, default=float))
        print(part, 'done')
