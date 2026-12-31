"""Figures of the JNE manuscript, drawn from the saved predictions and the results of jne_analysis.py.

  python scripts/figures_jne.py [trend scale models weights alarm curves calibration]      # default: all -> report/figures/jne_*.pdf"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from matplotlib.ticker import FuncFormatter, NullFormatter                                                   # noqa: E402
from jne_core import CAL, Data, GREEDY8, Gram, OUT, RUNS, load, nested_ridge, pearson                          # noqa: E402
from vig.paper import COL, FIG, _style                                                                       # noqa: E402

plt = _style()
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2, 'legend.fontsize': 7.2})
BLUE, GREY, RED, GREEN, AMBER, INK = (COL[k] for k in ('rt', 'off', 'red', 'green', 'amber', 'ink'))
plain = FuncFormatter(lambda v, _: f'{v:g}')


def strips(ax, G, at, log=False):
    """one column of dots per group (a subject each) with the mean (median on a log axis) as a bar"""
    rng = np.random.default_rng(1)
    for x, (v, c) in zip(at, G):
        ax.scatter(x + rng.uniform(-.14, .14, len(v)), v, s=8, color=c, alpha=.65, lw=0, zorder=3)
        ax.plot([x - .28, x + .28], [np.median(v) if log else np.mean(v)] * 2, color=INK, lw=1.8, zorder=4)
    ax.grid(axis='x', visible=False)


def median_session(D, r):
    s = sorted(D.S, key=lambda u: r[list(D.S).index(u)])[len(D.S) // 2]
    return s, np.where(D.sess == np.unique(D.sess[D.sub == s])[0])[0]


def trend():
    S, V = Data('seed'), Data('drv')
    ss = pd.read_csv(RUNS / 'external_cao2019_sessions.csv')
    un = ss[ss.variant == 'A_cpz'].groupby('subject').rho.mean().values
    G = [(S.score(pearson, S.pred('Ridge-8', 'offline')), GREY), (S.score(pearson, S.pred('Ridge-8')), BLUE), (V.score(pearson, V.pred('Ridge-ours8', 'offline')), GREY),
         (V.score(pearson, V.pred('Ridge-ours8')), BLUE), (un, GREEN)]
    fig = plt.figure(figsize=(6.3, 2.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1], hspace=.16, wspace=.4, left=.08, right=.985, top=.9, bottom=.215)
    ax = fig.add_subplot(gs[:, 0])
    at = [0, 1, 2.5, 3.5, 4.7]
    strips(ax, G, at)
    ax.axhline(0, color=COL['muted'], lw=.8)
    ax.set_xticks(at, ['offline', 'real\ntime', 'offline', 'real\ntime', 'unchanged\nmodel'], fontsize=6.1)
    ax.set_ylim(-.35, 1.0)
    ax.set_ylabel('within-session correlation', labelpad=1)
    ax.set_title('(a) Per subject', loc='left')
    for x, t in ((.5, 'SEED-VIG'), (3.5, 'driving dataset')):
        ax.text(x, -.2, t, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=7.4, color=INK, weight='bold')
    o, r = S.pred('Ridge-8'), G[1][0]
    s, i = median_session(S, r)
    E = pd.read_csv(RUNS / 'external_cao2019_example.csv')
    c = o[i[:CAL]]
    z2 = E.display.values
    k = int(round(5 * 60 / 8 * 1))
    dt = E.t_min.diff().median()
    n2 = int(round(38 * 8 / 60 / dt))
    P = [('(b) SEED-VIG', S.t[i] * 8 / 60, S.y[i], 'PERCLOS', (o[i] - c.mean()) / c.std(), BLUE, None),
         ('(c) Driving, same model', E.t_min.values, E.local_rt.values, 'reaction\ntime (s)', (z2 - z2[:n2].mean()) / z2[:n2].std(), GREEN, 'log')]
    for j, (title, t, y, lab, z, col, sc) in enumerate(P):
        a, b = fig.add_subplot(gs[0, j + 1]), fig.add_subplot(gs[1, j + 1])
        for x in (a, b):
            x.axvspan(0, 38 * 8 / 60, color=COL['grid'], lw=0)
            x.set_xlim(0, t.max())
            x.grid(axis='x', visible=False)
        a.plot(t, y, color=INK, lw=.9)
        b.plot(t, z, color=col, lw=.9)
        if sc:
            a.set_yscale(sc)
            a.yaxis.set_major_formatter(plain)
            a.yaxis.set_minor_formatter(NullFormatter())
        a.tick_params(labelbottom=False)
        a.set_ylabel(lab, labelpad=1)
        b.set_ylabel('output', labelpad=1)
        b.set_xlabel('time in session (min)')
        a.set_title(title, loc='left')
    fig.savefig(FIG / 'jne_trend.pdf')
    print('trend: median subject', s, 'r', round(float(r[list(S.S).index(s)]), 2), 'means', [round(float(np.mean(g[0])), 3) for g in G])


def scale():
    R = load('scale')
    fig = plt.figure(figsize=(6.3, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.15], wspace=.4, left=.075, right=.985, top=.86, bottom=.3)
    ax = fig.add_subplot(gs[0])
    G, lab, at, x = [], [], [], 0
    for ds in ('seed', 'drv'):
        D = Data(ds)
        g = Gram(D.de(), D)
        o, _ = nested_ridge(g, D)
        q, _ = nested_ridge(g, D, 'rmse')
        for n, v, c in (('uncorrected', o['out'], BLUE), ('tuned by RMSE', q['out'], GREY), ('least squares', o['ls'], GREEN), ('variance matching', o['vm_n'], AMBER)):
            G.append((D.score(lambda a, b: a.std() / b.std(), v), c))
            lab.append(n)
            at.append(x)
            x += 1
        x += .7
        if ds == 'seed':
            keep = D, o
    strips(ax, G, at, log=True)
    ax.axhline(1, color=COL['muted'], ls='--', lw=.9)
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(at, lab, rotation=40, ha='right', rotation_mode='anchor', fontsize=6.6)
    for u, t in ((1.5, 'SEED-VIG'), (6.2, 'driving')):
        ax.text(u, 1.0, t, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=7.2)
    ax.set_ylabel('SD of output / SD of label', labelpad=1)
    ax.set_title('(a) Scale of the output', loc='left', pad=14)
    ax = fig.add_subplot(gs[1])
    x, T = 0, []
    for ds in ('seed', 'drv'):
        f = R[ds]['none']['level'] + R[ds]['none']['within']
        for n, l in (('none', 'uncorrected'), ('lam_rmse', 'tuned by RMSE'), ('ls', 'least squares'), ('vm_n', 'variance matching')):
            a, b = R[ds][n]['level'] / f, R[ds][n]['within'] / f
            ax.bar(x, a, .72, color='#7C8BA1', label='level' if x == 0 else None)
            ax.bar(x, b, .72, bottom=a, color='#C9D3E0', label='within session' if x == 0 else None, edgecolor='white', lw=.8)
            T.append((x, l))
            x += 1
        x += .7
    ax.axhline(1, color=COL['muted'], ls='--', lw=.9)
    ax.set_xticks([t[0] for t in T], [t[1] for t in T], rotation=40, ha='right', rotation_mode='anchor', fontsize=6.6)
    ax.set_ylim(0, 1.62)
    ax.legend(frameon=False, loc='upper left', ncol=1, handlelength=1, borderaxespad=0, fontsize=6.6, labelspacing=.25)
    ax.set_ylabel('squared error (uncorrected = 1)', labelpad=1)
    ax.grid(axis='x', visible=False)
    ax.set_title('(b) Parts of the error', loc='left', pad=14)
    ax = fig.add_subplot(gs[2])
    D, o = keep
    s, i = median_session(D, D.score(pearson, o['out']))
    t = D.t[i] * 8 / 60
    ax.axvspan(0, 38 * 8 / 60, color=COL['grid'], lw=0)
    ax.plot(t, D.y[i], color=INK, lw=.9, label='PERCLOS')
    ax.plot(t, o['out'][i], color=BLUE, lw=1.1, label='uncorrected')
    ax.plot(t, o['ls'][i], color=GREEN, lw=1.1, ls=(0, (4, 1.2)), label='least squares')
    ax.plot(t, o['vm_n'][i], color=AMBER, lw=1.1, label='variance matching')
    ax.set(xlim=(0, t.max()), ylim=(-.03, 1.03), xlabel='time in session (min)')
    ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.4, -.2), ncol=2, handlelength=1.6, columnspacing=1, fontsize=6.6, labelspacing=.25)
    ax.set_title('(c) Median subject', loc='left', pad=14)
    fig.savefig(FIG / 'jne_scale.pdf')
    print('scale: median subject', s)


FAMILY = {'VIGNet': 0, 'EmoCaps': 0, 'GRU': 0, 'MLP': 0, 'DG-DANN': 0, 'DResNet': 0, 'DANN-calib': 0, 'EEGNet': 1, 'ShallowConvNet': 1, 'EEG-Conformer': 1, 'InterpretableCNN': 1,
          'CBraMod FT': 2, 'LaBraM FT': 2, 'CBraMod frozen': 3, 'LaBraM frozen': 3}
SHOW = {'CBraMod FT': 'CBraMod, fine-tuned', 'LaBraM FT': 'LaBraM, fine-tuned', 'CBraMod frozen': 'CBraMod, frozen', 'LaBraM frozen': 'LaBraM, frozen'}


def models():
    R, W, C, V, L = load('models'), load('check_session_ridge'), load('check_conditions'), load('check_adversarial')['drv']['nets'], load('check_fast')['trained']
    rows = [('fixed index', None), ('tangent space', None), ('ridge, within-session loss', None)] + list(FAMILY.items())
    y, pos, last = 0, {}, None
    for n, f in rows:
        if last is not None and f != last:
            y += .6
        elif last is None and f == 0:
            y += .6
        w = 1 if n not in L['ws']['nets'] else 1.9 if n in C['average|ws|pooled'] else 1.5      # rows with four or three conditions in (c)
        pos[n] = y + (w - 1) / 2
        y, last = y + w, f
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 5.6), sharey=True)
    fig.subplots_adjust(left=.225, right=.99, top=.905, bottom=.17, wspace=.07)

    def mark(ax, q, p, c, m, ms, lw):
        sig, raw = q.get('p_holm', 1) < .05, q['p'] < .05
        ax.plot(q['ci'], [p, p], color=c, lw=lw, solid_capstyle='butt')
        ax.plot(q['diff'], p, m, ms=ms, color=c if sig else 'white', mec=c, mew=1.2, zorder=4)
        if sig or raw:
            ax.text(q['ci'][1] + .008, p, '**' if sig else '*', fontsize=8 if lw > 1.3 else 7, va='center_baseline', color=INK)
    for ax, ds, title in zip(axs, ('seed', 'drv', None), ('(a) SEED-VIG,\n     squared error', '(b) Driving dataset,\n     squared error', '(c) Driving dataset,\n     other conditions')):
        ax.axvline(0, color=COL['muted'], lw=1)
        if ds:
            Q = {'fixed index': R[ds]['index']['vs']['r'], 'tangent space': R[ds]['tangent']['vs']['r'], 'ridge, within-session loss': W[ds]['vs_reference']['r']} | {n: q['vs']['r'] for n, q in R[ds]['nets'].items()}
            for n, q in Q.items():
                mark(ax, q, pos[n], BLUE if n in FAMILY else COL['muted'], 'o', 5, 1.5)
        else:
            Q = [C['cleaned:ours|ws|pooled']['nets'], C['average|ws|pooled'], {n: q['vs']['r'] for n, q in L['ws']['nets'].items()}, {n: q['vs']['r'] for n, q in L['se']['nets'].items()}]
            Q[0] |= {n: V[n]['vs_ridge']['r'] for n in ('DG-DANN', 'DResNet', 'DANN-calib')}
            for S, c, m, ms, k in zip(Q, (BLUE, INK, AMBER, GREEN), 'o^Ds', (4.4, 4.4, 3.8, 3.8), range(4)):
                for n, q in S.items():
                    j = [n in T for T in Q]                          # rows with several conditions: evenly spaced around the row
                    mark(ax, q, pos[n] + .235 * (sum(j[:k]) - (sum(j) - 1) / 2), c, m, ms, 1.1)
                ax.plot([], [], m, ms=ms, color='white', mec=c, mew=1.2, label=('in (c): within-session loss', 'the same, mean over recordings and montages', 'within-session loss, filtered label', 'squared error, filtered label')[k])
            Q = Q[0]
        for n in pos:
            if n not in Q and n in FAMILY:
                ax.text(-.012, pos[n], 'not run', fontsize=6.4, color=COL['muted'], ha='right', va='center')
        ax.set(xlim=(-.215, .19), ylim=(y - .3, -.8), xlabel='difference in $r$', xticks=[-.2, -.1, 0, .1])
        ax.set_title(title, loc='left')
        ax.grid(axis='y', visible=False)
        ax.tick_params(axis='y', length=0)
    axs[0].set_yticks(list(pos.values()), [SHOW.get(n, n) for n in pos], fontsize=7.2)
    fig.legend(*axs[2].get_legend_handles_labels(), frameon=False, loc='lower right', bbox_to_anchor=(.995, .003), ncol=2, handletextpad=.1, columnspacing=1.6, fontsize=7.2)
    fig.savefig(FIG / 'jne_models.pdf')


def weights():
    import mne
    J = json.loads((RUNS / 'interpret.json').read_text())
    F = load('features')['seed']['final_model']
    bands = [r'$\theta$', r'$\alpha$', r'$\beta$', r'$\gamma$']
    order = ['T7', 'TP7', 'TP8', 'P2', 'POZ', 'PO4', 'OZ', 'O2']
    fig = plt.figure(figsize=(6.3, 3.9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1], hspace=.72, wspace=.3, left=.05, right=.9, top=.93, bottom=.02)
    k = [list(GREEDY8).index(c) for c in order]
    W = np.array(F['weights'])[k] * 1e3
    R8 = J['Ridge-8']
    A8 = np.array(R8['a_final'])[[list(R8['channels']).index(c) for c in order]]
    A8 = A8 / np.abs(A8).max()
    for j, (M, title, fmt) in enumerate(((W, '(a) Weights ($10^{-3}$ PERCLOS per SD)', '+.1f'), (A8, '(b) Activation pattern (relative)', '+.2f'))):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        lim = np.abs(M).max()
        ax.imshow(M.T, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
        ax.set_xticks(range(8), order, fontsize=6.4)
        ax.set_yticks(range(4), bands, fontsize=7.5)
        ax.grid(False)
        ax.axvline(2.5, color='white', lw=2.4)
        for x, lab in ((1, 'temporal'), (5, 'parieto-occipital')):
            ax.text(x, 4.5, lab, ha='center', va='center', fontsize=7, color=INK)
        for c in range(8):
            for b in range(4):
                ax.text(c, b, format(M[c, b], fmt).replace('-', '\u2212'), ha='center', va='center', fontsize=5.6, color='white' if abs(M[c, b]) > .6 * lim else INK)
        ax.set_title(title, loc='left')
    R17 = J['Ridge-17']
    A = np.array(R17['a_final'])
    A = A / np.abs(A).max()
    info = mne.create_info([{'PZ': 'Pz', 'POZ': 'POz', 'OZ': 'Oz'}.get(c, c) for c in R17['channels']], 200.0, 'eeg')
    info.set_montage(mne.channels.make_standard_montage('standard_1020'))
    big = np.array([c in GREEDY8 for c in R17['channels']])
    for b in range(4):
        ax = fig.add_subplot(gs[1, b])
        im, _ = mne.viz.plot_topomap(A[:, b], info, axes=ax, show=False, cmap='RdBu_r', vlim=(-1, 1), contours=0, mask=big, mask_params=dict(marker='o', markerfacecolor='k', markersize=3),
                                     sensors=True, sphere=(0, .02, 0, .11), extrapolate='local')
        ax.set_title(bands[b], fontsize=8)
    fig.text(.05, .42, '(c) Activation pattern, 17 electrodes', fontsize=8.5)
    cb = fig.colorbar(im, cax=fig.add_axes([.925, .06, .013, .29]))
    cb.ax.tick_params(labelsize=6)
    cb.set_label('relative', fontsize=6.6, labelpad=1)
    fig.savefig(FIG / 'jne_weights.pdf')


def alarm():
    from jne_alarm import controls, report, sessions, tally
    from vig.alarms import alarm_triggers, ema, true_events
    N = load('alarm')['ridge']
    D = Data('seed')
    raw = nested_ridge(D.de(), D)[0]['raw']
    S = sessions(D, lambda i: true_events(D.y[i], 'abs'))
    st = {int(k): (v[0], v[1], int(v[2])) for k, v in N['settings'].items()}
    tr = [alarm_triggers(raw[i], 'rel', *st[s])[0] for s, i, _ in S]
    T = tally(D, S, tr)[0]
    assert int(T[:, 1].sum()) == N['detected'] and int(T[:, 2].sum()) == N['false_alarms']
    C = controls(D, S, tr, 20261229, 200)[0]
    fig = plt.figure(figsize=(6.3, 4.5))
    top = fig.add_gridspec(1, 2, left=.085, right=.985, top=.95, bottom=.61, wspace=.27)
    bot = fig.add_gridspec(2, 2, left=.085, right=.985, top=.47, bottom=.085, hspace=.18, wspace=.16)
    ax = fig.add_subplot(top[0])
    t = np.array(N['taus']) / 60
    ax.fill_between(t, 0, 100 * np.array(N['shifted_q95']), color=COL['grid'], lw=0, label='shifted triggers, 95th percentile')
    ax.plot(t, 100 * np.array(N['shifted_mean']), color=GREY, lw=1.4, label='shifted triggers, mean')
    ax.plot(t, 100 * np.array(N['curve']), color=BLUE, lw=1.8, label='alarm')
    ax.set(xlim=(0, 10), ylim=(0, 100), xlabel='allowed time after the onset (min)', ylabel='episodes detected (%)')
    ax.legend(frameon=False, loc='upper left', handlelength=1.5, borderaxespad=.2)
    ax.set_title('(a) Detection against delay', loc='left')
    ax = fig.add_subplot(top[1])
    k = T[:, 0] > 0
    a, b = 100 * T[k, 1] / T[k, 0], 100 * C[k, 1] / C[k, 0]
    ax.plot([0, 100], [0, 100], color=COL['muted'], lw=.9, ls='--')
    ax.scatter(b, a, s=14 + 7 * T[k, 0], color=BLUE, alpha=.55, lw=0)
    ax.set(xlim=(-3, 103), ylim=(-5, 107), xlabel='detected by shifted triggers (%)', ylabel='detected by the alarm (%)')
    ax.set_title('(b) Per subject (area: number of episodes)', loc='left')
    rate, fh = T[:, 1] / np.maximum(T[:, 0], 1), T[:, 2] / T[:, 3]
    e = np.where(k)[0]
    e = e[np.argsort(rate[e] - .1 * fh[e], kind='stable')]
    typical, worst = int(D.S[e[len(e) // 2]]), int(D.S[np.argmax(fh)])
    for j, (u, what) in enumerate(((typical, 'median subject'), (worst, 'most false alarms per hour'))):
        s, i, ev = next(q for q in S if q[0] == u)
        al, lv, m = st[u]
        x, c = np.arange(len(i)) * 8 / 60, raw[i[:CAL]]
        z = (ema(raw[i], al) - c.mean()) / c.std()
        q = alarm_triggers(raw[i], 'rel', al, lv, m)[0]
        true = np.array([any(p - 8 <= w < r for p, r in ev) for w in q], bool)
        late = ~true & np.array([any(r <= w < r + 8 for p, r in ev) for w in q], bool)
        a1, a2 = fig.add_subplot(bot[0, j]), fig.add_subplot(bot[1, j])
        for v in (a1, a2):
            for p, r in ev:
                v.axvspan(x[p], x[r - 1], color='#fee2e2', lw=0)
            v.axvspan(0, 38 * 8 / 60, color=COL['grid'], lw=0)
            v.grid(axis='x', visible=False)
            v.set_xlim(0, x[-1])
        a1.plot(x, D.y[i], color=INK, lw=.9)
        a1.axhline(.7, color=COL['muted'], ls=':', lw=.9)
        a1.set(ylim=(-.03, 1.05), yticks=(0, .5, 1))
        a1.tick_params(labelbottom=False)
        a1.set_title(f"({'cd'[j]}) Subject {u}, {what}", loc='left')
        a2.plot(x, z, color=BLUE, lw=.9)
        a2.axhline(lv, color=BLUE, ls='--', lw=.9)
        hi = max(z.max(), lv) * 1.25
        a2.plot(x[q[true]], np.full(true.sum(), hi * .92), 'v', color='#1D4ED8', ms=5)
        a2.plot(x[q[late]], np.full(late.sum(), hi * .92), 'v', color='white', mec=COL['muted'], ms=4.5)
        a2.plot(x[q[~true & ~late]], np.full((~true & ~late).sum(), hi * .92), 'x', color=RED, ms=5, mew=1.4)
        a2.set(ylim=(min(z.min(), 0) - .5, hi), xlabel='time in session (min)')
        if j == 0:
            a1.set_ylabel('PERCLOS')
            a2.set_ylabel('output (cal. SD)')
        print('alarm:', u, what, st[u], T[list(D.S).index(u)])
    fig.savefig(FIG / 'jne_alarm.pdf')


def curves():
    R = load('curves')
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.5))
    fig.subplots_adjust(left=.1, right=.985, top=.9, bottom=.3, wspace=.28)
    C = {'ridge': (BLUE, '-', 'o'), 'index': (GREY, '-', 's'), 'EEG-Conformer': (AMBER, '--', '^'), 'CBraMod frozen': (GREEN, '--', 'D')}
    for ax, ds, t in zip(axs, ('seed', 'drv'), ('SEED-VIG', 'driving dataset')):
        for n, q in R[ds]['curve'].items():
            c, ls, mk = C[n]
            ax.plot([int(k) for k in q], list(q.values()), color=c, ls=ls, marker=mk, ms=4, lw=1.4, label=SHOW.get(n, {'index': 'fixed index'}.get(n, n)))
        ax.set(title=t, xlabel='training subjects', xticks=[int(k) for k in q])
    axs[0].set_ylabel('$r$ in real time')
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc='lower center', ncol=4, handlelength=2)
    fig.savefig(FIG / 'jne_curves.pdf')


def calibration():
    """state during the calibration against the alarm"""
    R = load('check_calibration_state')
    c, e, d, f = (np.array(R[k], float) for k in ('calibration', 'episodes', 'detected', 'fa_h'))
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.3))
    fig.subplots_adjust(left=.1, right=.985, top=.9, bottom=.19, wspace=.3)
    k = e > 0
    r, x = 100 * d[k] / e[k], c[k].copy()
    for v in np.unique(r):                                           # coinciding points side by side
        i = np.where(r == v)[0][np.argsort(x[r == v])]
        for a, b in zip(i, i[1:]):
            x[b] = max(x[b], x[a] + .012)
    axs[0].scatter(x, r, s=14 + 14 * e[k], color=BLUE, alpha=.55, lw=0, zorder=3, clip_on=False)
    axs[0].set(ylabel='episodes found (%)', ylim=(-6, 106), yticks=[0, 25, 50, 75, 100])
    axs[1].scatter(c, f, s=22, color=BLUE, alpha=.6, lw=0, zorder=3, clip_on=False)
    axs[1].set(ylabel='false alarms per hour', ylim=(-.3, 5.3))
    for ax, t in zip(axs, ('(a) Detection', '(b) False alarms')):
        ax.axvline(.35, color=COL['muted'], ls='--', lw=1)
        ax.set(xlim=(0, .8), xlabel='mean PERCLOS during the calibration')
        ax.set_title(t, loc='left')
    fig.savefig(FIG / 'jne_calibration.pdf')


if __name__ == '__main__':
    for part in sys.argv[1:] or ('trend', 'scale', 'models', 'weights', 'alarm', 'curves', 'calibration'):
        globals()[part]()
        plt.close('all')
        print(part, 'drawn', flush=True)
