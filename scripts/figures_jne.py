"""Two figures of the JNE version: alarms_jne.pdf (trade-off of all alarms; a typical subject and the one with the most false alarms) and
alarm_delay.pdf (detection against the allowed delay, from `error_and_controls.py alarm`).

  python scripts/figures_jne.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matplotlib.lines import Line2D                                                                          # noqa: E402
from vig.alarms import FA_BUDGET, alarm_triggers, ema, true_events                                           # noqa: E402
from vig.constants import CALIB_WINDOWS                                                                      # noqa: E402
from vig.p8 import _alarm_inputs                                                                             # noqa: E402
from vig.paper import ALM_KEY, COL, FIG, _style                                                              # noqa: E402

RUNS, OUT = ROOT / 'runs' / '2026-11-23', ROOT / 'runs' / '2026-12-28'
plt = _style()


def alarms():
    summ, op, fr = (pd.read_csv(RUNS / f'alarm_{f}.csv') for f in ('summary', 'operating_points', 'pareto'))
    fig = plt.figure(figsize=(5.8, 6.1))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.35, 0.36, 0.72, 0.95], hspace=0.42, wspace=0.16)
    lead = {'Ridge-8, relative': ('#1D4ED8', '-', 'Ridge-8, rel.'), 'Ridge-8, absolute': ('#4B5563', '--', 'Ridge-8, abs.'),
            'Time on task (no EEG)': ('#DC2626', '-', 'Time on task (no EEG)')}
    H = {}
    for j, (kind, title) in enumerate((('abs', '(a) Events: PERCLOS $\\geq$ 0.70'), ('rel', '(b) Events: baseline + 0.30'))):
        ax = fig.add_subplot(gs[0, j])
        for name in ALM_KEY:
            q = fr[(fr.events == kind) & (fr.system == name)].sort_values('fa_h')
            if q.empty:
                continue
            if name in lead:
                c, ls, lab = lead[name]
                H.setdefault(lab, ax.step(q.fa_h, q.det_rate, where='post', color=c, ls=ls, lw=1.8, zorder=3)[0])
                s = summ[(summ.events == kind) & (summ.system == name)].iloc[0]
                ax.plot(s.fa_h, s.det_rate, 'o', ms=6.5, color=c, mec='white', mew=1.0, zorder=5)
            else:
                H.setdefault('Other EEG models (5 deep, Ridge-8 + VM)', ax.step(q.fa_h, q.det_rate, where='post', color='#B8BEC8', lw=0.8, zorder=2)[0])
        ax.axvline(FA_BUDGET, color=COL['muted'], ls=':', lw=0.8, zorder=1)
        ax.set(xlim=(0, 6), ylim=(0, 1.02), xlabel='false alarms / h')
        ax.set_title(title, fontsize=8, loc='left')
        ax.set_ylabel('detection rate') if j == 0 else ax.tick_params(labelleft=False)
    lab = [k for k in ('Ridge-8, rel.', 'Ridge-8, abs.', 'Time on task (no EEG)', 'Other EEG models (5 deep, Ridge-8 + VM)') if k in H]
    hl = [H[k] for k in lab] + [Line2D([], [], color='#6B7280', lw=0.8), Line2D([], [], ls='none', marker='o', ms=6.5, color='#6B7280', mec='white', mew=1.0)]
    lax = fig.add_subplot(gs[1, :])
    lax.axis('off')
    lax.legend(hl, lab + ['line: one setting for all subjects, best in hindsight', 'dot: setting chosen on the other subjects (reported)'], frameon=False,
               fontsize=6.5, loc='center', ncol=2, borderaxespad=0, handlelength=2.4, columnspacing=1.5)
    o = op[(op.events == 'abs') & (op.system == 'Ridge-8, relative') & (op.n_ev > 0)].copy()
    o['score'] = o.det_rate - 0.1 * o.fa_h
    typical, worst = int(o.sort_values('score').iloc[len(o) // 2].subject), int(o.sort_values('fa_h').iloc[-1].subject)   # rules, not a choice by eye
    _, S = _alarm_inputs(RUNS, ['Ridge-8'])
    for j, (subj, what) in enumerate(((typical, 'median subject'), (worst, 'most false alarms'))):
        r = o[o.subject == subj].iloc[0]
        s = next(x for x in S if x['subject'] == subj)
        tm, raw, y = np.arange(len(s['y'])) * 8 / 60, s['raw']['Ridge-8'], s['y']
        c = raw[:CALIB_WINDOWS]
        z = (ema(raw, r.alpha) - c.mean()) / (c.std() + 1e-12)
        trig, _ = alarm_triggers(raw, 'rel', r.alpha, r.level, int(r.m))
        ev = true_events(y, 'abs')
        true = np.array([any(a - 8 <= t < b for a, b in ev) for t in trig], bool)
        late = ~true & np.array([any(b <= t < b + 8 for a, b in ev) for t in trig], bool)           # within 64 s after an episode: not scored
        false = ~true & ~late
        a1 = fig.add_subplot(gs[2, j])
        a2 = fig.add_subplot(gs[3, j], sharex=a1)
        for ax in (a1, a2):
            for a, b in ev:
                ax.axvspan(tm[a], tm[b - 1], color='#fee2e2', lw=0)
            ax.axvspan(0, CALIB_WINDOWS * 8 / 60, color=COL['grid'], lw=0)
            ax.grid(axis='x', visible=False)
        a1.plot(tm, y, color=COL['ink'], lw=0.9)
        a1.axhline(0.70, color=COL['muted'], ls=':', lw=0.8)
        a1.set(ylim=(-0.03, 1.05), yticks=(0, 0.5, 1))
        a1.tick_params(labelbottom=False)
        a1.set_title(f"({'cd'[j]}) Subject {subj}, {what}\n" + f'($\\alpha_a$ = {r.alpha:g}, k = {r.level:g}, m = {int(r.m)})', loc='left', fontsize=7.6)
        a2.plot(tm, z, color=COL['rt'], lw=0.9)
        a2.axhline(r.level, color=COL['rt'], ls='--', lw=0.8)
        top = max(z.max(), r.level) * 1.22
        a2.plot(tm[trig[true]], np.full(true.sum(), top * 0.93), 'v', color='#1D4ED8', ms=5.5)
        a2.plot(tm[trig[late]], np.full(late.sum(), top * 0.93), 'v', color='white', mec='#6B7280', ms=5)
        a2.plot(tm[trig[false]], np.full(false.sum(), top * 0.93), 'x', color='#DC2626', ms=5, mew=1.4)
        a2.set(ylim=(min(z.min(), 0) - 0.5, top), xlabel='time in session (min)', xlim=(0, tm[-1]))
        if j == 0:
            a1.set_ylabel('PERCLOS')
            a2.set_ylabel('output\n(calib. SD)')
        print(subj, what, 'episodes', len(ev), 'detected', int(r.det), 'false alarms', int(r.fa), 'triggers', len(trig), 'marked false', int(false.sum()))
    fig.legend([Line2D([], [], ls='none', marker='v', ms=5.5, color='#1D4ED8'), Line2D([], [], ls='none', marker='v', ms=5, color='white', mec='#6B7280'),
                Line2D([], [], ls='none', marker='x', ms=5, mew=1.4, color='#DC2626'),
                Line2D([], [], color=COL['rt'], ls='--', lw=0.8)], ['trigger in an episode', 'just after it (not scored)', 'false alarm', 'threshold'],
               frameon=False, fontsize=6.5, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.965, bottom=0.105)
    fig.savefig(FIG / 'alarms_jne.pdf')
    plt.close(fig)


def delay():
    R = json.loads((OUT / 'ec_alarm.json').read_text())
    t = np.array(R['tau'])
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    d, n = R['deployed'], R['nested']
    ax.fill_between(t, 0, d['circ_q95'], step='post', color='#E5E7EB', lw=0)
    ax.step(t, d['circ_curve'], where='post', color='#6B7280', lw=1.4)
    ax.step(t, n['curve'], where='post', color=COL['amber'], lw=1.4, ls='--')
    ax.step(t, d['curve'], where='post', color='#1D4ED8', lw=1.8)
    ax.text(200, 0.665, 'deployed rule', fontsize=7, color=COL['ink'])
    ax.annotate('fully nested', (118, 0.36), xytext=(195, 0.43), fontsize=7, color=COL['ink'], arrowprops=dict(arrowstyle='-', lw=0.6, color=COL['muted']))
    ax.text(605, d['circ_curve'][-1] - 0.055, 'shifted surrogate, mean', fontsize=7, color=COL['ink'], ha='right')
    ax.text(605, d['circ_q95'][-1] + 0.02, '95% of the surrogates lie below', fontsize=7, color=COL['ink'], ha='right')
    ax.set(xlim=(0, 610), ylim=(0, 0.75), xlabel='allowed delay after the onset (s)', ylabel='share of the 55 episodes')
    ax.set_xticks(range(0, 601, 60))
    fig.tight_layout()
    fig.savefig(FIG / 'alarm_delay.pdf')
    plt.close(fig)


if __name__ == '__main__':
    alarms()
    delay()
