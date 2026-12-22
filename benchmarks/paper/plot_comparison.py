"""Code-comparison figure for the paper (double column, 183 mm wide).

usage: python plot_comparison.py results_dir out.(pdf|png) [more outputs]

a-d  time to accuracy on 1 core, one panel per problem (lower right is better)
e-f  strong scaling at 592k unknowns (deepearth n=256, ASPECT r=8) and CitcomCU L7
g    DeepEarth's speed-up over ASPECT at equal accuracy, per problem

Colour = code (fixed order: DeepEarth blue, ASPECT orange, CitcomCU green; validated
for colour-vision deficiency), line style/marker = variant, so identity never
rests on colour alone.  Text is in text inks, never in series colours."""
import builtins
import json
import re
import sys

import numpy as np
from matplotlib.ticker import FixedLocator, LogLocator, NullLocator

import figstyle as fs
from figstyle import plt

R, OUTS = sys.argv[1], sys.argv[2:]
builtins.DEEPEARTH_RESULTS = R
import make_tables as mt          # parsers, Pareto front, time_to

MM = fs.MM
fs.apply()

# variant -> (label, colour, linestyle, marker, filled)
SERIES = {
    'deepearth P2': ('DeepEarth P2–P1', fs.BLUE, '-', 'o', True),
    'deepearth Q2': ('DeepEarth Q2–Q1', fs.BLUE, (0, (3, 1.5)), 's', False),
    'ASPECT': ('ASPECT 3.0', fs.ORANGE, '-', '^', True),
    'CitcomCU': ('CitcomCU (3D, y-invariant)', fs.GREEN, '-', 'D', True),
}


def line(ax, x, y, key):
    label, color, ls, marker, filled = SERIES[key]
    fs.line(ax, x, y, color, marker, label, ls=ls, filled=filled)


rows = mt.rows
fig = plt.figure(figsize=(183 * MM, 128 * MM))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=0.5, wspace=0.42,
                      left=0.075, right=0.985, top=0.885, bottom=0.085)
top = [fig.add_subplot(gs[0, i]) for i in range(4)]
TITLE = {'iso': 'Isoviscous', 'tdep': r'T-dependent ($\mathbf{10^4}$)',
         'sdepv': r'Power law ($n$ = 3)', 'solcx': r'SolCx ($\mathbf{10^6}$ jump)'}


def variant_pts(case, key, every_nltol=False):
    if key == 'CitcomCU':
        sel = [r for r in rows if r['case'] == case and r['code'] == 'CitcomCU']
    elif key == 'ASPECT':
        sel = [r for r in rows if r['case'] == case and r['code'] == 'ASPECT']
        if case == 'sdepv' and not every_nltol:   # one curve: the tolerance that converges furthest
            sel = [r for r in sel if 'nltol=1e-5' in r['variant']]
    elif case == 'sdepv':
        sel = [r for r in rows if r['case'] == case and r['variant'] == 'deepearth newton rtol=1e-08'] \
            if key == 'deepearth P2' else []
    else:
        sel = [r for r in rows if r['case'] == case and r['variant'] == key]
    if case in ('tdep', 'sdepv'):
        floor = 2e-7 if case == 'tdep' else 1e-6        # reference not converged below
        sel = [r for r in sel if r['err'] > floor]
    return sorted(sel, key=lambda r: r['t'])


for ax, case, letter in zip(top, ['iso', 'tdep', 'sdepv', 'solcx'], 'abcd'):
    for key in SERIES:
        pts = variant_pts(case, key)
        if pts:
            line(ax, [r['err'] for r in pts], [r['t'] for r in pts], key)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.invert_xaxis()
    ax.set_xlabel('Relative $L_2$ velocity error')
    ax.xaxis.set_major_locator(FixedLocator(10.0 ** np.arange(-2, -10, -1 if case == 'sdepv' else -2)))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    fs.panel(ax, letter, TITLE[case])
top[0].set_ylabel('Stokes solve time, 1 core (s)')
# ---- strong scaling (e, f)
par = [json.loads(x) for x in open(f'{R}/deepearth_parallel.jsonl')]


def parse(fname, pat):
    out = []
    try:
        txt = re.sub(r'\n(rel L2 err)', r' \1', open(f'{R}/{fname}').read())
    except FileNotFoundError:
        return out
    for ln in txt.split('\n'):
        m = re.search(pat, ln)
        if m:
            out.append(m.groupdict())
    return out


AS = parse('aspect.txt', r'^aspect (?P<case>\w+) r=(?P<r>\d+) np=(?P<np>\d+) .*stokes=(?P<t>[\d.e+-]+)s') + \
    parse('aspect_parallel.txt', r'^aspect (?P<case>\w+) r=(?P<r>\d+) np=(?P<np>\d+) .*stokes=(?P<t>[\d.e+-]+)s')
CC = parse('citcom.txt', r'^citcomcu (?P<case>\w+) L=(?P<L>\d+) .*np=(?P<np>\d+) .*solve=(?P<t>[\d.e+-]+)s') + \
    parse('citcom_parallel.txt', r'^citcomcu (?P<case>\w+) L=(?P<L>\d+) .*np=(?P<np>\d+) .*solve=(?P<t>[\d.e+-]+)s')
for ax, case, letter in ((fig.add_subplot(gs[1, 0]), 'iso', 'e'), (fig.add_subplot(gs[1, 1]), 'solcx', 'f')):
    cores = np.array([1, 2, 4])
    for key in ('deepearth P2', 'deepearth Q2'):
        el = key[-2:].lower()
        d = {r['np']: r['t_solve'] for r in par if r['case'] == case and r['n'] == 256
             and r.get('element', 'p2') == el}
        if d:
            c = sorted(d)
            line(ax, c, [d[k] for k in c], key)
    d = {int(a['np']): float(a['t']) for a in AS if a['case'] == case and a['r'] == '8'}
    c = sorted(d)
    line(ax, c, [d[k] for k in c], 'ASPECT')
    cname = 'isoviscous' if case == 'iso' else case
    d = {int(a['np']): float(a['t']) for a in CC if a['case'] == cname and a['L'] == '7'}
    c = sorted(d)
    if c:
        line(ax, c, [d[k] for k in c], 'CitcomCU')
    base = min(r['t_solve'] for r in par if r['case'] == case and r['n'] == 256 and r['np'] == 1)
    ax.plot(cores, base / cores, label='Ideal scaling', **fs.IDEAL)
    ax.set_xscale('log', base=2); ax.set_yscale('log')
    fs.plain_ticks(ax.xaxis, cores)
    fs.plain_ticks(ax.yaxis, [2, 5, 10, 20, 50, 100, 200])
    ax.set_ylim(*{'iso': (1.3, 110), 'solcx': (1.5, 280)}[case])
    ax.set_xlabel('Cores')
    fs.panel(ax, letter, {'iso': 'Isoviscous scaling', 'solcx': 'SolCx scaling'}[case])
    if letter == 'e':
        ax.set_ylabel('Stokes solve time (s)')

# ---- speed-up over ASPECT at equal accuracy (g)
ax = fig.add_subplot(gs[1, 2:])
targets = np.logspace(-2, -8, 25)
# colour, marker, line style, filled: problems are not codes, so only blue is reused
LOOK = {'iso': ('Isoviscous', fs.BLUE, 'o', '-', True),
        'tdep': ('T-dependent', '#b07800', 's', (0, (3, 1.5)), False),
        'sdepv': ('Power law', fs.NAVY, 'D', '-', True),
        'solcx': ('SolCx', '#b8336a', '^', '-', True)}
for case in ('iso', 'tdep', 'sdepv', 'solcx'):
    best = []
    # ASPECT at whichever nonlinear tolerance is fastest for each target
    a_pts = [(r['t'], r['err']) for r in variant_pts(case, 'ASPECT', every_nltol=True)]
    s_pts = [(r['t'], r['err']) for k in ('deepearth P2', 'deepearth Q2') for r in variant_pts(case, k)]
    for tg in targets:
        ts, ta = mt.time_to(s_pts, tg), mt.time_to(a_pts, tg)
        best.append(ta / ts if ts and ta else np.nan)
    best = np.array(best)
    ok = ~np.isnan(best)
    if ok.any():
        label, color, marker, ls, filled = LOOK[case]
        fs.line(ax, targets[ok], best[ok], color, marker, label, ls=ls, filled=filled)
ax.axhline(1, color=fs.INK2, lw=0.9, ls=(0, (5, 2)), zorder=1, label='Equal speed')
ax.set_xscale('log'); ax.set_yscale('log'); ax.invert_xaxis()
ax.set_xlim(1.4e-2, 1.1e-8)
ax.set_ylim(0.7, 11)
ax.set_xlabel('Target relative $L_2$ velocity error')
ax.set_ylabel('Speed-up over ASPECT (1 core)')
ax.xaxis.set_major_locator(LogLocator(base=10, numticks=8))
ax.xaxis.set_minor_locator(NullLocator())
fs.plain_ticks(ax.yaxis, [1, 2, 3, 5, 8], '×')
fs.panel(ax, 'g', 'Speed-up at equal accuracy (best DeepEarth element)')
ax.legend(loc='upper right', ncol=2, columnspacing=1.5)

h, lab = fig.axes[4].get_legend_handles_labels()       # panel e has every code and the ideal line
fig.legend(h, lab, loc='upper center', ncol=5, bbox_to_anchor=(0.52, 1.0), columnspacing=1.8)
fs.save(fig, OUTS)
