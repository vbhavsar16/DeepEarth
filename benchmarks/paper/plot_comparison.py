"""Code-comparison figure for the paper (double column, 183 mm wide).

usage: python plot_comparison.py results_dir out.(pdf|png) [more outputs]

a-d  time to accuracy on 1 core, one panel per problem (lower right is better)
e-f  strong scaling at 592k unknowns (deepearth n=256, ASPECT r=8) and CitcomCU L7
g    DeepEarth's speed-up over ASPECT at equal accuracy, per problem

Colour = code (fixed order: DeepEarth blue, ASPECT orange, CitcomCU aqua; validated
for colour-vision deficiency), line style/marker = variant, so identity never
rests on colour alone.  Text is in text inks, never in series colours."""
import json, re, sys
import builtins
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

R, OUTS = sys.argv[1], sys.argv[2:]
builtins.DEEPEARTH_RESULTS = R
import make_tables as mt          # parsers, Pareto front, time_to

INK, INK2, GRID, AXIS = '#191919', '#5c5c5c', '#ececec', '#8a8a8a'
DEEPEARTH, ASP, CIT = '#257de0', '#f47230', '#00b894'
MM = 1 / 25.4
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 6.5, 'axes.labelsize': 6.5, 'axes.titlesize': 6.5, 'xtick.labelsize': 6,
    'ytick.labelsize': 6, 'legend.fontsize': 6, 'axes.linewidth': 0.5, 'axes.edgecolor': AXIS,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.35,
    'ytick.minor.width': 0.35, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.labelcolor': INK, 'text.color': INK, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none', 'lines.solid_capstyle': 'round'})

# variant -> (label, colour, linestyle, marker, filled)
SERIES = {
    'deepearth P2': ('DeepEarth P2–P1', DEEPEARTH, '-', 'o', True),
    'deepearth Q2': ('DeepEarth Q2–Q1', DEEPEARTH, (0, (3, 1.5)), 's', False),
    'ASPECT': ('ASPECT 3.0', ASP, '-', '^', True),
    'CitcomCU': ('CitcomCU (3D, y-invariant)', CIT, '-', 'D', True),
}


def style(ax):
    ax.grid(True, which='major', color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def line(ax, x, y, key, **kw):
    lab, col, ls, mk, filled = SERIES[key]
    ax.plot(x, y, color=col, ls=ls, lw=1.1, marker=mk, ms=3.4, mew=0.7,
            mfc=col if filled else 'white', mec='white' if filled else col, label=lab, **kw)


def panel_letter(ax, s):
    ax.annotate(s, xy=(0, 1), xycoords='axes fraction', xytext=(-26, 7), textcoords='offset points',
                fontsize=8, fontweight='bold', va='bottom', ha='left')


rows = mt.rows
fig = plt.figure(figsize=(183 * MM, 118 * MM))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=0.55, wspace=0.42,
                      left=0.065, right=0.985, top=0.9, bottom=0.11)
top = [fig.add_subplot(gs[0, i]) for i in range(4)]
TITLE = {'iso': 'Isoviscous', 'tdep': 'T-dependent ($10^4$)', 'sdepv': 'Power law ($n=3$)',
         'solcx': 'SolCx ($10^6$ jump)'}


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
    ax.set_title(TITLE[case], loc='left', fontsize=6.5, fontweight='bold', pad=4)
    ax.set_xlabel('Relative $L_2$ velocity error')
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    style(ax)
    panel_letter(ax, letter)
top[0].set_ylabel('Stokes solve time, 1 core (s)')
h, l = top[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.52, 1.0),
           handlelength=2.6, columnspacing=1.8)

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
    ax.plot(cores, base / cores, color=AXIS, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    ax.text(2.9, base / 2.9 * 0.84, 'ideal', color=INK2, fontsize=5.5, ha='right', va='top')
    ax.set_xscale('log', base=2); ax.set_yscale('log')
    ax.set_xticks(cores); ax.set_xticklabels(['1', '2', '4'])
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([2, 5, 10, 20, 50, 100, 200]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('Cores')
    ax.set_title(f"{TITLE[case].split(' (')[0]}, 592k unknowns", loc='left', fontsize=6.5, fontweight='bold', pad=4)
    style(ax)
    panel_letter(ax, letter)
    if letter == 'e':
        ax.set_ylabel('Stokes solve time (s)')

# ---- speed-up over ASPECT at equal accuracy (g)
ax = fig.add_subplot(gs[1, 2:])
targets = np.logspace(-2, -8, 25)
MK = {'iso': 'o', 'tdep': 's', 'sdepv': 'D', 'solcx': '^'}
NAME = {'iso': 'isoviscous', 'tdep': 'T-dependent', 'sdepv': 'power law', 'solcx': 'SolCx'}
GREYS = {'iso': DEEPEARTH, 'tdep': '#1b64be', 'sdepv': '#0e3d7e', 'solcx': '#519ced'}   # one-hue ramp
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
        ax.plot(targets[ok], best[ok], color=GREYS[case], lw=1.1, marker=MK[case], ms=3, mew=0.6,
                mec='white', label=NAME[case])
        i = np.nonzero(ok)[0][-1]
        # label at the end of each line, moved clear of the other lines
        dx, dy, ha = {'solcx': (0.8, 1.12, 'left'), 'tdep': (1.25, 1.17, 'left'),
                      'sdepv': (2.2, 1.45, 'left')}.get(case, (0.8, 1.0, 'left'))
        ax.text(targets[i] * dx, best[i] * dy, NAME[case], fontsize=5.5, color=INK, va='center', ha=ha)
ax.axhline(1, color=AXIS, lw=0.6, ls=(0, (3, 2)), zorder=0)
ax.text(2e-9, 0.95, 'parity', fontsize=5.5, color=INK2, va='top', ha='right')
ax.set_xscale('log'); ax.set_yscale('log'); ax.invert_xaxis()
ax.set_xlim(1.2e-2, 1.5e-9)
ax.set_xlabel('Target relative $L_2$ velocity error')
ax.set_ylabel('Speed-up over ASPECT (1 core)')
ax.set_title('Speed-up at equal accuracy (best DeepEarth element)', loc='left', fontsize=6.5,
             fontweight='bold', pad=4)
ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 1, 2, 3, 5, 8]))
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}×'))
ax.yaxis.set_minor_formatter(NullFormatter())
style(ax)
panel_letter(ax, 'g')
for o in OUTS:
    fig.savefig(o, dpi=600 if o.endswith('.png') else None)
