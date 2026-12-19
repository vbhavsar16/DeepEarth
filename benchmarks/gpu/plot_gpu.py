"""CPU vs GPU scaling figure from gpu_scaling.sh output.
usage: python plot_gpu.py gpu_results/gpu_scaling.jsonl out.png [out.pdf]

One panel per problem: Krylov solve time (t_ksp, assembly excluded) against the number of unknowns, log-log, plus a
dashed O(N) guide.  Variants are identified by device / velocity_pc / np."""
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

src, outs = sys.argv[1], sys.argv[2:]
rows = [json.loads(l) for l in open(src) if l.startswith('{')]
# GPU runs repeated with CPU assembly only differ in t_assemble: not in this figure
rows = [r for r in rows if r.get('device', 'cpu') == 'cpu' or r.get('assembly', 'auto') != 'host']
TITLES = {'iso': 'Isoviscous', 'tdep': r'T-dependent ($10^4$)', 'solcx': r'SolCx ($10^6$ jump)'}
cases = [c for c in TITLES if any(r['case'] == c for r in rows)]


def variant(r):
    if r.get('device', 'cpu') == 'cpu':
        return f"CPU, {r['np']} core{'s' if r['np'] > 1 else ''} (GMG)"
    return f"GPU ({r['device']}), {r['velocity_pc'].upper()}"


names = sorted({variant(r) for r in rows}, key=lambda v: (not v.startswith('CPU, 1 '), v))
# fixed categorical order (validated palette slots 1-4), entity-stable across panels
PAL = ['#2a78d6', '#e0732b', '#1a9e77', '#8a5cc7']
MK = ['o', 's', '^', 'D']
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})  # TrueType fonts: journals reject Type 3
fig, axes = plt.subplots(1, len(cases), figsize=(7.2, 2.5), dpi=300, sharey=True, squeeze=False)
for ax, case in zip(axes[0], cases):
    for i, v in enumerate(names):
        pts = sorted((r['ndof'], r['t_ksp']) for r in rows if r['case'] == case and variant(r) == v)
        if pts:
            x, y = np.array(pts).T
            ax.plot(x, y, color=PAL[i % 4], marker=MK[i % 4], lw=1.5, ms=4.5, mec='white', mew=0.8,
                    label=v)
    xs = np.array(sorted({r['ndof'] for r in rows if r['case'] == case}), float)
    if len(xs):
        base = min(r['t_ksp'] for r in rows if r['case'] == case and r['ndof'] == xs[0])
        ax.plot(xs, base * xs / xs[0], color='#9a9a9a', ls='--', lw=0.8, label='O(N)')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_title(TITLES[case], fontsize=8.5)
    ax.set_xlabel('unknowns')
    ax.grid(True, which='major', color='#e6e6e6', lw=0.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0][0].set_ylabel('Stokes solve time (s)')
axes[0][-1].legend(frameon=False, fontsize=6.5, loc='upper left')
fig.tight_layout()
for o in outs:
    fig.savefig(o)
