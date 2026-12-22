"""CPU vs GPU scaling figure from gpu_scaling.sh output.
usage: python plot_gpu.py gpu_results/gpu_scaling.jsonl out.png [out.pdf]

One panel per problem: Krylov solve time (t_ksp, assembly excluded) against the number of unknowns, log-log, plus a
dashed O(N) guide.  Variants are identified by device / velocity_pc / np."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper'))
import figstyle as fs  # noqa: E402
from figstyle import plt  # noqa: E402

src, outs = sys.argv[1], sys.argv[2:]
rows = [json.loads(l) for l in open(src) if l.startswith('{')]
# GPU runs repeated with CPU assembly only differ in t_assemble: not in this figure
rows = [r for r in rows if r.get('device', 'cpu') == 'cpu' or r.get('assembly', 'auto') != 'host']
TITLES = {'iso': 'Isoviscous', 'tdep': r'T-dependent ($\mathbf{10^4}$)', 'solcx': r'SolCx ($\mathbf{10^6}$ jump)'}
cases = [c for c in TITLES if any(r['case'] == c for r in rows)]


def variant(r):
    if r.get('device', 'cpu') == 'cpu':
        return f"CPU, {r['np']} core{'s' if r['np'] > 1 else ''}, geometric multigrid"
    return f"GPU, {'geometric' if r['velocity_pc'] == 'gmg' else 'algebraic'} multigrid"


names = sorted({variant(r) for r in rows}, key=lambda v: (not v.startswith('CPU, 1 '), v))
# colour, marker, line style, filled: fixed per slot (1 core, more cores, GPU algebraic, GPU geometric)
LOOK = [(fs.INK2, 'o', '-', True), (fs.INK2, 's', (0, (3, 1.5)), False),
        (fs.SKY, '^', '-', True), (fs.BLUE, 'D', '-', True)]
fs.apply()
fig, axes = plt.subplots(1, len(cases), figsize=(183 * fs.MM, 72 * fs.MM), sharey=True, squeeze=False)
fig.subplots_adjust(left=0.07, right=0.985, top=0.8, bottom=0.15, wspace=0.12)
for ax, case, letter in zip(axes[0], cases, 'abc'):
    ax.set_xscale('log')
    ax.set_yscale('log')
    for i, v in enumerate(names):
        pts = sorted((r['ndof'], r['t_ksp']) for r in rows if r['case'] == case and variant(r) == v)
        if pts:
            c, mk, ls, filled = LOOK[i % 4]
            fs.line(ax, *np.array(pts).T, c, mk, v, ls=ls, filled=filled)
    xs = np.array(sorted({r['ndof'] for r in rows if r['case'] == case}), float)
    if len(xs):
        base = min(r['t_ksp'] for r in rows if r['case'] == case and r['ndof'] == xs[0])
        ax.plot(xs, base * xs / xs[0], label='Time proportional to unknowns', **fs.IDEAL)
    ax.margins(0.06)
    ax.set_xlabel('Unknowns')
    fs.panel(ax, letter, TITLES[case], dx=-26 if letter == 'a' else -10)
fs.plain_ticks(axes[0][0].yaxis, [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50])
for ax in axes[0]:
    ax.xaxis.set_minor_locator(fs.NullLocator())
axes[0][0].set_ylabel('Stokes solve time (s)')
h, lab = axes[0][0].get_legend_handles_labels()
fig.legend(h, lab, loc='upper center', ncol=3, bbox_to_anchor=(0.52, 1.0), columnspacing=2)
fs.save(fig, outs)
