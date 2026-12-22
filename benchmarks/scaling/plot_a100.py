"""Tables and figure of the Dec 22 2026 A100-node scaling runs.

usage: python benchmarks/scaling/plot_a100.py [results/gpu/a100_node_2026-12-22] [out.pdf ...]

Reads the JSON lines that benchmarks/scaling/rental/run_all.sh wrote (first full run
and the two reruns after the distributed-mesh fix), writes summary.csv next to them,
prints Markdown tables, and draws four panels:
  (a) 2D CPU strong scaling, 9.4M unknowns;   (b) 2D CPU weak scaling, 592k unknowns/core;
  (c) 2D GPU strong scaling, 9.4M and 37.8M unknowns, with 64 CPU cores for reference;
  (d) 3D CPU strong (2.9M unknowns) and weak (369k unknowns/core) scaling, 1000x jump.
2D: "first solve" includes the mesh, assembly and all solver setup; "second solve" reuses
the setup with new viscosity values, as a Picard/Newton/time step does. 3D: best of two
complete solves, setup included (the 3D driver has no second-solve timing yet).
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else 'results/gpu/a100_node_2026-12-22'
OUTS = sys.argv[2:] or ['docs/figures/scaling_a100.pdf', 'docs/figures/scaling_a100.png']


def rows(path):
    with open(os.path.join(D, path)) as f:
        return [json.loads(l) for l in f if l.startswith('{')]


cpu2d = [r for r in rows('rerun_8x40gb/cpu/scaling.jsonl') if r.get('case') == 'iso']
strong2d = sorted({r['np']: r for r in cpu2d if r['n'] == 1024}.values(), key=lambda r: r['np'])
weak2d = sorted([r for r in cpu2d if r['n'] == 256 * int(round(r['np'] ** 0.5))], key=lambda r: r['np'])
weak2d = sorted({r['np']: r for r in weak2d}.values(), key=lambda r: r['np'])
gpu8 = rows('rerun_8x40gb/mgpu.jsonl')
gpu80 = rows('rerun_2x80gb/mgpu.jsonl') + rows('rerun_2x80gb/gpu1.jsonl')
run1 = rows('run1/cpu/scaling.jsonl') + rows('run1/cpu3dweak/scaling.jsonl')
s3 = sorted([r for r in run1 if r.get('case') == 'stokes3d' and r['n'] == [48, 48, 48]
             and r['contrast'] == 1000 and r['np'] >= 8 and r['ndof_per_proc'] * r['np'] == r['ndof']],
            key=lambda r: r['np'])
s3 = sorted({r['np']: r for r in s3}.values(), key=lambda r: r['np'])
w3 = {c: sorted({r['np']: r for r in rows('run1/cpu3dweak/scaling.jsonl') if r['contrast'] == c}.values(),
                key=lambda r: r['np']) for c in (1.0, 1000.0)}

# ------------------------------------------------------------------ tables
out = []
N2 = '8xA100-40GB node, 2x EPYC 7532'


def add(test, machine, r, its, t1, t2=None, setup=None, mesh=None, device='cpu'):
    out.append(dict(test=test, machine=machine, procs=r['np'], device=device, ndof=r['ndof'], its=its,
                    t_first=t1, t_second=t2, t_setup=setup, mesh=mesh))


for r in strong2d:
    add('2d_cpu_strong', N2, r, r['its'], r['t_solve'], r.get('t_resolve'), mesh=r.get('mesh'))
for r in weak2d:
    add('2d_cpu_weak', N2, r, r['its'], r['t_solve'], r.get('t_resolve'), mesh=r.get('mesh'))
for tag, src in ((N2, gpu8), ('2xA100-80GB node, 2x EPYC 9554', gpu80)):
    for r in src:
        add(f"2d_gpu_{r['case']}_{r['velocity_pc']}", tag, r, r['its'], r['t_solve'], r.get('t_resolve'),
            mesh=r.get('mesh'), device='cuda')
# 3D (stokes3d_scaling.py): t_solve is the best of two complete solves including setup (t_setup)
for r in s3:
    add('3d_cpu_strong_c1000', N2, r, r['its'][-1], r['t_solve'], setup=r['t_setup'], mesh='block')
for c, lst in w3.items():
    for r in lst:
        add(f'3d_cpu_weak_c{int(c)}', N2, r, r['its'][-1], r['t_solve'], setup=r['t_setup'], mesh='block')
with open(os.path.join(D, 'summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(f'wrote {os.path.join(D, "summary.csv")} ({len(out)} rows)')
for r in out:
    print(' | '.join(str(r[k]) if not isinstance(r[k], float) else f'{r[k]:.3g}' for k in r))
# ''

# ------------------------------------------------------------------ figure
BLUE, ORANGE, GREEN, PURPLE, GREY = '#2a78d6', '#e0732b', '#1a9e77', '#8a5cc7', '#8c8c8c'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.fontsize': 7,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), dpi=300)
ax = ax.ravel()


def style(a, title, xlabel, xt):
    a.set_xscale('log', base=2)
    a.set_xticks(xt)
    a.set_xticklabels([str(x) for x in xt])
    a.minorticks_off()
    a.set_title(title, fontsize=8, loc='left')
    a.set_xlabel(xlabel)
    a.grid(True, which='major', color='#e6e6e6', lw=0.5)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)


def line(a, x, y, c, m, label, ls='-'):
    a.plot(x, y, color=c, marker=m, ls=ls, lw=1.4, ms=4, mec='white', mew=0.7, label=label)


# (a) 2D CPU strong
p = np.array([r['np'] for r in strong2d])
t1 = np.array([r['t_solve'] for r in strong2d]); t2 = np.array([r['t_resolve'] for r in strong2d])
line(ax[0], p, t1, BLUE, 'o', 'first solve')
line(ax[0], p, t2, ORANGE, 's', 'second solve')
ax[0].plot(p, t2[0] / p, color=GREY, ls='--', lw=0.8, label='ideal')
ax[0].set_yscale('log')
ax[0].set_ylabel('time (s)')
style(ax[0], 'a  2D CPU strong, 9.4M', 'CPU cores', list(p))
ax[0].legend(frameon=False, loc='lower left')

# (b) 2D CPU weak: time
p = np.array([r['np'] for r in weak2d])
line(ax[1], p, [r['t_solve'] for r in weak2d], BLUE, 'o', 'first solve')
line(ax[1], p, [r['t_resolve'] for r in weak2d], ORANGE, 's', 'second solve')
ax[1].set_ylim(0, None)
ax[1].set_ylabel('time (s)')
style(ax[1], 'b  2D CPU weak, 592k/core', 'CPU cores', list(p))

# (c) 2D GPU strong (8 x 40 GB node), 64 cores for reference
for n, c, m in ((1024, BLUE, 'o'), (2048, PURPLE, '^')):
    g = sorted([r for r in gpu8 if r['n'] == n], key=lambda r: r['np'])
    x = [r['np'] for r in g]
    mu = g[0]['ndof'] / 1e6
    line(ax[2], x, [r['t_solve'] for r in g], c, m, f'{mu:.1f}M, first')
    line(ax[2], x, [r['t_resolve'] for r in g], c, m, f'{mu:.1f}M, second', ls=':')
    cpu = [r for r in cpu2d if r['n'] == n and r['np'] == 64]
    if cpu:
        ax[2].axhline(cpu[0]['t_resolve'], color=c, lw=0.7, ls='--', alpha=0.7)
ax[2].text(8.4, 2.75, '64 cores,\nsecond', fontsize=5.5, color='#555555', va='center', ha='left')
ax[2].set_yscale('log')
ax[2].set_ylim(0.7, 300)
ax[2].set_ylabel('time (s)')
style(ax[2], 'c  2D GPU strong, A100 40 GB', 'GPUs', [1, 2, 4, 8])
ax[2].set_xlim(0.85, 16)
ax[2].set_xticks([1, 2, 4, 8])
ax[2].legend(frameon=False, fontsize=6.5, loc='upper right', ncol=2, columnspacing=0.8, handlelength=1.8)

# (d) 3D CPU: strong (48^3) and weak (24^3 per core), 1000x jump, setup reused
p = np.array([r['np'] for r in s3])
line(ax[3], p, [r['t_solve'] for r in s3], GREEN, 'D', 'strong, 2.9M')  # setup included
ax[3].plot(p, s3[0]['t_solve'] * p[0] / p, color=GREY, ls='--', lw=0.8)
q = [r['np'] for r in w3[1000.0]]
line(ax[3], q, [r['t_solve'] for r in w3[1000.0]], ORANGE, 's', 'weak, 369k/core')
ax[3].set_yscale('log')
ax[3].set_ylabel('time (s)')

style(ax[3], r'd  3D CPU, $10^3$ jump', 'CPU cores', [1, 4, 16, 64])
ax[3].legend(frameon=False, loc='lower left')

fig.tight_layout(w_pad=1.0, h_pad=1.0)
for o in OUTS:
    fig.savefig(o)
    print('wrote', o)
