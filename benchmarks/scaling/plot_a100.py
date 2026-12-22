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

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper'))
import figstyle as fs  # noqa: E402
from figstyle import plt  # noqa: E402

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
# blue circles = first solve, navy squares = second solve, in every 2D panel
fs.apply()
fig, ax = plt.subplots(2, 2, figsize=(183 * fs.MM, 132 * fs.MM))
fig.subplots_adjust(left=0.07, right=0.985, top=0.95, bottom=0.08, hspace=0.42, wspace=0.2)
ax = ax.ravel()
FIRST, SECOND = (fs.BLUE, 'o'), (fs.NAVY, 's')


def axes(a, letter, title, xlabel, xt, yt):
    a.set_xscale('log', base=2)
    fs.plain_ticks(a.xaxis, xt)
    if a.get_yscale() == 'log':
        fs.plain_ticks(a.yaxis, yt)
    a.set_xlabel(xlabel)
    a.set_ylabel('Time (s)')
    fs.panel(a, letter, title)


# (a) 2D CPU strong
p = np.array([r['np'] for r in strong2d])
t1 = np.array([r['t_solve'] for r in strong2d])
t2 = np.array([r['t_resolve'] for r in strong2d])
fs.line(ax[0], p, t1, *FIRST, 'First solve')
fs.line(ax[0], p, t2, *SECOND, 'Second solve (setup reused)')
ax[0].plot(p, t2[0] / p, label='Ideal scaling', **fs.IDEAL)
ax[0].set_yscale('log')
ax[0].set_ylim(0.5, 100)
axes(ax[0], 'a', '2D strong scaling on CPU, 9.4M unknowns', 'CPU cores', list(p), [0.5, 1, 2, 5, 10, 20, 50, 100])
ax[0].legend(loc='lower left')

# (b) 2D CPU weak
p = np.array([r['np'] for r in weak2d])
t2 = [r['t_resolve'] for r in weak2d]
fs.line(ax[1], p, [r['t_solve'] for r in weak2d], *FIRST, 'First solve')
fs.line(ax[1], p, t2, *SECOND, 'Second solve (setup reused)')
ax[1].plot(p, [t2[0]] * len(p), label='Ideal scaling', **fs.IDEAL)
ax[1].set_ylim(0, 18)
axes(ax[1], 'b', '2D weak scaling on CPU, 592k unknowns per core', 'CPU cores', list(p), None)
ax[1].legend(loc='upper left')

# (c) 2D GPU strong (8 x 40 GB node), second solve on 64 cores for reference
for n, ls, filled in ((1024, '-', True), (2048, (0, (3, 1.5)), False)):
    g = sorted([r for r in gpu8 if r['n'] == n], key=lambda r: r['np'])
    x = [r['np'] for r in g]
    fs.line(ax[2], x, [r['t_solve'] for r in g], *FIRST, None, ls=ls, filled=filled)
    fs.line(ax[2], x, [r['t_resolve'] for r in g], *SECOND, None, ls=ls, filled=filled)
    cpu = [r for r in cpu2d if r['n'] == n and r['np'] == 64]
    if cpu:
        ax[2].axhline(cpu[0]['t_resolve'], color=fs.ORANGE, lw=1.1, ls=ls, zorder=1)
ax[2].set_yscale('log')
ax[2].set_ylim(0.7, 600)
ax[2].set_xlim(0.92, 8.7)
axes(ax[2], 'c', '2D strong scaling on A100 40 GB GPUs', 'GPUs', [1, 2, 4, 8], [1, 2, 5, 10, 20, 50, 100])
# colour and marker give the solve, line style and fill the problem size
for (c, m), label in ((FIRST, 'First solve'), (SECOND, 'Second solve (setup reused)')):
    fs.line(ax[2], [], [], c, m, label)
ax[2].plot([], [], color=fs.ORANGE, lw=1.1, label='Second solve, 64 CPU cores')
fs.line(ax[2], [], [], fs.INK2, 'o', '9.4M unknowns')
fs.line(ax[2], [], [], fs.INK2, 'o', '37.8M unknowns', ls=(0, (3, 1.5)), filled=False)
ax[2].legend(loc='upper left', ncol=2, columnspacing=1.5)

# (d) 3D CPU: strong (48^3) and weak (24^3 per core), 1000x jump, setup included
p = np.array([r['np'] for r in s3])
ts = [r['t_solve'] for r in s3]
q = [r['np'] for r in w3[1000.0]]
tw = [r['t_solve'] for r in w3[1000.0]]
fs.line(ax[3], q, tw, fs.PURPLE, '^', 'Weak, 369k unknowns per core')
fs.line(ax[3], p, ts, fs.GREEN, 'D', 'Strong, 2.9M unknowns')
ax[3].plot(p, ts[0] * p[0] / p, label='Ideal scaling', **fs.IDEAL)
ax[3].plot(q, [tw[0]] * len(q), **fs.IDEAL)
ax[3].set_yscale('log')
ax[3].set_ylim(2, 100)
axes(ax[3], 'd', r'3D scaling on CPU, viscosity jump of $\mathbf{10^3}$', 'CPU cores', [1, 2, 4, 8, 16, 32, 64],
     [2, 5, 10, 20, 50, 100])
ax[3].legend(loc='lower left')

fs.save(fig, OUTS)
