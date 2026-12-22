"""3D convection case of the GAUZZ paper on the same 4 cores: GAUZZ (MINI, time stepping, Vrms
only) and DeepEarth (Q2-Q1, steady Picard). For GAUZZ the time is its Stokes + advection time up
to the step after which Vrms stays within 0.1 % of its final value; for DeepEarth the wall time.
usage: python benchmarks/gauzz/blankenbach_3d_cpu_table.py [results/gauzz/blankenbach_3d_cpu]"""
import glob
import json
import re
import sys

d = sys.argv[1] if len(sys.argv) > 1 else 'results/gauzz/blankenbach_3d_cpu'
VRMS = 42.864947                      # Blankenbach et al. (1989) case 1a
print('| code | cells | Vrms | difference | time (s, 4 cores) |')
print('|---|---|---|---|---|')
for f in sorted(glob.glob(f'{d}/blanken_np4_*.txt')):
    if 'overlapped' in f:
        continue
    rows = [[float(x) for x in m.groups()] for m in
            (re.match(r'\s+(\d+) │\s+([0-9.]+) │\s+([0-9.e+-]+) │\s+([0-9.]+)s │\s+([0-9.]+)s', l) for l in open(f)) if m]
    fin = rows[-1][2]
    i = next(i for i in range(len(rows)) if all(abs(q[2] - fin) <= 1e-3 * fin for q in rows[i:]))
    t = sum(q[3] + q[4] for q in rows[:i + 1])
    cells = re.search(r'np4_(\w+)\.txt', f).group(1).replace('x', ' x ')
    print(f'| GAUZZ (MINI) | {cells} | {fin:.5g} | {100 * abs(fin / VRMS - 1):.2f} % | {t:.0f} (steady at step {int(rows[i][0])}) |')
for f in sorted(glob.glob(f'{d}/blankenbach_3d_*_np4_diagnostics.json'), key=lambda f: int(f.split('_')[-3])):
    g = json.load(open(f))['diagnostics']
    print(f"| DeepEarth (Q2-Q1) | {' x '.join(map(str, g['cells']))} | {g['Vrms']:.5g} | "
          f"{100 * g['reference']['Vrms']['relative_difference']:.2f} % | {g['wall_time_s']:.0f} |")
