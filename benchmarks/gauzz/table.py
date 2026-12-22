"""Markdown table of the GAUZZ 3D convection case (Blankenbach 1a in a 1 x 0.4 x 1 box)
from results/gauzz/blankenbach_3d_<n>_diagnostics.json.
usage: python benchmarks/gauzz/table.py [results/gauzz]"""
import glob
import json
import re
import sys

d = sys.argv[1] if len(sys.argv) > 1 else 'results/gauzz'
runs = []
for f in glob.glob(f'{d}/blankenbach_3d_*_diagnostics.json'):
    n = int(re.search(r'_(\d+)_diagnostics', f).group(1))
    runs.append((n, json.load(open(f))['diagnostics']))
runs.sort(key=lambda r: r[0])
print('| cells | Stokes unknowns | Picard iterations | wall time (s, 1 core) | Nu | Vrms |')
print('|---|---|---|---|---|---|')
for n, g in runs:
    ref = g['reference']
    cell = lambda k: f"{g[k]:.5g} ({100 * ref[k]['relative_difference']:.2f} %)"
    print(f"| {' x '.join(map(str, g['cells']))} | {g['unknowns_stokes']:,} | {g['picard_iterations']} "
          f"| {g['wall_time_s']:.0f} | {cell('Nu')} | {cell('Vrms')} |")
r = runs[0][1]['reference']
print(f"| Blankenbach et al. (1989) | | | | {r['Nu']['published']} | {r['Vrms']['published']} |")
