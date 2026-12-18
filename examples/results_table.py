"""Print markdown tables of results/wvk2023/*.json next to the published
values of Wilson & van Keken (2023), Tables 4 and 5.

Make the json files with, for example,
    python examples/run_wvk2023.py --case 2 --fm 0.5 --element p2p1 \
        --json results/wvk2023/case2_p2p1_fm0.5.json
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deepearth.benchmarks.wvk2023 import PUBLISHED  # noqa: E402

KEYS = ('T200_100', 'Ts', 'Tw', 'Vrms')
NAMES = {'p2p1': 'DeepEarth P2-P1-P2 (triangles)', 'q2q1': 'DeepEarth Q2-Q1-Q2 (quadrilaterals)'}

rows = [json.load(open(f)) for f in
        glob.glob(os.path.join(os.path.dirname(__file__), '..', 'results', 'wvk2023', 'case*_fm*.json'))]
for c in (1, 2):
    print(f'\nCase {c}\n')
    print('| code | fm (km) | T dofs | T(200,-100) (C) | T_s (C) | T_w (C) | V_rms,w (mm/yr) | run time (s) |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for el in ('p2p1', 'q2q1'):
        for d in sorted([r for r in rows if r['case'] == c and r.get('element', 'p2p1') == el],
                        key=lambda d: -d['fm']):
            vals = ' | '.join(f'{d[k]:.2f}' for k in KEYS)
            print(f"| {NAMES[el]} | {d['fm']:g} | {d['T_ndof']} | {vals} | {d['runtime_s']:.0f} |")
    for code, fm, ndof, *vals in PUBLISHED[c]:
        print(f"| {code} | {fm:g} | {ndof} | " + ' | '.join(f'{v:.2f}' for v in vals) + ' | |')
