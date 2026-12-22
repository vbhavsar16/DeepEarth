"""Markdown table of CitcomCU runs of Busse et al. (1994) case 1a from the JSON lines that
citcom_busse.py writes (one file per run, results/citcomcu_busse/<mesh>_<start>.jsonl), with the
last stored step as the steady state and the CPU time after which Nu stays within 0.1 % of it.
usage: PYTHONPATH=. python benchmarks/citcomcu/busse_table.py [results/citcomcu_busse]"""
import glob
import json
import os
import sys

from deepearth.convection3d import BUSSE

d = sys.argv[1] if len(sys.argv) > 1 else 'results/citcomcu_busse'
ref = {k: v[0] for k, v in BUSSE['1a']['ref'].items()}
print('| run | stored steps | final time | CPU s to steady | Nu | Vrms | w(0,0,0.5) | w(0,b,0.5) |')
print('|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(f'{d}/*.jsonl')):
    rows = [json.loads(l) for l in open(f) if l.strip()]
    rows = [r for r in rows if r['time'] is not None]
    last = rows[-1]
    steady = next(r['cpu_s'] for r in rows
                  if all(abs(q['Nu'] - last['Nu']) <= 1e-3 * last['Nu'] for q in rows if q['step'] >= r['step']))
    mode2 = last['w(0,b,0.5)'] < 0
    cell = lambda k: f"{last[k]:.5g}" + ('' if mode2 else f" ({100 * abs(last[k] / ref[k] - 1):.2f} %)")
    print(f"| {os.path.basename(f)[:-6]}{' (second state)' if mode2 else ''} | {len(rows)} | {last['time']:.3g} "
          f"| {steady:.0f} | {cell('Nu')} | {cell('Vrms')} | {cell('w(0,0,0.5)')} | {cell('w(0,b,0.5)')} |")
