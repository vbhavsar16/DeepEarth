"""SolCx in GAUZZ and DeepEarth on the same CPU: markdown table and speed-up at equal accuracy.
Reads results/gauzz/solcx_cpu/{gauzz_sweep.txt,gauzz_errors.txt,deepearth_sweep.txt}; each run was
made twice and the faster time is used. The error is the relative L2 velocity error of each code's
own P2 interpolant (benchmarks/common/l2err.py; GAUZZ's from benchmarks/gauzz/gauzz_error.py).
usage: python benchmarks/gauzz/solcx_table.py [results/gauzz/solcx_cpu]"""
import re
import sys
from collections import defaultdict

import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else 'results/gauzz/solcx_cpu'
err_g = {int(r): float(e) for r, e in (l.split() for l in open(f'{d}/gauzz_errors.txt'))}
tg = defaultdict(lambda: np.inf)
for l in open(f'{d}/gauzz_sweep.txt'):
    m = re.search(r'np=(\d+) res=(\d+).*Total ([0-9.]+)s', l)
    if m:
        k = (int(m.group(1)), 2 ** int(m.group(2)))
        tg[k] = min(tg[k], float(m.group(3)))
td, err_d = defaultdict(lambda: np.inf), {}
for l in open(f'{d}/deepearth_sweep.txt'):
    p = l.split()
    if len(p) == 5:
        k = (int(p[0]), int(p[1]))
        td[k] = min(td[k], float(p[4]))
        err_d[k] = float(p[3])


def at_error(times, errs, e):
    """log-log interpolation of time at error e along a code's mesh sequence (None if outside)."""
    n = sorted(errs)
    E, T = np.log([errs[k] for k in n]), np.log([times[k] for k in n])
    if not min(E) <= np.log(e) <= max(E):
        return None
    return float(np.exp(np.interp(-np.log(e), -E, T)))


print('| cores | mesh | GAUZZ error | GAUZZ time (s) | DeepEarth time at that error (s) | speed-up |')
print('|---|---|---|---|---|---|')
for npr in (1, 4):
    tdn = {n: td[(q, n)] for q, n in err_d if q == npr}
    edn = {n: e for (q, n), e in err_d.items() if q == npr}
    for n in sorted(err_g):
        n2 = 2 ** n
        if (npr, n2) not in tg or not np.isfinite(tg[(npr, n2)]):
            continue
        t = at_error(tdn, edn, err_g[n])
        s = '' if t is None else f'{t:.3g} | {tg[(npr, n2)] / t:.0f}x'
        print(f'| {npr} | {n2}^2 | {err_g[n]:.2e} | {tg[(npr, n2)]:.3g} | {s or " | "} |')
print()
print('| cores | mesh | DeepEarth error | DeepEarth time (s) |')
print('|---|---|---|---|')
for npr in (1, 4):
    for q, n in sorted(err_d):
        if q == npr:
            print(f'| {npr} | {n}^2 | {err_d[(q, n)]:.2e} | {td[(q, n)]:.3g} |')
