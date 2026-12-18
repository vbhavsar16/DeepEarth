"""Turn the run_all.sh output into the tables of docs/code_comparison.md.

usage: python make_tables.py results_dir > tables.md

Time to accuracy: for each code the (error, time) points are reduced to their
Pareto front and interpolated log-log; the time each code needs to reach a
target error is read off, so codes are compared at *equal accuracy*."""
import json, re, sys
import numpy as np

import builtins
R = sys.argv[1] if __name__ == "__main__" else builtins.DEEPEARTH_RESULTS
REF_N = {'tdep': 512, 'sdepv': 128}
CASES = {'iso': 'Isoviscous', 'tdep': 'T-dependent (1e4)', 'sdepv': 'Power law (n=3)',
         'solcx': 'SolCx (1e6 jump)'}


def load():
    rows = []
    for line in open(f'{R}/deepearth.jsonl'):
        d = json.loads(line)
        if d['case'] in REF_N and d['n'] >= REF_N[d['case']]:
            continue          # the reference solution itself
        lab = (f"deepearth {d.get('element', 'p2').upper()}" if d['case'] != 'sdepv'
               else f"deepearth {d.get('method', '')} rtol={d.get('rtol')}")
        rows.append(dict(code='deepearth', variant=lab, case=d['case'], res=f"n={d['n']}", ndof=d['ndof'],
                         np=d.get('np', 1), t=d['t_solve'], err=d['err_L2']))
    for f, code in (('aspect.txt', 'ASPECT'), ('citcom.txt', 'CitcomCU')):
        try:
            lines = re.sub(r'\n(nltol=\S+ )?rel L2 err', ' rel L2 err', open(f'{R}/{f}').read()).split('\n')
        except FileNotFoundError:
            continue
        for ln in lines:
            if code == 'ASPECT' and ln.startswith(('aspect', 'nltol')) and 'rel L2 err' in ln:
                nl = re.search(r'nltol=(\S+)', ln)
                case = re.search(r'aspect (\w+)', ln).group(1)
                r = int(re.search(r' r=(\d+)', ln).group(1))
                t = float(re.search(r'stokes=([\d.e+-]+)s', ln).group(1))
                e = float(re.search(r'rel L2 err ([\d.e+-]+)', ln).group(1))
                rows.append(dict(code=code, variant='ASPECT' + (f' nltol={nl.group(1)}' if nl else ''),
                                 case=case, res=f'r={r}', ndof=None, np=1, t=t, err=e))
            if code == 'CitcomCU' and ln.startswith('citcomcu') and 'rel L2 err' in ln:
                case = re.search(r'citcomcu (\w+)', ln).group(1).replace('isoviscous', 'iso')
                L = int(re.search(r'L=(\d+)', ln).group(1))
                t = float(re.search(r'solve=([\d.e+-]+)s', ln).group(1))
                e = float(re.search(r'rel L2 err ([\d.e+-]+)', ln).group(1))
                ny = 2 ** (L - 1)
                rows.append(dict(code=code, variant='CitcomCU', case=case, res=f'L={L}', ndof=None, np=1,
                                 t=t, err=e, t2d=t / ny))
    return rows


def front(pts):
    """Pareto front (err decreasing, time increasing)."""
    pts = sorted(pts, key=lambda p: p[0])          # by time
    out, best = [], np.inf
    for t, e in pts:
        if e < best:
            out.append((t, e))
            best = e
    return out


def time_to(pts, target):
    f = front(pts)
    if not f or min(e for _, e in f) > target:
        return None
    if f[0][1] <= target:
        return f[0][0]
    for (t0, e0), (t1, e1) in zip(f, f[1:]):
        if e1 <= target <= e0:
            a = np.log(target / e0) / np.log(e1 / e0)
            return float(np.exp(np.log(t0) + a * (np.log(t1) - np.log(t0))))


rows = load()
# DeepEarth resolutions used as reference for the cases without analytic solution

for case, title in (CASES.items() if __name__ == "__main__" else []):
    rs = [r for r in rows if r['case'] == case]
    if not rs:
        continue
    print(f'\n### {title}\n')
    print('| code | variant | resolution | time (s) | rel. L2 error |')
    print('|---|---|---|---:|---:|')
    for r in rs:
        print(f"| {r['code']} | {r['variant']} | {r['res']} | {r['t']:.3g} | {r['err']:.2e} |")
    variants = {}
    for r in rs:
        variants.setdefault(r['variant'], []).append((r['t'], r['err']))
        if 't2d' in r:
            variants.setdefault('CitcomCU per y-layer', []).append((r['t2d'], r['err']))
    print(f'\nTime to reach a given error ({title}, 1 core):\n')
    targets = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    print('| variant | ' + ' | '.join(f'{t:.0e}' for t in targets) + ' |')
    print('|---|' + '---:|' * len(targets))
    for v, pts in variants.items():
        cells = [time_to(pts, t) for t in targets]
        print(f'| {v} | ' + ' | '.join('-' if c is None else f'{c:.3g}' for c in cells) + ' |')
