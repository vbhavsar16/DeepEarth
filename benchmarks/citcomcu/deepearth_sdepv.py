"""deepearth side of the nonlinear (CitcomCU SDEPV, n = 3) free-slip box comparison.

usage: python deepearth_sdepv.py ref 128            # writes $DEEPEARTH_REF (default ref_sdepv.npz)
       python deepearth_sdepv.py sweep 8,16,32 [picard-newton|picard|newton] [switch_rtol]
"""
import os
import sys
import petsc4py
petsc4py.init(sys.argv[:1])
import numpy as np
from deepearth.benchmarks.freeslip_box import run_nonlinear
from deepearth.fem import P2Mesh
from deepearth import rheology as R

LAW = R.CitcomSDEPV(R.Constant(1.0), 100.0, 3.0)
law = lambda T, e: LAW(T + 273.0, e)
REF = os.environ.get('DEEPEARTH_REF', 'ref_sdepv.npz')

if sys.argv[1] == 'ref':
    r = run_nonlinear(int(sys.argv[2]), law, rtol=1e-10)
    m = r['mesh']
    np.savez(REF, x=m.x, cells=m.cells, nv=m.nv, u=r['u'])
    print('ref ndof', r['ndof'], 'time', r['t_solve'], r['stats'])
else:
    method = sys.argv[3] if len(sys.argv) > 3 else 'picard-newton'
    sw = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3
    d = np.load(REF)
    ref = P2Mesh(d['x'][:int(d['nv'])], d['cells'][:, :3])
    run_nonlinear(4, law)                                   # warm-up (MUMPS, imports)
    for n in [int(a) for a in sys.argv[2].split(',')]:
        r = run_nonlinear(n, law, method=method, rtol=1e-8, switch_rtol=sw,
                          linear_solver=os.environ.get('DEEPEARTH_LINEAR', 'block-direct'))
        ur = ref.evaluate(d['u'], r['mesh'].x)
        err = np.sqrt(np.sum((r['u'] - ur) ** 2) / np.sum(ur ** 2))
        s = r['stats']
        print(f"deepearth sdepv n={n} ndof={r['ndof']} {method} picard={s['picard_its']} newton={s['newton_its']} "
              f"solve={r['t_solve']:.3f}s err={err:.3e}", flush=True)
