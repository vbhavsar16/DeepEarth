"""Relative nodal L2 velocity error of an ASPECT velocity dump (x z u w per
support point): analytic for iso/solcx, else the DeepEarth reference in $DEEPEARTH_REF."""
import os, sys, numpy as np
case, f = sys.argv[1], sys.argv[2]
import glob
files = [f] if os.path.exists(f) else sorted(glob.glob(f.replace('.txt', '.*.txt')))
x, z, u, w = np.vstack([np.loadtxt(g, ndmin=2) for g in files]).T
if case == 'iso':
    from deepearth.benchmarks.freeslip_box import exact
    ue, we = exact(x, z, 1e4, 1.0, 1.0)
elif case == 'solcx':
    from deepearth.benchmarks.solcx import exact
    ue, we, _ = exact(x, z)
else:
    from deepearth.fem import P2Mesh
    d = np.load(os.environ['DEEPEARTH_REF'])
    ref = P2Mesh(d['x'][:int(d['nv'])], d['cells'][:, :3])
    ue, we = ref.evaluate(d['u'], np.column_stack([x, z])).T
err = np.sqrt(np.sum((u - ue) ** 2 + (w - we) ** 2) / np.sum(ue ** 2 + we ** 2))
print(f'points {len(x)} rel nodal L2 err {err:.3e}')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from l2err import reference, structured_quad_error
print(f'rel L2 err {structured_quad_error(x, z, u, w, 2, reference(case)):.3e}')
