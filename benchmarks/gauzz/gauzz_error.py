"""Relative L2 velocity error of a GAUZZ SolCx solution, with the same measure as the
code comparison (benchmarks/common/l2err.py): GAUZZ's P2 velocity is rebuilt on its own
triangles as a DeepEarth P2Mesh function and integrated against the analytic SolCx flow.
Input: the .npz files that the export hook in GAUZZ's solcx.py writes (serial run).
usage: DEEPEARTH_SOLCX_LIB=... PYTHONPATH=.:benchmarks/common python benchmarks/gauzz/gauzz_error.py out/solcx_6_0.npz"""
import sys

import numpy as np

from deepearth.fem import P2Mesh
from l2err import deepearth_error, reference

d = np.load(sys.argv[1])
cx = d['cellx']                                         # (ne, 3, 2) vertex coordinates per triangle
key = lambda x: np.round(x * 2 ** 20).astype(np.int64)  # exact for dyadic meshes
vx, inv = np.unique(key(cx.reshape(-1, 2)), axis=0, return_inverse=True)
mesh = P2Mesh(vx / 2 ** 20, inv.reshape(-1, 3))
u = np.zeros((len(mesh.x), 2))
lookup = {tuple(k): i for i, k in enumerate(key(mesh.x))}
for c, dofs in enumerate((d['d0'], d['d1'])):
    loc = dofs - int(d['off'])
    for xk, val in zip(key(d['xdof'][loc]), d['udof'][loc]):
        u[lookup[tuple(xk)], c] = val
print(f"{deepearth_error(mesh, u, reference('solcx')):.6e}")
