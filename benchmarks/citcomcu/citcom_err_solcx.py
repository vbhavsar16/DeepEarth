"""CitcomCU (y-invariant cart3d, one rank) velocity vs the SolCx analytic solution.
Needs DEEPEARTH_SOLCX_LIB (see benchmarks/solcx/build_solcx_lib.sh) and DeepEarth importable."""
import sys, numpy as np
from deepearth.benchmarks.solcx import exact
head = sys.argv[1]; etaB = float(sys.argv[2]) if len(sys.argv) > 2 else 1e6
f = lambda n: np.fromfile(n, dtype=np.float32)[1:].astype(float)
x, y, z = f(head + '.x.0'), f(head + '.y.0'), f(head + '.z.0')
V = f(head + '.velo.0.0').reshape(-1, 3)[:len(x)]
ue, we, _ = exact(x, z, etaB)
err = np.sqrt(np.sum((V[:, 0] - ue)**2 + V[:, 1]**2 + (V[:, 2] - we)**2) / np.sum(ue**2 + we**2))
print(f'nodes {len(x)}  vmax {np.abs(V).max():.4e} (exact {max(np.abs(ue).max(), np.abs(we).max()):.4e})  rel nodal L2 err {err:.3e}')
