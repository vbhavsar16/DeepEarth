import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from deepearth.fem import P2Mesh
head = sys.argv[1]
f = lambda n: np.fromfile(n, dtype=np.float32)[1:].astype(float)
x, y, z = f(head + '.x.0'), f(head + '.y.0'), f(head + '.z.0')
V = f(head + '.velo.0.0').reshape(-1, 3)[:len(x)]
s = np.abs(y) < 1e-6          # y-invariant: compare on the y = 0 plane
d = np.load('' + os.environ.get('DEEPEARTH_REF', 'ref_tdep.npz') + '')
ref = P2Mesh(d['x'][:int(d['nv'])], d['cells'][:, :3])
ur = ref.evaluate(d['u'], np.column_stack([x[s], z[s]]))
Vs = V[s][:, [0, 2]]
err = np.sqrt(np.sum((Vs - ur) ** 2) / np.sum(ur ** 2))
print(f'vmax {np.abs(V).max():.4f} ref {np.abs(ur).max():.4f} rel nodal L2 err {err:.3e}')
