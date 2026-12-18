"""Relative L2 velocity error of a CitcomCU run (one rank, y-invariant cart3d box),
integrated over its Q1 interpolant on the y = 0 plane.
usage: python citcom_l2.py <iso|tdep|sdepv|solcx> out/caseA  (any number of ranks)   (DEEPEARTH_REF for tdep/sdepv)"""
import os, sys, numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, '..', '..'), os.path.join(here, '..', 'common')]
from l2err import reference, structured_quad_error
case, head = sys.argv[1], sys.argv[2]
import glob
f = lambda n: np.fromfile(n, dtype=np.float32)[1:].astype(float)
X, Y, Zs, Vs = [], [], [], []
for r in range(len(glob.glob(head + '.x.*'))):      # every rank's files
    x, y, z = f(f'{head}.x.{r}'), f(f'{head}.y.{r}'), f(f'{head}.z.{r}')
    X.append(x); Y.append(y); Zs.append(z)
    Vs.append(f(f'{head}.velo.{r}.0').reshape(-1, 3)[:len(x)])
x, y, z, V = np.concatenate(X), np.concatenate(Y), np.concatenate(Zs), np.concatenate(Vs)
s = np.abs(y) < 1e-6
print(f'rel L2 err {structured_quad_error(x[s], z[s], V[s, 0], V[s, 2], 1, reference(case)):.3e}')
