"""Code-independent velocity error: relative L2 norm, integrated with Gauss
quadrature over each code's own finite-element interpolant.

    err = ||u_h - u_ref||_L2 / ||u_ref||_L2

Nodal errors favour Q1/Q2 on uniform quads (superconvergence at nodes), so the
paper tables use this integrated norm for every code (deepearth P2 triangles,
ASPECT Q2 quads, CitcomCU Q1 bricks on its y = 0 plane)."""
import os
import numpy as np


def reference(case):
    """Callable (x, z) -> (u, w) for the reference solution of ``case``."""
    if case in ('iso', 'isoviscous'):
        from deepearth.benchmarks.freeslip_box import exact
        return lambda x, z: exact(x, z, 1e4, 1.0, 1.0)
    if case == 'solcx':
        from deepearth.benchmarks.solcx import exact
        return lambda x, z: exact(x, z)[:2]
    from deepearth.fem import P2Mesh
    d = np.load(os.environ['DEEPEARTH_REF'])
    ref = P2Mesh(d['x'][:int(d['nv'])], d['cells'][:, :3])

    def f(x, z):
        sh = np.shape(x)
        v = ref.evaluate(d['u'], np.column_stack([np.ravel(x), np.ravel(z)]))
        return v[:, 0].reshape(sh), v[:, 1].reshape(sh)
    return f


def _lagrange_1d(nodes, s):
    """Values of the 1D Lagrange basis on ``nodes`` at points ``s``: (len(s), len(nodes))."""
    L = np.ones((len(s), len(nodes)))
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if i != j:
                L[:, i] *= (s - b) / (a - b)
    return L


def structured_quad_error(x, z, u, w, order, ref, ngauss=5):
    """Nodal values (x, z, u, w) of a Q``order`` field on a structured grid
    (any point order).  Returns the relative L2 error against ``ref``."""
    xs, zs = np.unique(np.round(x, 12)), np.unique(np.round(z, 12))
    ix, iz = np.searchsorted(xs, np.round(x, 12)), np.searchsorted(zs, np.round(z, 12))
    U = np.zeros((len(xs), len(zs), 2))
    U[ix, iz, 0], U[ix, iz, 1] = u, w
    g, gw = np.polynomial.legendre.leggauss(ngauss)
    s = (g + 1) / 2
    L = _lagrange_1d(np.linspace(0, 1, order + 1), s)        # (ng, order+1)
    a = np.arange(0, len(xs) - 1, order)
    b = np.arange(0, len(zs) - 1, order)
    hx, hz = xs[a + order] - xs[a], zs[b + order] - zs[b]
    X = xs[a][:, None] + hx[:, None] * s                      # (ncx, ng)
    Z = zs[b][:, None] + hz[:, None] * s                      # (ncz, ng)
    off = np.arange(order + 1)
    Ue = U[(a[:, None] + off)[:, None, :, None], (b[:, None] + off)[None, :, None, :]]  # (ncx,ncz,o+1,o+1,2)
    Uq = np.einsum('pi,qj,abijc->abpqc', L, L, Ue)
    XX = np.broadcast_to(X[:, None, :, None], Uq.shape[:4])
    ZZ = np.broadcast_to(Z[None, :, None, :], Uq.shape[:4])
    ur, wr = ref(XX, ZZ)
    W = np.outer(gw, gw)[None, None] * (hx[:, None] * hz[None, :] / 4)[..., None, None]
    num = np.sum(W * ((Uq[..., 0] - ur) ** 2 + (Uq[..., 1] - wr) ** 2))
    den = np.sum(W * (ur ** 2 + wr ** 2))
    return float(np.sqrt(num / den))


def deepearth_error(mesh, u, ref, dist=None):
    """Relative L2 error of a DeepEarth P2 velocity on its own quadrature
    (``dist``: the DistributedMesh whose local part ``mesh`` is; each cell
    is then counted once over all processes)."""
    uq = mesh.at_quad(u)
    ur, wr = ref(mesh.xq[..., 0], mesh.xq[..., 1])
    w = mesh.wdet
    num = np.sum(w * ((uq[..., 0] - ur) ** 2 + (uq[..., 1] - wr) ** 2), axis=1)
    den = np.sum(w * (ur ** 2 + wr ** 2), axis=1)
    if dist is not None:
        from mpi4py import MPI
        sel = dist.owned_cell
        num, den = dist.comm.tompi4py().allreduce(np.array([num[sel].sum(), den[sel].sum()]), op=MPI.SUM)
        return float(np.sqrt(num / den))
    return float(np.sqrt(num.sum() / den.sum()))
