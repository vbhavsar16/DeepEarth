"""SolCx: Stokes flow with a sharp 1e6 viscosity jump (Zhong 1996; Duretz et al. 2011).

Unit box, free slip on all walls, eta = 1 for x < 0.5 and eta_B for x > 0.5,
body force f = (0, sin(pi z) cos(pi x)).  The analytic solution is the
Underworld/ASPECT implementation, which is GPL and therefore not shipped with
deepearth: build it with benchmarks/solcx/build_solcx_lib.sh and point
DEEPEARTH_SOLCX_LIB at the resulting libsolcx.so.
"""
import ctypes
import os
import time
import numpy as np
from .freeslip_box import structured_mesh
from ..stokes import StokesProblem

_lib = None


def _solcx():
    global _lib
    if _lib is None:
        path = os.environ.get('DEEPEARTH_SOLCX_LIB', os.path.join(os.path.dirname(__file__), 'libsolcx.so'))
        _lib = ctypes.CDLL(path)
        d = ctypes.POINTER(ctypes.c_double)
        _lib._Velic_solCx.argtypes = [d, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                      ctypes.c_int, d, d, d, d]
    return _lib


def exact(x, z, eta_B=1e6, xc=0.5):
    """Analytic (u, w, p) at points (x, z)."""
    lib = _solcx()
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    out = np.empty(x.shape + (3,))
    pos, vel, p = (ctypes.c_double * 2)(), (ctypes.c_double * 2)(), ctypes.c_double()
    for i, (xi, zi) in enumerate(zip(x.ravel(), z.ravel())):
        pos[0], pos[1] = xi, zi
        lib._Velic_solCx(pos, 1.0, eta_B, xc, 1, vel, ctypes.byref(p), None, None)
        out.reshape(-1, 3)[i] = vel[0], vel[1], p.value
    return out[..., 0], out[..., 1], out[..., 2]


def run(n, eta_B=1e6, xc=0.5, options=None, errors=True, return_solution=False, solver='auto',
        **solver_kw):
    """Solve SolCx on an n x n (2 triangles per square) P2-P1 mesh.

    Returns timings and errors: relative nodal L2 velocity error (the
    measure used for CitcomCU), and quadrature L2 errors of velocity and
    (mean-free) pressure."""
    t0 = time.perf_counter()
    m = structured_mesh(n)
    x, z = m.x[:, 0], m.x[:, 1]
    tol = 1e-12
    st = StokesProblem(m)
    st.set_velocity_component_bc(np.nonzero((x < tol) | (x > 1 - tol))[0], 0, 0.0)
    st.set_velocity_component_bc(np.nonzero((z < tol) | (z > 1 - tol))[0], 1, 0.0)
    st.set_pressure_bc(0, 0.0)
    X, Z = m.xq[..., 0], m.xq[..., 1]
    f = np.stack([np.zeros_like(X), np.sin(np.pi * Z) * np.cos(np.pi * X)], axis=-1)
    # viscosity per cell (cell centroid), so the jump is sharp at x = xc
    xcell = m.xq[..., 0].mean(axis=1, keepdims=True)
    eta_q = np.where(xcell < xc, 1.0, eta_B) * np.ones_like(X)
    t1 = time.perf_counter()
    u, p = st.solve(eta_q, f, options=options, solver=solver, **solver_kw)
    t2 = time.perf_counter()
    res = dict(n=n, ndof=st.ndof, t_setup=t1 - t0, t_solve=t2 - t1, its=st.last_its, solver=st.last_solver)
    if errors:
        ue, we, _ = exact(x, z, eta_B, xc)
        res['err'] = float(np.sqrt(np.sum((u[:, 0] - ue) ** 2 + (u[:, 1] - we) ** 2)
                                   / np.sum(ue ** 2 + we ** 2)))
        res.update(quadrature_errors(m, u, p, eta_B, xc))
    if return_solution:
        res.update(mesh=m, u=u, p=p)
    return res


def quadrature_errors(m, u, p, eta_B=1e6, xc=0.5):
    """Absolute L2 errors of velocity and mean-free pressure on the quadrature
    points of the mesh (P2-P1 or Q2-Q1, interpolated exactly)."""
    X, Z = m.xq[..., 0], m.xq[..., 1]
    ue, we, pe = exact(X, Z, eta_B, xc)
    if getattr(m, 'npl', 3) == 4:                  # Q2-Q1 quadrilaterals
        from ..quad import LQ
    else:
        from ..fem import LQ
    uq = m.at_quad(u)
    pq = np.einsum('qa,ea->eq', LQ, p[m.cells[:, :LQ.shape[1]]])
    w = m.wdet
    vol = w.sum()
    pq = pq - (w * pq).sum() / vol
    pe = pe - (w * pe).sum() / vol
    eu = np.sqrt((w * ((uq[..., 0] - ue) ** 2 + (uq[..., 1] - we) ** 2)).sum())
    ep = np.sqrt((w * (pq - pe) ** 2).sum())
    return dict(err_u_L2=float(eu), err_p_L2=float(ep))
