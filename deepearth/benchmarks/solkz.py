"""SolKz: Stokes flow with a viscosity that varies smoothly by 1e6 in depth
(Revenaugh & Parsons 1987; Duretz et al. 2011).

Unit box, free slip on all walls, eta = exp(2 B z) with B = ln(1e6) / 2, and
the body force f = (0, sin(km z) cos(n pi x)) with km = 2, n = 3 (the setup of
ASPECT's solkz benchmark).  The analytic solution is the Underworld/ASPECT
implementation, which is GPL and therefore not shipped with deepearth: build it
with benchmarks/solkz/build_solkz_lib.sh and point DEEPEARTH_SOLKZ_LIB at the
resulting libsolkz.so.
"""
import ctypes
import os
import time
import numpy as np
from ..stokes import StokesProblem

B_DEFAULT = 0.5 * np.log(1e6)
KM, N = 2.0, 3
_lib = None


def _solkz():
    global _lib
    if _lib is None:
        path = os.environ.get('DEEPEARTH_SOLKZ_LIB', os.path.join(os.path.dirname(__file__), 'libsolkz.so'))
        _lib = ctypes.CDLL(path)
        d = ctypes.POINTER(ctypes.c_double)
        _lib._Velic_solKz.argtypes = [d, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                                      ctypes.c_double, d, d, d, d]
    return _lib


def available():
    try:
        _solkz()
        return True
    except OSError:
        return False


def exact(x, z, B=B_DEFAULT, km=KM, n=N):
    """Analytic (u, w, p) at points (x, z)."""
    lib = _solkz()
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    out = np.empty(x.shape + (3,))
    pos, vel, p = (ctypes.c_double * 2)(), (ctypes.c_double * 2)(), ctypes.c_double()
    for i, (xi, zi) in enumerate(zip(x.ravel(), z.ravel())):
        pos[0], pos[1] = xi, zi
        lib._Velic_solKz(pos, 1.0, km, n, B, vel, ctypes.byref(p), None, None)
        out.reshape(-1, 3)[i] = vel[0], vel[1], p.value
    return out[..., 0], out[..., 1], out[..., 2]


def viscosity(X, Z, B=B_DEFAULT):
    return np.exp(2.0 * B * Z) + 0.0 * X


def body_force(X, Z, km=KM, n=N):
    """(ne, nq, 2): the buoyancy -rho g with rho = -sin(km z) cos(n pi x), g = -e_z."""
    return np.stack([np.zeros_like(X), np.sin(km * Z) * np.cos(n * np.pi * X)], axis=-1)


def mesh(n, element='p2p1'):
    if element == 'q2q1':
        from ..quad import structured_quad_mesh
        return structured_quad_mesh(n)
    from .freeslip_box import structured_mesh
    return structured_mesh(n)


def run(n, element='p2p1', B=B_DEFAULT, options=None, errors=True, return_solution=False,
        solver='auto', **solver_kw):
    """Solve SolKz on an n x n mesh (P2-P1 triangles or Q2-Q1 quadrilaterals).

    Returns timings and, if errors, the absolute L2 errors of velocity and of
    the mean-free pressure over the quadrature points."""
    t0 = time.perf_counter()
    m = mesh(n, element)
    x, z = m.x[:, 0], m.x[:, 1]
    tol = 1e-12
    st = StokesProblem(m)
    st.set_velocity_component_bc(np.nonzero((x < tol) | (x > 1 - tol))[0], 0, 0.0)
    st.set_velocity_component_bc(np.nonzero((z < tol) | (z > 1 - tol))[0], 1, 0.0)
    st.set_pressure_bc(0, 0.0)
    X, Z = m.xq[..., 0], m.xq[..., 1]
    t1 = time.perf_counter()
    u, p = st.solve(viscosity(X, Z, B), body_force(X, Z), options=options, solver=solver, **solver_kw)
    t2 = time.perf_counter()
    res = dict(n=n, element=element, ndof=st.ndof, t_setup=t1 - t0, t_solve=t2 - t1,
               its=st.last_its, solver=st.last_solver)
    if errors:
        res.update(quadrature_errors(m, u, p, B, element))
    if return_solution:
        res.update(mesh=m, u=u, p=p)
    return res


def pressure_at_quad(m, p, element):
    if element == 'q2q1':
        from ..quad import q1_basis, QPTS
        return np.einsum('qa,ea->eq', q1_basis(QPTS[:, 0], QPTS[:, 1])[0], p[m.cells[:, :4]])
    from ..fem import LQ
    return np.einsum('qa,ea->eq', LQ, p[m.cells[:, :3]])


def quadrature_errors(m, u, p, B=B_DEFAULT, element='p2p1'):
    """Absolute L2 errors of velocity and mean-free pressure, and the L2 norm
    of the exact velocity (for relative errors)."""
    X, Z = m.xq[..., 0], m.xq[..., 1]
    ue, we, pe = exact(X, Z, B)
    uq = m.at_quad(u)
    pq = pressure_at_quad(m, p, element)
    w = m.wdet
    vol = w.sum()
    pq = pq - (w * pq).sum() / vol
    pe = pe - (w * pe).sum() / vol
    eu = np.sqrt((w * ((uq[..., 0] - ue) ** 2 + (uq[..., 1] - we) ** 2)).sum())
    ep = np.sqrt((w * (pq - pe) ** 2).sum())
    nu = np.sqrt((w * (ue ** 2 + we ** 2)).sum())
    return dict(err_u_L2=float(eu), err_p_L2=float(ep), u_L2=float(nu))
