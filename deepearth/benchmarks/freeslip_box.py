"""Free-slip unit box driven by one temperature mode: an analytic Stokes test.

Buoyancy Ra T' in +z (z = height here) with T' = A sin(pi z) cos(k pi x),
constant viscosity, free-slip on all four walls.  Exact solution:

    W = Ra A k^2 / (pi^2 (1 + k^2)^2)
    u = -(W/k) cos(pi z) sin(k pi x),   w = W sin(pi z) cos(k pi x)

CitcomCU's convection initial condition uses exactly this mode, so the same
problem runs in both codes (CitcomCU as a y-invariant 3D box: it has no 2D
mode).  Used for the CitcomCU timing comparison (docs/citcomcu_comparison.md).
"""
import time
import numpy as np
from ..fem import P2Mesh
from ..stokes import StokesProblem


def structured_mesh(n):
    """Unit square, n x n squares, each split into 2 triangles."""
    g = np.linspace(0.0, 1.0, n + 1)
    X, Z = np.meshgrid(g, g, indexing='ij')
    vx = np.column_stack([X.ravel(), Z.ravel()])
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tri = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return P2Mesh(vx, tri)


def tagged_box(n, element='p2p1'):
    """The unit-box mesh (structured_mesh(n), or structured_quad_mesh(n) for
    element='q2q1') as a TaggedMesh with boundaries left/right/bottom/top."""
    from ..meshing import TaggedMesh
    if element == 'q2q1':
        from ..quad import structured_quad_mesh
        m = structured_quad_mesh(n)
    else:
        m = structured_mesh(n)
    x = m.x[:m.nv]
    e = m.edges
    tol = 1e-12

    def on(sel):
        return e[sel(x[e[:, 0]]) & sel(x[e[:, 1]])]
    return TaggedMesh(m, {'box': 0}, {'left': on(lambda p: p[:, 0] < tol), 'right': on(lambda p: p[:, 0] > 1 - tol),
                                      'bottom': on(lambda p: p[:, 1] < tol), 'top': on(lambda p: p[:, 1] > 1 - tol)})


def exact(x, z, Ra=1e4, A=1.0, k=1.0):
    W = Ra * A * k ** 2 / (np.pi ** 2 * (1 + k ** 2) ** 2)
    return -(W / k) * np.cos(np.pi * z) * np.sin(k * np.pi * x), W * np.sin(np.pi * z) * np.cos(k * np.pi * x)


def run(n, Ra=1e4, A=1.0, k=1.0, eta=None, options=None, return_solution=False, solver='auto',
        **solver_kw):
    """Returns dict with timings and the relative nodal L2 velocity error."""
    t0 = time.perf_counter()
    m = structured_mesh(n)
    x, z = m.x[:, 0], m.x[:, 1]
    tol = 1e-12
    st = StokesProblem(m)
    st.set_velocity_component_bc(np.nonzero((x < tol) | (x > 1 - tol))[0], 0, 0.0)
    st.set_velocity_component_bc(np.nonzero((z < tol) | (z > 1 - tol))[0], 1, 0.0)
    st.set_pressure_bc(0, 0.0)          # pressure is defined up to a constant
    X, Z = m.xq[..., 0], m.xq[..., 1]
    f = np.stack([np.zeros_like(X), Ra * A * np.sin(np.pi * Z) * np.cos(k * np.pi * X)], axis=-1)
    eta_q = np.ones_like(X) if eta is None else eta(X, Z)
    t1 = time.perf_counter()
    u, p = st.solve(eta_q, f, options=options, solver=solver, **solver_kw)
    t2 = time.perf_counter()
    ue, we = exact(x, z, Ra, A, k)
    err = np.sqrt(np.sum((u[:, 0] - ue) ** 2 + (u[:, 1] - we) ** 2) / np.sum(ue ** 2 + we ** 2))
    res = dict(n=n, vel_dofs=2 * m.nn, ndof=st.ndof, t_setup=t1 - t0, t_solve=t2 - t1,
               err=float(err), its=st.last_its, solver=st.last_solver)
    if return_solution:
        res.update(mesh=m, u=u, p=p)
    return res


def run_nonlinear(n, law, Ra=1e4, A=1.0, k=1.0, method='auto', rtol=1e-10,
                  linear_solver='block-direct', options=None, monitor=False, switch_rtol=1e-3,
                  max_it=100, dist=None, element='p2p1', hierarchy=None, velocity_pc='auto',
                  device=None):
    """Same box with a nonlinear (any deepearth.rheology) viscosity law, solved with
    the coupled SNES solver.  T is prescribed (Dirichlet on every node), so
    only the Stokes part is nonlinear.  ``law(T, edot)`` gets T in model units
    and edot = sqrt(eps:eps/2).

    dist: a deepearth.distributed.DistributedMesh of the box (n is then unused):
    solve on all its processes; the returned fields are local.
    element: 'p2p1' (triangles) or 'q2q1' (quadrilaterals).
    hierarchy: nested meshes [coarsest, ..., finest] (the finest is solved
    on; with ``dist``, its DistributedMesh levels) for geometric multigrid on
    the velocity block of the iterative linear solvers (``velocity_pc``).
    device: 'cpu', 'cuda', 'hip' or 'kokkos' (deepearth.coupled)."""
    from ..coupled import SteadyCoupledProblem
    t0 = time.perf_counter()
    if dist is not None:
        m = dist.mesh
    elif hierarchy:
        m = hierarchy[-1]
    elif element == 'q2q1':
        from ..quad import structured_quad_mesh
        m = structured_quad_mesh(n)
    else:
        m = structured_mesh(n)
    m.parent_cells = np.arange(m.ne)
    x, z = m.x[:, 0], m.x[:, 1]
    T = 1.0 - z + A * np.sin(np.pi * z) * np.cos(k * np.pi * x)
    nq = m.xq.shape[1]
    one = np.ones((m.ne, nq))
    cp = SteadyCoupledProblem(m, m, np.arange(m.nn), lambda Tq, e: law(Tq, e), one, one, 0 * one,
                              np.zeros((m.ne, m.cells.shape[1], 2)), buoyancy=(Ra, (0.0, 1.0)), dist=dist,
                              hierarchy=hierarchy, device=device)
    tol = 1e-12
    ix = np.nonzero((x < tol) | (x > 1 - tol))[0]
    iz = np.nonzero((z < tol) | (z > 1 - tol))[0]
    cp._add_bc(2 * ix, np.zeros(len(ix)))
    cp._add_bc(2 * iz + 1, np.zeros(len(iz)))
    cp.pin_pressure(point=(0.0, 0.0), value=0.0)          # closed box: p up to a constant
    cp.set_temperature_bc(np.arange(m.nn), T)
    x0 = np.zeros(cp.n)
    x0[cp.offT:] = T
    t1 = time.perf_counter()
    sol = cp.solve(x0, method=method, rtol=rtol, linear_solver=linear_solver, options=options,
                   monitor=monitor, switch_rtol=switch_rtol, max_it=max_it, velocity_pc=velocity_pc)
    t2 = time.perf_counter()
    u, p, _ = cp.split(sol)
    return dict(n=n, ndof=cp.N - cp.N_T, t_setup=t1 - t0, t_solve=t2 - t1, mesh=m, u=u.copy(), p=p.copy(),
                T=T, stats=dict(cp.stats))
