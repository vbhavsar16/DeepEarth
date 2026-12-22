"""3D Stokes with Q2-Q1 hexahedra (deepearth.hex, deepearth.stokes3d)."""
import numpy as np
import pytest

from deepearth import ckernels
from deepearth import hex as hx

pytestmark = pytest.mark.skipif(not ckernels.available(), reason='needs the compiled kernels (a C compiler)')
pi = np.pi


def exact(x, gam):
    """Divergence-free velocity, pressure, viscosity exp(gam (x + y + z)) and
    the body force f = -div(2 eta e(u)) + grad p."""
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    sx, cx, sy, cy, sz, cz = (f(pi * a) for a in (X, Y, Z) for f in (np.sin, np.cos))
    u = np.stack([sx * cy * cz, cx * sy * cz, -2 * cx * cy * sz], -1)
    G = np.empty(x.shape[:-1] + (3, 3))                 # G[i, j] = d u_i / d x_j
    G[..., 0, :] = np.stack([pi * cx * cy * cz, -pi * sx * sy * cz, -pi * sx * cy * sz], -1)
    G[..., 1, :] = np.stack([-pi * sx * sy * cz, pi * cx * cy * cz, -pi * cx * sy * sz], -1)
    G[..., 2, :] = np.stack([2 * pi * sx * cy * sz, 2 * pi * cx * sy * sz, -2 * pi * cx * cy * cz], -1)
    p = sx * sy * sz
    gp = pi * np.stack([cx * sy * sz, sx * cy * sz, sx * sy * cz], -1)
    eta = np.exp(gam * (X + Y + Z))
    E = 0.5 * (G + np.swapaxes(G, -1, -2))
    # div(2 eta E) = eta lap(u) + 2 E grad(eta), lap(u) = -3 pi^2 u
    f = 3 * pi ** 2 * eta[..., None] * u - 2 * gam * eta[..., None] * E.sum(-1) + gp
    return u, p, eta, f


def _mms(n, gam, solver='direct'):
    from deepearth.stokes3d import StokesProblem3D
    hier = hx.hierarchy((n, n, n), coarsest=2) if solver == 'iterative' else None
    m = hier[-1] if hier else hx.box_mesh((n, n, n))
    st = StokesProblem3D(m)
    ue = exact(m.x, gam)[0]
    bnd = np.unique(np.concatenate([m.boundary_nodes(f) for f in ('x0', 'x1', 'y0', 'y1', 'z0', 'z1')]))
    st.set_velocity_bc(bnd, ue[bnd])
    st.pin_pressure(0, 0.0)
    xq = m.xq
    _, _, eta_q, f_q = exact(xq, gam)
    u, p = st.solve(eta_q, f_q, solver=solver, hierarchy=hier)
    uq, ueq = m.at_quad(u), exact(xq, gam)[0]
    eu = np.sqrt(m.integrate(((uq - ueq) ** 2).sum(-1)) / m.integrate((ueq ** 2).sum(-1)))
    return eu, st


def test_mesh_geometry_and_numbering():
    m = hx.HexMesh([0, 0.5, 2.0], [0, 1.0], [0, 0.25, 0.5, 1.5])
    assert m.ne == 2 * 1 * 3 and m.nn == 5 * 3 * 7 and m.nv == 3 * 2 * 4
    assert abs(m.integrate(np.ones((m.ne, 27))) - 3.0) < 1e-13
    xv = m.vertex_coords()
    assert np.allclose(m.x[m.node_of_vertex()], xv)
    assert np.allclose(m.x[m.cells[:, [0, 2, 6, 8, 18, 20, 24, 26]]], xv[m.pcells])
    assert np.all(m.x[m.boundary_nodes('z1'), 2] == 1.5) and len(m.boundary_nodes('y0')) == 5 * 7
    # a quadratic field and its gradient are exact at the quadrature points
    f = lambda x: x[..., 0] ** 2 + 3 * x[..., 1] * x[..., 2] - x[..., 2] ** 2
    xq = m.xq
    assert np.allclose(m.at_quad(f(m.x)), f(xq))
    g = m.grad_at_quad(f(m.x))
    assert np.allclose(g, np.stack([2 * xq[..., 0], 3 * xq[..., 2], 3 * xq[..., 1] - 2 * xq[..., 2]], -1))


def test_prolongation_is_exact_on_quadratics():
    c = hx.HexMesh([0, 0.3, 1.0], [0, 1.0], [0, 0.6, 1.0])
    f = hx.HexMesh(*(hx.refine_coords(g) for g in c.g))
    P = hx.prolongation(f, c, ncomp=1)
    q = lambda x: 1 + x[:, 0] * x[:, 1] + x[:, 2] ** 2 - 2 * x[:, 0] * x[:, 2]
    assert np.allclose(P @ q(c.x), q(f.x), atol=1e-13)
    P3 = hx.prolongation(f, c)
    u = np.column_stack([q(c.x), 2 * q(c.x), -q(c.x)]).ravel()
    assert np.allclose(P3 @ u, np.column_stack([q(f.x), 2 * q(f.x), -q(f.x)]).ravel(), atol=1e-12)


@pytest.mark.parametrize('gam', [0.0, 1.0])
def test_manufactured_solution_converges_at_third_order(gam):
    e2, _ = _mms(2, gam)
    e4, _ = _mms(4, gam)
    assert e4 < 5e-3 and np.log2(e2 / e4) > 2.9


def test_gmg_matches_direct_with_free_slip_and_viscosity_contrast():
    from deepearth.stokes3d import StokesProblem3D
    hier = hx.hierarchy((4, 4, 4), coarsest=2)
    m = hier[-1]
    xq = m.xq
    T = np.cos(pi * xq[..., 0]) * np.cos(pi * xq[..., 1]) * np.sin(pi * xq[..., 2])
    f = np.zeros(xq.shape)
    f[..., 2] = 1e4 * T
    eta = np.exp(-np.log(1e3) * xq[..., 2])
    sols = []
    for solver in ('direct', 'iterative'):
        st = StokesProblem3D(m)
        st.free_slip()
        st.pin_pressure(0, 0.0)
        sols.append(st.solve(eta, f, solver=solver, hierarchy=hier, rtol=1e-10))
        if solver == 'iterative':
            assert st.last_its < 40
    (ud, pd), (ui, pi_) = sols
    assert np.abs(ui - ud).max() < 1e-7 * np.abs(ud).max()
    assert np.abs(pi_ - pd).max() < 1e-6 * np.abs(pd).max()
    for face, k in (('x0', 0), ('y1', 1), ('z0', 2)):
        assert np.abs(ud[m.boundary_nodes(face), k]).max() == 0.0
        assert np.abs(ui[m.boundary_nodes(face), k]).max() < 1e-9 * np.abs(ud).max()   # to the Krylov tolerance
