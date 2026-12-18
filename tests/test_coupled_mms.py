"""Fully coupled Stokes + heat against a manufactured solution.

The steady coupled problem (deepearth.coupled.SteadyCoupledProblem) with every
coupling active at once: a viscosity that depends on temperature AND strain
rate (a smooth Carreau-type power law, n = 3, times exp(-gamma T): a factor
100 over the temperature range), Boussinesq buoyancy Ra T, heat advected by
the computed velocity, and a variable conductivity.  Exact fields:

    psi = U0 sin(pi x) sin(2 pi z)   (u = dpsi/dz, w = -dpsi/dx, div u = 0)
    p   = cos(pi x) cos(pi z)
    T   = 0.5 + 0.3 sin(pi x) cos(pi z) + 0.2 z

The momentum forcing f = -div(2 eta(T, edot) e(u)) + grad p - Ra T e_z and
the heat source H = u.grad T - div(k grad T) are derived with sympy.
Dirichlet u and T on the whole boundary, pressure pinned at a corner.
Newton must converge (quadratically, in a few steps) and Taylor-Hood must
reach h^3 in u and T and h^2 in p, on triangles and quadrilaterals.
"""
import numpy as np
import pytest

sp = pytest.importorskip('sympy')

from deepearth.benchmarks.freeslip_box import structured_mesh  # noqa: E402
from deepearth.quad import structured_quad_mesh, q1_basis, QPTS as QQ  # noqa: E402
from deepearth.fem import LQ  # noqa: E402
from deepearth.coupled import SteadyCoupledProblem  # noqa: E402

U0, RA, GAMMA, NEXP, E0 = 0.5, 10.0, np.log(100.0), 3.0, 2.0


def law(T, edot):
    """eta = exp(-gamma T) (1 + (edot/e0)^2)^((1/n - 1)/2); returns
    (eta, dln eta/dln edot, dln eta/dT) as deepearth.coupled expects."""
    r2 = (np.asarray(edot) / E0) ** 2
    m = 0.5 * (1.0 / NEXP - 1.0)
    eta = np.exp(-GAMMA * np.asarray(T)) * (1.0 + r2) ** m
    return eta, 2.0 * m * r2 / (1.0 + r2), np.full_like(eta, -GAMMA)


def _exact():
    x, z = sp.symbols('x z')
    psi = U0 * sp.sin(sp.pi * x) * sp.sin(2 * sp.pi * z)
    u, w = sp.diff(psi, z), -sp.diff(psi, x)
    p = sp.cos(sp.pi * x) * sp.cos(sp.pi * z)
    T = sp.Rational(1, 2) + sp.Rational(3, 10) * sp.sin(sp.pi * x) * sp.cos(sp.pi * z) + sp.Rational(1, 5) * z
    k = 1 + x * z / 2
    exx, ezz, exz = sp.diff(u, x), sp.diff(w, z), (sp.diff(u, z) + sp.diff(w, x)) / 2
    edot = sp.sqrt((exx ** 2 + ezz ** 2 + 2 * exz ** 2) / 2)
    m = (1 / sp.Float(NEXP) - 1) / 2
    eta = sp.exp(-sp.Float(GAMMA) * T) * (1 + (edot / E0) ** 2) ** m
    fx = -(sp.diff(2 * eta * exx, x) + sp.diff(2 * eta * exz, z)) + sp.diff(p, x)
    fz = -(sp.diff(2 * eta * exz, x) + sp.diff(2 * eta * ezz, z)) + sp.diff(p, z) - RA * T
    H = u * sp.diff(T, x) + w * sp.diff(T, z) - (sp.diff(k * sp.diff(T, x), x) + sp.diff(k * sp.diff(T, z), z))
    return sp.lambdify((x, z), [u, w, p, T, k, fx, fz, H], 'numpy')


EXACT = _exact()


def _ev(X, Z):
    return [np.broadcast_to(np.asarray(v, float), np.shape(X)) for v in EXACT(X, Z)]


def _solve(element, n, method='newton'):
    m = structured_mesh(n) if element == 'p2p1' else structured_quad_mesh(n)
    m.parent_cells = np.arange(m.ne)
    x, z = m.x[:, 0], m.x[:, 1]
    X, Z = m.xq[..., 0], m.xq[..., 1]
    uq, wq, pq, Tq, kq, fx, fz, Hq = _ev(X, Z)
    one = np.ones_like(X)
    cp = SteadyCoupledProblem(m, m, np.arange(m.nn), law, kq, one, Hq,
                              np.zeros((m.ne, m.cells.shape[1], 2)), buoyancy=(RA, (0.0, 1.0)),
                              body_force=np.stack([fx, fz], axis=-1))
    tol = 1e-12
    bnd = np.nonzero((x < tol) | (x > 1 - tol) | (z < tol) | (z > 1 - tol))[0]
    un, wn, pn, Tn, *_ = _ev(x, z)
    cp._add_bc(2 * bnd, un[bnd])
    cp._add_bc(2 * bnd + 1, wn[bnd])
    cp.pin_pressure(point=(0.0, 0.0), value=1.0)            # p(0, 0) = cos 0 cos 0
    cp.set_temperature_bc(bnd, Tn[bnd])
    x0 = np.zeros(cp.n)
    x0[cp.offT:] = 0.5                                       # cold start: u = 0, uniform T
    sol = cp.solve(x0, method=method, rtol=1e-10, linear_solver='direct')
    u, p, T = cp.split(sol)
    uh = m.at_quad(u)
    Th = m.at_quad(T)
    if element == 'p2p1':
        ph = np.einsum('qa,ea->eq', LQ, p[m.cells[:, :3]])
    else:
        ph = np.einsum('qa,ea->eq', q1_basis(QQ[:, 0], QQ[:, 1])[0], p[m.cells[:, :4]])
    w = m.wdet
    eu = np.sqrt((w * ((uh[..., 0] - uq) ** 2 + (uh[..., 1] - wq) ** 2)).sum())
    ep = np.sqrt((w * (ph - pq) ** 2).sum())
    eT = np.sqrt((w * (Th - Tq) ** 2).sum())
    return eu, ep, eT, dict(cp.stats)


def test_law_derivatives():
    T, e = np.array([0.2, 0.7]), np.array([0.3, 5.0])
    eta, s_e, s_T = law(T, e)
    h = 1e-6
    assert np.allclose(s_e, (np.log(law(T, e * (1 + h))[0]) - np.log(law(T, e * (1 - h))[0])) / (2 * h), rtol=1e-6)
    assert np.allclose(s_T, (np.log(law(T + h, e)[0]) - np.log(law(T - h, e)[0])) / (2 * h), rtol=1e-6)


@pytest.mark.parametrize('element', ['p2p1', 'q2q1'])
def test_coupled_mms_rates(element):
    res = [_solve(element, n) for n in (4, 8, 16)]
    e = np.array([r[:3] for r in res])
    rates = np.log2(e[:-1] / e[1:])
    print(element, 'errors (u, p, T)', e.tolist(), 'rates', rates.tolist(),
          'newton its', [r[3].get('newton_its') for r in res])
    assert rates[-1, 0] > 2.8 and rates[-1, 2] > 2.8    # velocity, temperature: h^3
    assert rates[-1, 1] > 1.8                             # pressure: h^2
    for r in res:                                         # Newton from a cold start
        assert r[3].get('newton_its', 0) <= 12


def test_coupled_mms_methods_agree():
    a = _solve('p2p1', 8, 'newton')
    b = _solve('p2p1', 8, 'picard-newton')
    assert np.allclose(a[:3], b[:3], rtol=1e-6)
