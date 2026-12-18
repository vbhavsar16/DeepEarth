"""Stokes with a variable viscosity against a manufactured solution.

Stream function psi = sin(a x) sin(b z) (a = pi, b = 2 pi), so the velocity
is divergence free; pressure p = cos(pi x) cos(pi z); viscosity
eta = exp(c x + d z), a factor 1000 across the box.  The body force
f = -div(2 eta e(u)) + grad p is written out by hand below (and checked
against sympy when it is installed).  Dirichlet velocity on the whole
boundary.  Taylor-Hood elements must converge at h^3 in velocity and h^2 in
pressure, on triangles (P2-P1) and quadrilaterals (Q2-Q1).
"""
import numpy as np
import pytest
from deepearth.benchmarks.freeslip_box import structured_mesh
from deepearth.quad import structured_quad_mesh, q1_basis, QPTS as QQ
from deepearth.fem import LQ
from deepearth.stokes import StokesProblem

A, B, C, D = np.pi, 2 * np.pi, np.log(10.0), np.log(100.0)


def manufactured(X, Z):
    """(u, w, p, eta, fx, fz) at the points (X, Z)."""
    Sa, Ca, Sb, Cb = np.sin(A * X), np.cos(A * X), np.sin(B * Z), np.cos(B * Z)
    u, w = B * Sa * Cb, -A * Ca * Sb
    exx = A * B * Ca * Cb                        # ezz = -exx
    exz = 0.5 * (A * A - B * B) * Sa * Sb
    exx_x, exx_z = -A * A * B * Sa * Cb, -A * B * B * Ca * Sb
    exz_x, exz_z = 0.5 * (A * A - B * B) * A * Ca * Sb, 0.5 * (A * A - B * B) * B * Sa * Cb
    eta = np.exp(C * X + D * Z)
    eta_x, eta_z = C * eta, D * eta
    p = np.cos(np.pi * X) * np.cos(np.pi * Z)
    p_x = -np.pi * np.sin(np.pi * X) * np.cos(np.pi * Z)
    p_z = -np.pi * np.cos(np.pi * X) * np.sin(np.pi * Z)
    fx = -2 * (eta_x * exx + eta * exx_x + eta_z * exz + eta * exz_z) + p_x
    fz = -2 * (eta_x * exz + eta * exz_x - eta_z * exx - eta * exx_z) + p_z
    return u, w, p, eta, fx, fz


def test_forcing_matches_sympy():
    sp = pytest.importorskip('sympy')
    x, z = sp.symbols('x z')
    psi = sp.sin(A * x) * sp.sin(B * z)
    u, w = sp.diff(psi, z), -sp.diff(psi, x)
    eta = sp.exp(C * x + D * z)
    p = sp.cos(sp.pi * x) * sp.cos(sp.pi * z)
    exx, ezz, exz = sp.diff(u, x), sp.diff(w, z), (sp.diff(u, z) + sp.diff(w, x)) / 2
    fx = -(sp.diff(2 * eta * exx, x) + sp.diff(2 * eta * exz, z)) + sp.diff(p, x)
    fz = -(sp.diff(2 * eta * exz, x) + sp.diff(2 * eta * ezz, z)) + sp.diff(p, z)
    f = sp.lambdify((x, z), [u, w, p, eta, fx, fz], 'numpy')
    rng = np.random.default_rng(0)
    X, Z = rng.random(50), rng.random(50)
    for got, want in zip(manufactured(X, Z), f(X, Z)):
        assert np.allclose(got, want, rtol=1e-12, atol=1e-9)


def _solve(element, n):
    m = structured_mesh(n) if element == 'p2p1' else structured_quad_mesh(n)
    x, z = m.x[:, 0], m.x[:, 1]
    tol = 1e-12
    bnd = np.nonzero((x < tol) | (x > 1 - tol) | (z < tol) | (z > 1 - tol))[0]
    ue, we, pe, *_ = manufactured(x, z)
    st = StokesProblem(m)
    st.set_velocity_bc(bnd, ue[bnd], we[bnd])
    st.set_pressure_bc(0, pe[0])
    X, Z = m.xq[..., 0], m.xq[..., 1]
    uqe, wqe, pqe, eta_q, fx, fz = manufactured(X, Z)
    u, p = st.solve(eta_q, np.stack([fx, fz], axis=-1), solver='direct')
    uq = m.at_quad(u)
    if element == 'p2p1':
        pq = np.einsum('qa,ea->eq', LQ, p[m.cells[:, :3]])
    else:
        pq = np.einsum('qa,ea->eq', q1_basis(QQ[:, 0], QQ[:, 1])[0], p[m.cells[:, :4]])
    w = m.wdet
    eu = np.sqrt((w * ((uq[..., 0] - uqe) ** 2 + (uq[..., 1] - wqe) ** 2)).sum())
    ep = np.sqrt((w * (pq - pqe) ** 2).sum())
    return eu, ep


@pytest.mark.parametrize('element', ['p2p1', 'q2q1'])
def test_variable_viscosity_rates(element):
    errs = np.array([_solve(element, n) for n in (8, 16, 32)])
    rates = np.log2(errs[:-1] / errs[1:])
    assert np.all(rates[:, 0] > 2.9), rates      # velocity h^3
    assert np.all(rates[:, 1] > 1.9), rates      # pressure h^2
    assert errs[-1, 0] < 3e-4
