"""Verification: Stokes P2-P1 against the analytic Batchelor corner flow.

The test domain is a quadrilateral cut out of the wedge away from the
singular corner, with the exact velocity imposed on every side and the
pressure pinned at one vertex.  Expected rates for Taylor-Hood P2-P1:
velocity L2 ~ h^3, pressure L2 ~ h^2.
"""
import numpy as np
from deepearth.meshing import polygon_mesh
from deepearth.stokes import StokesProblem
from deepearth.analytic import cornerflow

THETA0 = np.arctan(0.5)   # same dip as the Wilson & van Keken (2023) benchmark


def run(h, r1=1.0, r2=3.0):
    t = THETA0
    pts = [(r1, 0.0), (r2, 0.0), (r2 * np.cos(t), r2 * np.sin(t)), (r1 * np.cos(t), r1 * np.sin(t))]
    tm = polygon_mesh(pts, h)
    m = tm.mesh
    ux, uz, p = cornerflow.solution(m.x[:, 0], m.x[:, 1], t)
    st = StokesProblem(m)
    bn = tm.boundary_nodes('b0', 'b1', 'b2', 'b3')
    st.set_velocity_bc(bn, ux[bn], uz[bn])
    st.set_pressure_bc(0, p[0])
    u, ph = st.solve(np.ones((m.ne, 7)))
    # errors at quadrature points
    xq = m.xq
    uxe, uze, pe = cornerflow.solution(xq[..., 0], xq[..., 1], t)
    uq = m.at_quad(u)
    from deepearth.fem import LQ
    pq = np.einsum('qi,ei->eq', LQ, ph[m.cells[:, :3]])
    eu = np.sqrt(m.integrate((uq[..., 0] - uxe) ** 2 + (uq[..., 1] - uze) ** 2))
    # pressure is defined up to a constant: compare mean-free parts
    area = m.integrate(np.ones_like(pe))
    dp = (pq - pe) - m.integrate(pq - pe) / area
    ep = np.sqrt(m.integrate(dp ** 2))
    return eu, ep


def rates(hs, errs):
    return [np.log(errs[i] / errs[i + 1]) / np.log(hs[i] / hs[i + 1]) for i in range(len(hs) - 1)]


def test_cornerflow_convergence():
    hs = [0.4, 0.2, 0.1, 0.05]
    res = [run(h) for h in hs]
    ru = rates(hs, [r[0] for r in res])
    rp = rates(hs, [r[1] for r in res])
    print('velocity L2 errors', [r[0] for r in res], 'rates', ru)
    print('pressure L2 errors', [r[1] for r in res], 'rates', rp)
    assert ru[-1] > 2.7
    assert rp[-1] > 1.7


if __name__ == '__main__':
    test_cornerflow_convergence()
