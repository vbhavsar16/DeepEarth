"""Verification: P2 advection-diffusion by the method of manufactured solutions.

T = sin(pi x) cos(pi z) + x z on the unit square, with a divergence-free
rotational velocity, variable conductivity and heat source chosen so that T
is the exact solution.  Expected L2 rate for P2: h^3.
"""
import numpy as np
from deepearth.meshing import polygon_mesh
from deepearth.heat import HeatProblem

PI = np.pi
VMAG = 20.0   # moderately advection-dominated (cell Peclet ~ 1 at the finest mesh)


def exact(x, z):
    return np.sin(PI * x) * np.cos(PI * z) + x * z


def grad_exact(x, z):
    return (PI * np.cos(PI * x) * np.cos(PI * z) + z, -PI * np.sin(PI * x) * np.sin(PI * z) + x)


def vel(x, z):
    # psi = sin(pi x) sin(pi z): u = dpsi/dz, w = -dpsi/dx  (divergence free)
    return VMAG * np.sin(PI * x) * np.cos(PI * z), -VMAG * np.cos(PI * x) * np.sin(PI * z)


def kfun(x, z):
    return 1.0 + 0.5 * x * z


def source(x, z):
    # H = v.grad T - div(k grad T)
    tx, tz = grad_exact(x, z)
    txx = -PI ** 2 * np.sin(PI * x) * np.cos(PI * z)
    tzz = -PI ** 2 * np.sin(PI * x) * np.cos(PI * z)
    k = kfun(x, z)
    kx, kz = 0.5 * z, 0.5 * x
    u, w = vel(x, z)
    return u * tx + w * tz - (k * (txx + tzz) + kx * tx + kz * tz)


def run(h):
    tm = polygon_mesh([(0, 0), (1, 0), (1, 1), (0, 1)], h)
    m = tm.mesh
    hp = HeatProblem(m)
    bn = tm.boundary_nodes('b0', 'b1', 'b2', 'b3')
    hp.set_bc(bn, exact(m.x[bn, 0], m.x[bn, 1]))
    X, Z = m.xq[..., 0], m.xq[..., 1]
    v_q = np.stack(vel(X, Z), axis=-1)
    T = hp.solve(kfun(X, Z), np.ones_like(X), v_q, source(X, Z))
    err = np.sqrt(m.integrate((m.at_quad(T) - exact(X, Z)) ** 2))
    return err


def test_heat_mms():
    hs = [0.2, 0.1, 0.05, 0.025]
    errs = [run(h) for h in hs]
    rates = [np.log(errs[i] / errs[i + 1]) / np.log(2) for i in range(len(hs) - 1)]
    print('T L2 errors', errs, 'rates', rates)
    assert rates[-1] > 2.7


if __name__ == '__main__':
    test_heat_mms()
