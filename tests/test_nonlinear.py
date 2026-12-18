"""Verification of the nonlinear (SNES) solver.

1. The analytic Jacobian (Newton: strain-rate weakening, d eta/dT and the
   u.grad T coupling) matches a finite-difference derivative of the residual.
2. On the dislocation-creep benchmark (case 2, coarse mesh) every nonlinear
   solver choice converges to the same answer as the original segregated
   Picard loop.
"""
import numpy as np
import pytest

from deepearth.benchmarks.wvk2023 import KinematicSlabModel
from deepearth.fem import NQ


def _setup(fm):
    m = KinematicSlabModel(case=2, fm=fm, verbose=False)
    m.solve_slab()
    st = m._wedge_problem()
    u, p = st.solve(np.ones((m.wedge.ne, len(NQ))))
    T = m.solve_heat(u)
    cp = m.coupled_problem()
    cp._finalize_bcs()
    x = np.concatenate([u.ravel(), p, T])
    return m, cp, x


def test_jacobian_matches_finite_differences():
    import scipy.sparse as sp
    m, cp, x = _setup(6.0)
    rng = np.random.default_rng(0)
    x[:cp.offT] *= 1 + 0.1 * rng.standard_normal(cp.offT)   # away from the isoviscous state
    x[cp._bcd] = cp._bcv
    st = cp._state(x)
    Jw, _ = cp._flow_blocks(st, newton=True)
    data = cp.pattern.assemble_part(0, Jw) + cp.data_o
    data, _ = cp.pattern.apply_dirichlet(data)
    J = sp.csr_matrix((data, cp.pattern.cols, cp.pattern.indptr), shape=(cp.n, cp.n))
    dx = rng.standard_normal(cp.n)
    dx[cp._bcd] = 0
    h = 1e-6
    fd = (cp.residual_array(x + h * dx) - cp.residual_array(x - h * dx)) / (2 * h)
    assert np.linalg.norm(fd - J @ dx) / np.linalg.norm(fd) < 1e-7


def test_residual_is_picard_operator():
    """R(x) = K_picard(x) x - f, checked by assembling K_picard."""
    import scipy.sparse as sp
    m, cp, x = _setup(6.0)
    x[cp._bcd] = cp._bcv
    st = cp._state(x)
    Kw, _ = cp._flow_blocks(st, newton=False)
    # remove the (exact) u.grad T derivative block to get the Picard operator
    Kw[:, 15:, :12] = 0.0
    data = cp.pattern.assemble_part(0, Kw) + cp.data_o
    K = sp.csr_matrix((data, cp.pattern.cols, cp.pattern.indptr), shape=(cp.n, cp.n))
    f = cp.pattern.assemble_vector([np.concatenate([np.zeros((m.wedge.ne, 15)), cp.fw], 1), cp.fo])
    R = K @ x - f
    R[cp._bcd] = 0.0
    assert np.allclose(R, cp.residual_array(x), rtol=0, atol=1e-9 * np.abs(R).max())


# Pure 'newton' from the isoviscous initial guess is outside Newton's basin
# of attraction for n = 3.5 creep (the line search stalls); it is meant for
# restarts from a nearby solution, so it is not tested from a cold start.
@pytest.mark.parametrize('method', ['picard-newton', 'picard'])
def test_case2_solvers_agree(method):
    ref = KinematicSlabModel(case=2, fm=4.0, verbose=False).run(nonlinear_solver='picard-split', rtol=1e-8)
    d = KinematicSlabModel(case=2, fm=4.0, verbose=False).run(nonlinear_solver=method, max_it=200)
    for k in ['T200_100', 'Ts', 'Tw']:
        assert abs(d[k] - ref[k]) < 0.02, (k, d[k], ref[k])
    assert abs(d['Vrms'] - ref['Vrms']) < 0.002
