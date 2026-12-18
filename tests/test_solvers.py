import numpy as np
import pytest
from deepearth.benchmarks import freeslip_box as fb


@pytest.mark.parametrize('kw', [dict(solver='direct'), dict(solver='iterative'),
                                dict(solver='iterative', velocity_pc='gamg', schur_pc='jacobi'),
                                dict(solver='iterative', krylov='gcr')])
def test_stokes_solvers_agree(kw):
    r = fb.run(16, **kw)
    assert r['solver'] == kw['solver']
    assert abs(r['err'] - 4.4e-5) < 5e-6           # same discretisation error for every solver


def test_tdep_iterative_matches_direct():
    E = np.log(1e4)
    eta = lambda X, Z: np.exp(E * (1 - (1 - Z + 0.1 * np.sin(np.pi * Z) * np.cos(np.pi * X))))
    a = fb.run(16, A=0.1, eta=eta, solver='direct', return_solution=True)
    b = fb.run(16, A=0.1, eta=eta, solver='iterative', return_solution=True)
    assert np.abs(a['u'] - b['u']).max() < 1e-6 * np.abs(a['u']).max()
    assert np.abs(a['p'] - b['p']).max() < 1e-5 * np.abs(a['p']).max()   # pin restored


def test_parallel_problem_matches_serial():
    from deepearth.parallel import ParallelStokesProblem
    m = fb.structured_mesh(12)
    x, z = m.x[:, 0], m.x[:, 1]
    st = ParallelStokesProblem(m)
    st.set_velocity_component_bc(np.nonzero((x < 1e-12) | (x > 1 - 1e-12))[0], 0, 0.0)
    st.set_velocity_component_bc(np.nonzero((z < 1e-12) | (z > 1 - 1e-12))[0], 1, 0.0)
    st.set_pressure_bc(0, 0.0)
    X, Z = m.xq[..., 0], m.xq[..., 1]
    f = np.stack([0 * X, 1e4 * np.sin(np.pi * Z) * np.cos(np.pi * X)], -1)
    u, p = st.solve(np.ones_like(X), f, solver='direct')
    r = fb.run(12, return_solution=True, solver='direct')
    assert np.allclose(u, r['u'], atol=1e-8 * np.abs(u).max())
    assert np.allclose(p, r['p'], atol=1e-8 * np.abs(p).max())


def test_coupled_block_iterative_matches_direct():
    from deepearth import rheology as R
    law = R.CitcomSDEPV(R.Constant(1.0), 100.0, 3.0)
    f = lambda T, e: law(T + 273.0, e)
    a = fb.run_nonlinear(8, f, method='newton', linear_solver='block-direct')
    b = fb.run_nonlinear(8, f, method='newton', linear_solver='block-iterative')
    assert np.abs(a['u'] - b['u']).max() < 1e-5 * np.abs(a['u']).max()


def test_coupled_linear_solve_has_an_absolute_floor():
    # A Krylov tolerance relative to an already tiny residual can sit below
    # round-off: without the absolute floor (1 % of the Newton target) the
    # linear solve stagnates and Newton is reported as failed one step from
    # convergence.  It happened on CI with some BLAS kernels at ksp_rtol 1e-6;
    # ksp_rtol 1e-13 makes it happen everywhere.
    from deepearth import rheology as R
    from deepearth.coupled import NonlinearSolveError
    law = R.CitcomSDEPV(R.Constant(1.0), 100.0, 3.0)
    f = lambda T, e: law(T + 273.0, e)
    a = fb.run_nonlinear(8, f, method='newton', linear_solver='block-direct')
    tight = {'ksp_rtol': 1e-13, 'ksp_max_it': 300}
    b = fb.run_nonlinear(8, f, method='newton', linear_solver='block-iterative', options=tight)
    assert np.abs(a['u'] - b['u']).max() < 1e-8 * np.abs(a['u']).max()
    with pytest.raises(NonlinearSolveError, match='DIVERGED_LINEAR_SOLVE'):   # a user's ksp_atol wins
        fb.run_nonlinear(8, f, method='newton', linear_solver='block-iterative',
                         options=dict(tight, ksp_atol=1e-30))


def test_auto_threshold_regular_vs_graded_meshes():
    from deepearth import solvers
    from deepearth.benchmarks.blankenbach import box_mesh
    assert solvers.is_regular(fb.structured_mesh(8))
    assert solvers.is_regular(box_mesh(8, 8, grading=0.5))         # cell heights within 3x
    assert not solvers.is_regular(box_mesh(16, 16, grading=0.9))   # ~19x
    n = 40_000
    assert solvers.choose('auto', n, gmg=True, regular=True) == 'iterative'
    assert solvers.choose('auto', n, gmg=True, regular=False) == 'direct'
    assert solvers.choose('auto', 150_000, gmg=True, regular=False) == 'direct'   # graded: MUMPS wins
    assert solvers.choose('auto', 250_000, gmg=True, regular=False) == 'iterative'
    assert solvers.choose('auto', n) == 'direct'
    assert solvers.choose('direct', 10**7, gmg=True, regular=True) == 'direct'
