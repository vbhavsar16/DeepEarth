"""Q2-Q1 quads, geometric multigrid, compiled assembly, preconditioner reuse
and the GPU code path (exercised with a CPU matrix type)."""
import numpy as np
import pytest
from deepearth.benchmarks import freeslip_box as fb
from deepearth.quad import structured_quad_mesh
from deepearth.gmg import structured_hierarchy
from deepearth import parallel


def box(m, hierarchy=None, device=None):
    st = parallel.ParallelStokesProblem(m, hierarchy=hierarchy, device=device)
    x, z = m.x[:, 0], m.x[:, 1]
    st.set_velocity_component_bc(np.nonzero((x < 1e-12) | (x > 1 - 1e-12))[0], 0, 0.0)
    st.set_velocity_component_bc(np.nonzero((z < 1e-12) | (z > 1 - 1e-12))[0], 1, 0.0)
    st.set_pressure_bc(0, 0.0)
    X, Z = m.xq[..., 0], m.xq[..., 1]
    f = np.stack([0 * X, 1e4 * np.sin(np.pi * Z) * np.cos(np.pi * X)], -1)
    return st, np.ones_like(X), f


def rel_err(m, u):
    w = m.evaluate(u, m.x[:m.nv])
    ex = np.column_stack(fb.exact(m.x[:m.nv, 0], m.x[:m.nv, 1], 1e4, 1.0, 1.0)[:2])
    return np.abs(w - ex).max() / np.abs(ex).max()


@pytest.mark.parametrize('mk', [fb.structured_mesh, structured_quad_mesh])
def test_gmg_matches_direct(mk):
    H = structured_hierarchy(16, mk)
    st, eta, f = box(H[-1], H)
    ud, pd = st.solve(eta, f, solver='direct')
    ug, pg = st.solve(eta, f, solver='iterative', velocity_pc='gmg')
    assert st.last_its < 40
    assert np.abs(ud - ug).max() < 1e-6 * np.abs(ud).max()
    assert np.abs(pd - pg).max() < 1e-5 * np.abs(pd).max()


def test_q2_converges_at_third_order():
    e = []
    for n in (8, 16):
        m = structured_quad_mesh(n)
        st, eta, f = box(m)
        e.append(rel_err(m, st.solve(eta, f, solver='direct')[0]))
    assert e[0] / e[1] > 6                     # >= O(h^3) (nodal values superconverge)


def test_numpy_and_compiled_assembly_agree():
    m = fb.structured_mesh(8)
    st, eta, f = box(m)
    if not st._fast():
        pytest.skip('no C compiler')
    A1, P1, b1 = st.assemble(eta, f)
    a1, bb1 = A1.copy(), b1.getArray().copy()
    st2, _, _ = box(m)
    st2.force_numpy = True
    assert not st2._fast()
    A2, P2, b2 = st2.assemble(eta, f)
    a1.axpy(-1.0, A2)
    assert a1.norm() < 1e-10 * A2.norm()
    assert np.allclose(bb1, b2.getArray())


def test_pc_reuse_modes_same_answer():
    H = structured_hierarchy(16, fb.structured_mesh)
    st, eta, f = box(H[-1], H)
    ref, _ = st.solve(eta, f, solver='direct')
    for mode in ('never', 'always', 'adaptive', 2):
        for s in (1.0, 1.1):                       # second solve may reuse the PC
            u, _ = st.solve(s * eta, f, solver='iterative', pc_reuse=mode)
        assert np.abs(u - ref / 1.1).max() < 1e-6 * np.abs(ref).max()


def test_device_code_path(monkeypatch):
    """The GPU path (in-place matrix conversion, GMG prolongations, GPU defaults)
    with a CPU matrix type standing in for aijcusparse."""
    monkeypatch.setitem(parallel.GPU_MAT_TYPES, 'cuda', 'aijcrl')
    H = structured_hierarchy(16, fb.structured_mesh)
    st, eta, f = box(H[-1], H, device='cuda')
    u, p = st.solve(eta, f)                         # auto -> iterative on a device
    assert st.last_solver == 'iterative' and st._A.getType().endswith('aijcrl')
    st2, _, _ = box(H[-1])
    ref, _ = st2.solve(eta, f, solver='direct')
    assert np.abs(u - ref).max() < 1e-6 * np.abs(ref).max()


def test_auto_nonlinear_uses_newton_on_powerlaw_box():
    from deepearth import rheology as R
    S = R.CitcomSDEPV(R.Constant(1.0), 100.0, 3.0)
    r = fb.run_nonlinear(8, lambda T, e: S(T + 273.0, e), method='auto', rtol=1e-8)
    assert r['stats']['fallback'] is False and r['stats']['picard_its'] == 0


def test_auto_nonlinear_falls_back(monkeypatch):
    """A Newton phase that fails must restart with picard-newton and converge."""
    from deepearth import rheology as R
    from deepearth import coupled
    S = R.CitcomSDEPV(R.Constant(1.0), 100.0, 3.0)
    law = lambda T, e: S(T + 273.0, e)
    orig = coupled.SteadyCoupledProblem._phase
    calls = []

    def phase(self, x, newton, fatol, max_it, ls, stall=None):
        calls.append(newton)
        if newton and len(calls) == 1:
            return x, False                       # first Newton attempt "fails"
        return orig(self, x, newton, fatol, max_it, ls, stall)
    monkeypatch.setattr(coupled.SteadyCoupledProblem, '_phase', phase)
    r = fb.run_nonlinear(8, law, method='auto', rtol=1e-8)
    assert r['stats']['fallback'] is True and r['stats']['picard_its'] > 0
    assert calls[:3] == [True, False, True]


def test_dmplex_refinement_keeps_tags_and_nesting():
    from deepearth.meshing import polygon_mesh
    from deepearth.refine import refine_hierarchy
    tm = polygon_mesh([(0, 0), (2, 0), (2, 1), (0, 1)], 0.3)
    L = refine_hierarchy(tm, 2)
    assert [l.mesh.ne for l in L] == [tm.mesh.ne * 4 ** k for k in range(3)]
    for name, e in tm.boundaries.items():
        assert len(L[2].boundaries[name]) == 4 * len(e)
        x = L[2].mesh.x[L[2].boundary_nodes(name)]
        x0 = tm.mesh.x[tm.boundary_nodes(name)]
        assert np.allclose(np.ptp(x, 0), np.ptp(x0, 0))     # same straight side
    assert np.isclose(L[2].mesh.wdet.sum(), 2.0)
    coarse = set(map(tuple, np.round(tm.mesh.x[:tm.mesh.nv], 12)))
    assert coarse <= set(map(tuple, np.round(L[2].mesh.x[:L[2].mesh.nv], 12)))   # nested


def test_gmg_on_refined_unstructured_mesh():
    from deepearth.meshing import polygon_mesh
    from deepearth.refine import refine_hierarchy
    L = refine_hierarchy(polygon_mesh([(0, 0), (1, 0), (1, 1), (0, 1)], 0.25), 2)
    st, eta, f = box(L[-1].mesh, [l.mesh for l in L])
    ud, _ = st.solve(eta, f, solver='direct')
    ug, _ = st.solve(eta, f, solver='iterative', velocity_pc='gmg')
    assert st.last_its < 40
    assert np.abs(ud - ug).max() < 1e-6 * np.abs(ud).max()


def test_schur_split_same_on_every_path():
    """Serial, compiled and numpy-fallback solvers build the same Schur
    preconditioner: A preconditions itself (PCFIELDSPLIT takes B from the
    preconditioning matrix) and the pressure mass matrix the Schur complement.
    A preconditioning matrix with zeroed B blocks needs ~1.6x the iterations."""
    from deepearth.stokes import StokesProblem
    m = fb.structured_mesh(16)
    st, eta, f = box(m)
    if not st._fast():
        pytest.skip('no C compiler')
    st.solve(eta, f, solver='iterative', velocity_pc='hypre')
    its = [st.last_its]
    st2, _, _ = box(m)
    st2.force_numpy = True
    st2.solve(eta, f, solver='iterative', velocity_pc='hypre')
    its.append(st2.last_its)
    x, z = m.x[:, 0], m.x[:, 1]
    s = StokesProblem(m)
    s.set_velocity_component_bc(np.nonzero((x < 1e-12) | (x > 1 - 1e-12))[0], 0, 0.0)
    s.set_velocity_component_bc(np.nonzero((z < 1e-12) | (z > 1 - 1e-12))[0], 1, 0.0)
    s.set_pressure_bc(0, 0.0)
    s.solve(eta, f, solver='iterative', velocity_pc='hypre')
    its.append(s.last_its)
    assert max(its) - min(its) <= 1, its
    assert max(its) <= 15, its


@pytest.mark.parametrize('kind', ['p2', 'q2'])
def test_compiled_point_location_matches_numpy(kind, monkeypatch):
    """The compiled bucket search finds a containing cell wherever the
    numpy/matplotlib fallback does (and boundary points that round-off puts
    just outside for matplotlib), with reference coordinates that map back
    to the point, and -1 well outside."""
    from deepearth import ckernels
    from deepearth.meshing import polygon_mesh
    if not ckernels.available():
        pytest.skip('no compiler')
    if kind == 'p2':
        m = polygon_mesh([(0, 0), (2, 0), (2.5, 1), (0, 1.2)], 0.15).mesh      # unstructured
    else:
        m = structured_quad_mesh(12)
        m.x[:, 0] += 0.05 * np.sin(np.pi * m.x[:, 1]) * m.x[:, 0] * (1 - m.x[:, 0])   # skewed quads
    rng = np.random.default_rng(1)
    pts = np.concatenate([m.x, rng.uniform(-0.3, 2.6, (400, 2))])
    c, s, t = m.locate(pts)
    monkeypatch.setattr(ckernels, 'cell_locate', lambda *a, **k: None)
    for a in ('_finder', '_tri', '_bins'):
        if hasattr(m, a):
            delattr(m, a)
    c0, s0, t0 = m.locate(pts)
    assert np.all(c[c0 >= 0] >= 0)
    ok = c >= 0
    far = np.all((pts < -0.01) | (pts > 2.51), axis=1)
    assert np.all(c[far] == -1)
    # a point on a shared edge may be found in either cell: compare positions
    if kind == 'p2':
        X = lambda cc, ss, tt: (m.x[m.cells[cc, 0]] + ss[:, None] * (m.x[m.cells[cc, 1]] - m.x[m.cells[cc, 0]])
                                + tt[:, None] * (m.x[m.cells[cc, 2]] - m.x[m.cells[cc, 0]]))
    else:
        from deepearth.quad import q1_basis
        X = lambda cc, ss, tt: np.einsum('na,nai->ni', q1_basis(ss, tt)[0], m.x[m.cells[cc, :4]])
    assert np.allclose(X(c[ok], s[ok], t[ok]), pts[ok], atol=1e-12)
    ok0 = c0 >= 0
    assert np.allclose(X(c0[ok0], s0[ok0], t0[ok0]), pts[ok0], atol=1e-12)
