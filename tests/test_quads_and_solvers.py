"""Unstructured quadrilaterals, nested quad hierarchies, geometric multigrid
and the GPU path inside the coupled solver, and the nonlinear fallbacks."""
import numpy as np
import pytest


def _distorted_quad_mesh(n=12, seed=1):
    from deepearth.quad import Q2Mesh, structured_quad_mesh
    m = structured_quad_mesh(n)
    rng = np.random.default_rng(seed)
    vx = m.x[:m.nv].copy()
    inner = np.all((vx > 1e-9) & (vx < 1 - 1e-9), axis=1)
    vx[inner] += rng.uniform(-0.25, 0.25, (inner.sum(), 2)) / n      # convex, non-affine cells
    vx[:, 0] += 0.3 * vx[:, 1]                                       # and sheared
    return Q2Mesh(vx, m.cells[:, :4])


def test_quad_locate_and_evaluate_on_distorted_mesh():
    m = _distorted_quad_mesh()
    rng = np.random.default_rng(2)
    # random points inside random cells, from random reference coordinates
    cells = rng.integers(0, m.ne, 4000)
    st = rng.uniform(0.02, 0.98, (4000, 2))
    from deepearth.quad import q1_basis
    N, _ = q1_basis(st[:, 0], st[:, 1])
    pts = np.einsum('na,nai->ni', N, m.x[m.cells[cells, :4]])
    found, s, t = m.locate(pts)
    assert np.all(found >= 0)
    assert np.array_equal(found, cells)
    assert np.allclose(np.column_stack([s, t]), st, atol=1e-10)
    # a linear field in x is exact in Q2 on any (bilinear) quadrilateral
    f = 2.0 + 3.0 * m.x[:, 0] - m.x[:, 1]
    assert np.allclose(m.evaluate(f, pts), 2.0 + 3.0 * pts[:, 0] - pts[:, 1], atol=1e-12)
    with pytest.raises(ValueError):
        m.evaluate(f, np.array([[5.0, 5.0]]))


def test_q2_submesh_node_map():
    m = _distorted_quad_mesh(8)
    mask = m.x[m.cells[:, 8], 0] < 0.6
    sub, nm = m.submesh(mask)
    assert sub.ne == mask.sum()
    assert np.allclose(sub.x, m.x[nm])
    assert np.array_equal(nm[sub.cells], m.cells[mask])


def test_refine_hierarchy_quads_matches_structured():
    from deepearth.benchmarks.freeslip_box import tagged_box
    from deepearth.quad import Q2Mesh
    from deepearth.refine import refine_hierarchy
    lv = refine_hierarchy(tagged_box(4, 'q2q1'), 2)
    fine, ref = lv[-1], tagged_box(16, 'q2q1')
    assert isinstance(fine.mesh, Q2Mesh)
    assert fine.mesh.ne == ref.mesh.ne and fine.mesh.nn == ref.mesh.nn
    key = lambda x: np.lexsort(np.round(x, 12).T)          # same node set
    assert np.allclose(fine.mesh.x[key(fine.mesh.x)], ref.mesh.x[key(ref.mesh.x)])
    assert len(fine.boundaries['top']) == 16
    assert np.allclose(fine.mesh.x[np.unique(fine.boundaries['top'])][:, 1], 1.0)


def test_slab_quads_agree_with_triangles():
    from deepearth.benchmarks.wvk2023 import KinematicSlabModel, REFERENCE
    d = {el: KinematicSlabModel(case=1, fm=2.0, verbose=False, element=el).run() for el in ('p2p1', 'q2q1')}
    for k in ('T200_100', 'Ts', 'Tw'):
        assert abs(d['q2q1'][k] - d['p2p1'][k]) < 0.5, k
        assert abs(d['q2q1'][k] - REFERENCE[1][k]) < 1.0, k
    assert d['q2q1']['Vrms'] == pytest.approx(d['p2p1']['Vrms'], rel=1e-3)


def test_slab_quads_refined_with_multigrid():
    """q2q1 with a DMPlex-refined hierarchy: GMG inside the coupled solver
    gives the direct solver's answer."""
    from deepearth.benchmarks.wvk2023 import KinematicSlabModel
    ref = KinematicSlabModel(case=1, fm=4.0, nref=1, verbose=False, element='q2q1')
    assert ref.levels[0].mesh.npl == 4
    a = ref.run()
    b = KinematicSlabModel(case=1, fm=4.0, nref=1, verbose=False, element='q2q1').run(
        linear_solver='block-iterative', velocity_pc='gmg')
    for k in ('T200_100', 'Ts', 'Tw', 'Vrms'):
        assert b[k] == pytest.approx(a[k], rel=1e-6), k


def _powerlaw(T, e):
    eta = 1 / (1 / (np.maximum(e, 1e-12) / 100.0) ** (-2 / 3) + 1e-3)
    return eta, -2 / 3 * (1 - eta * 1e-3), 0 * eta


def _vrms(r):
    m = r['mesh']
    return np.sqrt(m.integrate(np.sum(m.at_quad(r['u']) ** 2, -1)))


@pytest.mark.parametrize('element', ['p2p1', 'q2q1'])
def test_coupled_gmg_matches_direct(element):
    from deepearth.benchmarks.freeslip_box import run_nonlinear, structured_mesh
    from deepearth.gmg import structured_hierarchy
    from deepearth.quad import structured_quad_mesh
    mk = structured_quad_mesh if element == 'q2q1' else structured_mesh
    ref = run_nonlinear(16, _powerlaw, A=0.1, rtol=1e-10, element=element)
    r = run_nonlinear(16, _powerlaw, A=0.1, rtol=1e-10, element=element, linear_solver='block-iterative',
                      hierarchy=structured_hierarchy(16, mk))
    assert r['stats']['velocity_pc'] == 'gmg'
    assert _vrms(r) == pytest.approx(_vrms(ref), rel=1e-7)
    with pytest.raises(ValueError):
        run_nonlinear(8, _powerlaw, linear_solver='block-iterative', velocity_pc='gmg')


def test_coupled_device_path(monkeypatch):
    """The GPU code path (matrix conversion, device vectors, GPU preset) with
    a CPU stand-in for the device matrix type; a real GPU run is in docs/gpu.md."""
    import deepearth.parallel as P
    from deepearth.benchmarks.freeslip_box import run_nonlinear, structured_mesh
    from deepearth.gmg import structured_hierarchy
    monkeypatch.setitem(P.GPU_MAT_TYPES, 'cuda', 'aij')
    ref = _vrms(run_nonlinear(16, _powerlaw, A=0.1, rtol=1e-10))
    r = run_nonlinear(16, _powerlaw, A=0.1, rtol=1e-10, linear_solver='auto', device='cuda')
    assert (r['stats']['device'], r['stats']['linear_solver'], r['stats']['velocity_pc']) == \
        ('cuda', 'iterative', 'gamg')
    assert _vrms(r) == pytest.approx(ref, rel=1e-6)
    r = run_nonlinear(16, _powerlaw, A=0.1, rtol=1e-10, linear_solver='auto', device='cuda',
                      hierarchy=structured_hierarchy(16, structured_mesh))
    assert r['stats']['velocity_pc'] == 'gmg'
    assert _vrms(r) == pytest.approx(ref, rel=1e-6)
    with pytest.raises(ValueError):
        run_nonlinear(8, _powerlaw, device='tpu')


def test_auto_falls_back_to_relaxed_segregated_picard():
    """On a mesh too coarse for coupled Newton or Picard from the isoviscous
    guess, auto still converges (under-relaxed segregated Picard, then
    Newton) to the solution that relaxed Picard alone finds."""
    from deepearth.benchmarks.wvk2023 import KinematicSlabModel
    m = KinematicSlabModel(case=2, fm=8.0, verbose=False)
    d = m.run()
    assert m.nl_stats['fallback'] == 'picard-split'
    ref = KinematicSlabModel(case=2, fm=8.0, verbose=False).run(nonlinear_solver='picard-split',
                                                                picard_relax=0.5, rtol=1e-9, max_it=400)
    for k in ('T200_100', 'Ts', 'Tw', 'Vrms'):
        assert d[k] == pytest.approx(ref[k], rel=1e-5), k
