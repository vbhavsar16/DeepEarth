"""Compiled assembly (deepearth/_c/kernels.c): the linear-time sparsity pattern, the
coupled Stokes-energy kernels and the direct writes into PETSc matrices must
reproduce the reference numpy code."""
import numpy as np
import pytest
from petsc4py import PETSc
from deepearth import ckernels, linalg

pytestmark = pytest.mark.skipif(not ckernels.available(), reason='no C compiler')


def _reference_pattern(fams, l2g, rowof):
    """CSR of my rows (columns sorted by global number) and entry slots, by sorting."""
    rows, cols = [], []
    for f in fams:
        nd = f.shape[1]
        rows.append(np.repeat(f[:, :, None], nd, axis=2).ravel())
        cols.append(np.repeat(f[:, None, :], nd, axis=1).ravel())
    r, c = np.concatenate(rows), np.concatenate(cols)
    mine = rowof[r] >= 0
    key = rowof[r[mine]] * (l2g.max() + 1) + l2g[c[mine]]
    uniq, inv = np.unique(key, return_inverse=True)
    perm = np.full(len(r), -1)
    perm[mine] = inv.ravel()
    nrows = rowof.max() + 1
    indptr = np.concatenate([[0], np.cumsum(np.bincount(uniq // (l2g.max() + 1), minlength=nrows))])
    return indptr, uniq % (l2g.max() + 1), perm


def test_csr_build_matches_sorting():
    rng = np.random.default_rng(1)
    nl = 200
    fams = [rng.integers(0, nl, (150, 7)), rng.integers(0, nl, (80, 3))]
    fams = [np.array([rng.permutation(np.unique(e))[:3] if len(np.unique(e)) >= 3 else e[:3] for e in f])
            if f.shape[1] == 3 else f for f in fams]
    l2g = rng.permutation(1000)[:nl]                    # global numbers, not contiguous
    rowof = np.full(nl, -1)
    mine = rng.random(nl) < 0.6                          # some rows belong to other processes
    order = np.argsort(l2g[mine])
    rowof[np.nonzero(mine)[0][order]] = np.arange(mine.sum())
    indptr, cg, cl, perm = ckernels.csr_build(fams, l2g, rowof, int(mine.sum()))
    ri, rc, rp = _reference_pattern(fams, l2g, rowof)
    assert np.array_equal(indptr, ri)
    assert np.array_equal(cg, rc)
    assert np.array_equal(l2g[cl], cg)
    assert np.array_equal(perm, rp)


@pytest.mark.parametrize('element', ['p2p1', 'q2q1'])
@pytest.mark.parametrize('theta', [1.0, 0.5])
def test_coupled_kernels_match_numpy(element, theta):
    from deepearth.benchmarks.blankenbach import Blankenbach
    b = Blankenbach('2a', n=6, element=element)
    cp = b.cp
    assert cp.use_c
    x = b.initial_state() + 1e-2 * np.random.default_rng(0).standard_normal(cp.n)
    cp._finalize_bcs()
    base = cp.viscosity

    def law(T, e):        # strain-rate and temperature dependent: Newton terms are non-zero
        eta, _, s_T = base(T, e)
        return eta * (1 + e ** 2) ** -0.3, -0.6 * e ** 2 / (1 + e ** 2), s_T * np.ones_like(T)
    cp.viscosity = law
    T_n = x[cp.offT:]
    cp._set_step(0.01, (1.5, -2.0, 0.5), (T_n, T_n), theta, x)
    out = {}
    for use_c in (False, True):
        cp.use_c = use_c
        st = cp._state(x)
        out[use_c, 'R'] = cp.residual_array(x, st)
        for newton in (False, True):
            if use_c:
                out[use_c, newton] = cp._jacobian_c(st, newton, True)
            else:
                Jw, Pw = cp._flow_blocks(st, newton, schur_mass=True)
                out[use_c, newton] = (cp.pattern.assemble_part(0, Jw) + cp.data_o,
                                      cp.pattern.assemble_part(0, Pw) + cp.data_o)
    cp._clear_step()

    def close(a, b):
        return np.abs(a - b).max() <= 1e-13 * np.abs(b).max()
    assert close(out[True, 'R'], out[False, 'R'])
    for newton in (False, True):
        assert close(out[True, newton][0], out[False, newton][0])
        assert close(out[True, newton][1], out[False, newton][1])


def test_csr_writer_direct_matches_setvalues():
    n = 50
    rng = np.random.default_rng(2)
    rows = [np.unique(np.concatenate([[i], rng.integers(0, n, 4)])) for i in range(n)]
    I = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(PETSc.IntType)
    J = np.concatenate(rows).astype(PETSc.IntType)
    mats = []
    for mode in ('auto', 'csr'):
        A = PETSc.Mat().createAIJ(size=(n, n), csr=(I, J, np.zeros(len(J))), comm=PETSc.COMM_SELF)
        A.assemble()
        w = linalg.CSRWriter(A, I, J, mode=mode)
        assert (w.parts is not None) == (mode == 'auto')
        for k in range(2):                       # refills overwrite, never add
            w.write(rng.random(len(J)) if k == 0 else np.arange(len(J), dtype=float))
        mats.append(A)
    assert np.array_equal(mats[0].getValuesCSR()[2], mats[1].getValuesCSR()[2])
    assert np.array_equal(mats[0].getValuesCSR()[2], np.arange(len(J)))


@pytest.mark.parametrize('element', ['p2', 'q2'])
def test_device_assembly_code_matches_host(element):
    """The GPU element code, compiled for the CPU (assembly='emulate'), gives
    the same matrices, right-hand side and solution as the CPU kernels,
    including the lifting of non-zero Dirichlet values and refills."""
    from deepearth import device
    from deepearth.benchmarks import freeslip_box as fb
    from deepearth.quad import structured_quad_mesh
    from deepearth.parallel import ParallelStokesProblem
    if device.backend('host') is None:
        pytest.skip(device.ERRORS.get('host'))
    m = (fb.structured_mesh if element == 'p2' else structured_quad_mesh)(8)
    X, Z = m.xq[..., 0], m.xq[..., 1]
    f = np.stack([0 * X, np.sin(np.pi * Z) * np.cos(np.pi * X)], -1)
    res = {}
    for asm in ('host', 'emulate'):
        st = ParallelStokesProblem(m, assembly=asm)
        x, z = m.x[:, 0], m.x[:, 1]
        st.set_velocity_component_bc(np.nonzero(x < 1e-12)[0], 0, 0.0)
        st.set_velocity_component_bc(np.nonzero(x > 1 - 1e-12)[0], 0, 0.25)
        st.set_velocity_component_bc(np.nonzero((z < 1e-12) | (z > 1 - 1e-12))[0], 1, 0.0)
        st.set_pressure_bc(0, 0.0)
        st.solve(np.exp(X + Z), f, solver='direct')
        u, p = st.solve(np.exp(3 * X), f, solver='direct')          # refill of the same matrices
        A, P, b = st.assemble(np.exp(3 * X), f)
        res[asm] = (A.getValuesCSR()[2].copy(), P.getValuesCSR()[2].copy(), b.getArray().copy(), u)
        assert (st._dasm is not None) == (asm == 'emulate')
    for a, h in zip(res['emulate'], res['host']):
        assert np.abs(a - h).max() <= 1e-12 * max(np.abs(h).max(), 1.0)


MPI_SCRIPT = '''
import numpy as np
from petsc4py import PETSc
from deepearth.parallel import ParallelStokesProblem
from deepearth.benchmarks import freeslip_box as fb
m = fb.structured_mesh(10)
X, Z = m.xq[..., 0], m.xq[..., 1]
f = np.stack([0 * X, np.sin(np.pi * Z) * np.cos(np.pi * X)], -1)
out = []
for asm in ('host', 'emulate'):
    st = ParallelStokesProblem(m, assembly=asm)
    x, z = m.x[:, 0], m.x[:, 1]
    st.set_velocity_component_bc(np.nonzero(x < 1e-12)[0], 0, 0.0)
    st.set_velocity_component_bc(np.nonzero(x > 1 - 1e-12)[0], 0, 0.25)
    st.set_velocity_component_bc(np.nonzero((z < 1e-12) | (z > 1 - 1e-12))[0], 1, 0.0)
    st.set_pressure_bc(0, 0.0)
    st.solve(np.exp(X + Z), f, solver='direct')
    u, p = st.solve(np.exp(3 * X), f, solver='direct')
    out.append(u)
from deepearth.distributed import allreduce_max
d, scale = allreduce_max([float(np.abs(out[0] - out[1]).max()), float(np.abs(out[0]).max())], PETSc.COMM_WORLD)
if PETSc.COMM_WORLD.rank == 0:
    print('RESULT', d, scale, flush=True)
'''


def test_device_assembly_code_matches_host_mpi(tmp_path):
    from deepearth import device
    from test_distributed import _mpi
    if device.backend('host') is None:
        pytest.skip(device.ERRORS.get('host'))
    script = tmp_path / 'dev.py'
    script.write_text(MPI_SCRIPT)
    line = [s.split() for s in _mpi(3, [str(script)]).splitlines() if s.startswith('RESULT ')][0]
    d, scale = float(line[1]), float(line[2])
    assert scale > 0.1
    assert d <= 1e-12 * max(scale, 1.0)


def test_compiled_bc_masks_and_pressure_block_match_numpy():
    """bc_classify / csr_subblock (C) give exactly the numpy bookkeeping."""
    import numpy as np
    from deepearth import ckernels
    from deepearth.parallel import ParallelStokesProblem
    from deepearth.benchmarks import freeslip_box as fb
    from deepearth.quad import structured_quad_mesh
    if not ckernels.available():
        return
    for mk in (fb.structured_mesh, structured_quad_mesh):
        m = mk(12)
        x, z = m.x[:, 0], m.x[:, 1]
        st = ParallelStokesProblem(m)
        st.set_velocity_component_bc(np.nonzero((x < 1e-12) | (x > 1 - 1e-12))[0], 0, 0.0)
        st.set_velocity_component_bc(np.nonzero((z < 1e-12) | (z > 1 - 1e-12))[0], 1, 0.0)
        st.set_pressure_bc(0, 0.0)
        st._pattern()
        if st._csr[0].dtype != np.int32:          # PETSc with 64-bit indices: numpy path only
            return
        d, _ = st._unique_bcs()
        fast = st._bc_masks(d)
        st._bcm = {}
        orig = ckernels.bc_classify
        ckernels.bc_classify = lambda *a: None
        try:
            slow = st._bc_masks(d)
        finally:
            ckernels.bc_classify = orig
        for k in ('kill', 'diag', 'lift', 'lift_rows', 'lift_cols', 'rows'):
            assert np.array_equal(np.asarray(fast[k]), np.asarray(slow[k])), k
        pf, (If, Jf) = st._ppattern(), st._pcsr
        st._pcsr = None
        orig = ckernels.csr_subblock
        ckernels.csr_subblock = lambda *a: None
        try:
            ps = st._ppattern()
        finally:
            ckernels.csr_subblock = orig
        assert np.array_equal(pf, ps)
        assert np.array_equal(If, st._pcsr[0]) and np.array_equal(Jf, st._pcsr[1])
