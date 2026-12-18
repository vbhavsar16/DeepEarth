"""Thin layer between the numpy element kernels and PETSc objects.

Everything here is serial-safe and written so the same calls work once the
matrix is distributed (rows are inserted through COO, Dirichlet rows are
eliminated with MatZeroRowsColumns, solvers are configured through the
PETSc options database so any KSP/PC combination can be chosen at run time).
"""
import numpy as np
from petsc4py import PETSc


def release_garbage(comm=None):
    """Free PETSc objects that Python has already dropped.

    petsc4py does not destroy an object on a parallel communicator when Python
    collects it (that could deadlock); it parks it until garbage_cleanup is
    called, collectively.  Without that, every Stokes problem built in one
    process (a resolution sweep, say) keeps its matrices, about 0.4 GB at
    150k unknowns, and a GPU runs out of memory.  Collective on ``comm``."""
    import gc
    gc.collect()
    if hasattr(PETSc, 'garbage_cleanup'):
        PETSc.garbage_cleanup(comm if comm is not None else PETSc.COMM_WORLD)


def coo_matrix(rows, cols, vals, n, comm=PETSc.COMM_SELF):
    """Assemble a square AIJ matrix from (possibly repeated) COO triplets.

    Duplicates are summed with scipy.sparse and the CSR arrays handed to
    PETSc (works on all petsc4py versions; newer ones also offer
    Mat.setValuesCOO, which we can switch to for distributed assembly).
    """
    import scipy.sparse as sps
    S = sps.coo_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n)).tocsr()
    S.sum_duplicates()
    S.sort_indices()
    A = PETSc.Mat().createAIJ(size=(n, n),
                              csr=(S.indptr.astype(PETSc.IntType), S.indices.astype(PETSc.IntType),
                                   S.data.astype(PETSc.ScalarType)), comm=comm)
    A.assemble()
    return A


def vec_from_array(a, comm=PETSc.COMM_SELF):
    v = PETSc.Vec().createSeq(len(a), comm=comm)
    v.setArray(np.asarray(a, dtype=PETSc.ScalarType))
    return v


def apply_dirichlet(A, b, dofs, values):
    """Impose u[dofs] = values symmetrically (rows and columns zeroed)."""
    dofs = np.asarray(dofs, dtype=PETSc.IntType)
    x = b.duplicate()
    x.set(0.0)
    if len(dofs):
        x.getArray()[dofs] = values
    A.zeroRowsColumns(dofs, diag=1.0, x=x, b=b)
    return A, b


_INSERTED = {}


def clear_options(prefix, defaults=None):
    """Remove the defaults make_ksp put in the options database for ``prefix``
    (user-set options are never touched), so the next solve can choose
    different defaults."""
    opts = PETSc.Options()
    for key in _INSERTED.pop(prefix, []):
        opts.delValue(key)


def make_ksp(A, prefix, defaults, P=None):
    """Create a KSP with a set of default options that the user can override
    on the command line / options database (e.g. -stokes_ksp_type gmres)."""
    opts = PETSc.Options()
    inserted = _INSERTED.setdefault(prefix, [])
    for k, v in defaults.items():
        key = prefix + k
        if not opts.hasName(key):
            opts.setValue(key, v)
            inserted.append(key)
    ksp = PETSc.KSP().create(comm=A.getComm())
    ksp.setOptionsPrefix(prefix)
    ksp.setOperators(A, A if P is None else P)
    ksp.setFromOptions()
    return ksp


# PC_FIELDSPLIT_SCHUR_PRE_USER (petsc4py renamed PC.SchurPreType to PC.FieldSplitSchurPreType)
SCHUR_PRE_USER = getattr(PETSc.PC, 'FieldSplitSchurPreType', getattr(PETSc.PC, 'SchurPreType', None)).USER


def schur_pressure_pre(pc, P, is_p, prefix, defaults):
    """Precondition the Schur complement with the pressure block of ``P``.

    PCFIELDSPLIT takes the Schur complement's off-diagonal blocks (B, B^T)
    from the preconditioning matrix, so a Stokes solver must hand it A as
    both operator and preconditioning matrix; a P with zeroed B blocks turns
    the factorization into a block-diagonal one (30-40 % more iterations).
    For the default 'a11' choice the Schur complement is then preconditioned
    with P's pressure block (the viscosity-weighted mass matrix), passed as
    a user matrix.  Returns that block (the caller destroys it) or None when
    the user picked another ``pc_fieldsplit_schur_precondition``."""
    pre = PETSc.Options().getString(prefix + 'pc_fieldsplit_schur_precondition',
                                    defaults.get('pc_fieldsplit_schur_precondition', 'a11'))
    if pre != 'a11':
        return None
    Sp = P.createSubMatrix(is_p, is_p)
    pc.setFieldSplitSchurPreType(SCHUR_PRE_USER, Sp)
    return Sp


def solve(ksp, b):
    x = b.duplicate()
    ksp.solve(b, x)
    out = x.getArray().copy()
    x.destroy()
    reason = ksp.getConvergedReason()
    if reason < 0:
        raise RuntimeError(f'{ksp.getOptionsPrefix()} KSP diverged, reason {reason}')
    return out


DIRECT = {'ksp_type': 'preonly', 'pc_type': 'lu', 'pc_factor_mat_solver_type': 'mumps'}


# ---- writing CSR values straight into PETSc matrices --------------------------
_LIB = None


def _petsc_lib():
    """libpetsc through the petsc4py extension module (its symbols are
    reachable from the extension's handle); None if that fails."""
    global _LIB
    if _LIB is None:
        try:
            import ctypes
            lib = ctypes.CDLL(PETSc.__file__)
            vp = ctypes.c_void_p
            dp = ctypes.POINTER(ctypes.POINTER(ctypes.c_double))
            for f in ('MatSeqAIJGetArrayWrite', 'MatSeqAIJRestoreArrayWrite'):
                getattr(lib, f).argtypes = [vp, dp]
                getattr(lib, f).restype = ctypes.c_int
            lib.MatMPIAIJGetSeqAIJ.argtypes = [vp, ctypes.POINTER(vp), ctypes.POINTER(vp), vp]
            lib.MatMPIAIJGetSeqAIJ.restype = ctypes.c_int
            _LIB = lib
        except Exception:
            _LIB = False
    return _LIB or None


class CSRWriter:
    """Refill an assembled AIJ matrix whose rows were created from the CSR
    (``indptr``, global ``cols``, sorted in each row) with new values.

    The values go straight into PETSc's own value arrays (MatSeqAIJGetArrayWrite;
    for MPIAIJ the diagonal and off-diagonal blocks of MatMPIAIJGetSeqAIJ), so a
    refill is one gather per block instead of PETSc's row-by-row insertion.
    Works for the GPU types too (cuSPARSE, hipSPARSE, Kokkos): PETSc moves the
    new values to the device when they are next used.  Falls back to
    MatSetValuesCSR when libpetsc cannot be reached through ctypes or the
    matrix does not have the expected layout."""

    def __init__(self, M, indptr, cols, mode='auto'):
        self.M = M
        self.I = np.asarray(indptr, PETSc.IntType)
        self.J = np.asarray(cols, PETSc.IntType)
        self.nnz = len(self.J)
        self.parts = None
        if mode == 'csr':
            return
        lib = _petsc_lib()
        if lib is None:
            return
        try:
            self.parts = self._layout(lib)
        except Exception:
            self.parts = None

    def _layout(self, lib):
        import ctypes
        M = self.M
        if int(M.getInfo(PETSc.Mat.InfoType.LOCAL)['nz_used']) != self.nnz:
            return None
        t = M.getType()
        if t.startswith('seq'):
            return [(M.handle, None, self.nnz)]
        if not t.startswith('mpi'):
            return None
        Ad, Ao = ctypes.c_void_p(), ctypes.c_void_p()
        if lib.MatMPIAIJGetSeqAIJ(M.handle, ctypes.byref(Ad), ctypes.byref(Ao), None):
            return None
        c0, c1 = M.getOwnershipRangeColumn()
        diag = (self.J >= c0) & (self.J < c1)
        sd, so = np.nonzero(diag)[0], np.nonzero(~diag)[0]
        return [(Ad.value, sd, len(sd)), (Ao.value, so, len(so))]

    def write(self, data):
        M = self.M
        if self.parts is None:
            M.setValuesCSR(self.I, self.J, np.asarray(data, PETSc.ScalarType),
                           addv=PETSc.InsertMode.INSERT_VALUES)
            M.assemble()
            return M
        import ctypes
        lib = _LIB
        for h, sel, n in self.parts:
            if n == 0:
                continue
            p = ctypes.POINTER(ctypes.c_double)()
            if lib.MatSeqAIJGetArrayWrite(ctypes.c_void_p(h), ctypes.byref(p)):
                raise RuntimeError('MatSeqAIJGetArrayWrite failed')
            a = np.ctypeslib.as_array(p, shape=(n,))
            if sel is None:
                a[:] = data
            else:
                np.take(data, sel, out=a)
            lib.MatSeqAIJRestoreArrayWrite(ctypes.c_void_p(h), ctypes.byref(p))
        M.assemble()
        return M
