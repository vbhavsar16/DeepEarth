"""Fast repeated finite-element assembly into a fixed CSR sparsity pattern.

Every nonlinear iteration re-assembles matrices whose sparsity never
changes.  The first version handed a fresh COO triplet list to scipy each
time (sort + sum duplicates, the dominant assembly cost).  Here the
"symbolic" work is done once: we compute the CSR pattern and, for every
element-matrix entry, the position in the CSR value array it adds to.  A
numeric assembly is then a single ``np.bincount`` (compiled, O(nnz)), and
Dirichlet rows/columns are eliminated on the value array with precomputed
masks, so PETSc only receives the final values.

The same split (symbolic once, numeric many times) is what
``MatSetPreallocationCOO``/``MatSetValuesCOO`` does inside PETSc >= 3.20; this
module keeps us independent of the petsc4py version and is the place to
switch to those calls (and to distributed, per-rank element ownership) when
the mesh moves to DMPlex.
"""
import numpy as np
from petsc4py import PETSc


class CSRPattern:
    """Sparsity pattern for one or more families of element blocks.

    Parameters
    ----------
    edofs : list of (ne_k, nd_k) int arrays
        Global dofs of the element blocks of each family (e.g. Stokes wedge
        cells with 21 coupled dofs, and plain heat cells with 6 dofs).
    n : int
        Global number of rows (square matrices).
    """

    def __init__(self, edofs, n):
        self.n = n
        self.edofs = [np.asarray(e, np.int64) for e in edofs]
        from . import ckernels
        if ckernels.available():
            # linear-time symbolic phase in C (marker array, no global sort)
            ar = np.arange(n, dtype=np.int64)
            self.indptr, self.cols, _, self.perm = ckernels.csr_build(self.edofs, ar, ar, n)
            self.rows = np.repeat(ar, np.diff(self.indptr))
            self.nnz = len(self.cols)
        else:
            rows = np.concatenate([np.repeat(e[:, :, None], e.shape[1], axis=2).ravel() for e in self.edofs])
            cols = np.concatenate([np.repeat(e[:, None, :], e.shape[1], axis=1).ravel() for e in self.edofs])
            key = rows * n + cols
            uniq, self.perm = np.unique(key, return_inverse=True)
            self.perm = self.perm.ravel()
            self.rows = (uniq // n).astype(np.int64)
            self.cols = (uniq % n).astype(np.int64)
            self.nnz = len(uniq)
            self.indptr = np.zeros(n + 1, np.int64)
            np.cumsum(np.bincount(self.rows, minlength=n), out=self.indptr[1:])
        self._petsc_ij = (self.indptr.astype(PETSc.IntType), self.cols.astype(PETSc.IntType))
        sizes = [e.shape[0] * e.shape[1] ** 2 for e in self.edofs]
        self._offsets = np.concatenate([[0], np.cumsum(sizes)])
        self._bc = None

    # ---- numeric assembly ------------------------------------------------
    def assemble(self, Kes):
        """Sum element matrices (list matching ``edofs``) into CSR values."""
        w = np.concatenate([np.asarray(K).ravel() for K in Kes])
        return np.bincount(self.perm, weights=w, minlength=self.nnz)

    def assemble_part(self, k, K):
        """Assemble only family ``k`` (e.g. to precompute a constant part)."""
        p = self.perm[self._offsets[k]:self._offsets[k + 1]]
        return np.bincount(p, weights=np.asarray(K).ravel(), minlength=self.nnz)

    def assemble_vector(self, fes):
        """Sum element vectors (list matching ``edofs``) into a global array."""
        idx = np.concatenate([e.ravel() for e in self.edofs])
        w = np.concatenate([np.asarray(f).ravel() for f in fes])
        return np.bincount(idx, weights=w, minlength=self.n)

    def matvec(self, data, x):
        return np.bincount(self.rows, weights=data * x[self.cols], minlength=self.n)

    # ---- Dirichlet conditions ---------------------------------------------
    def set_dirichlet(self, dofs):
        """Precompute the masks for eliminating the rows and columns ``dofs``."""
        dofs = np.unique(np.asarray(dofs, np.int64))
        if self._bc is not None and np.array_equal(dofs, self._bc['dofs']):
            return                       # same set as last time (every time step)
        isbc = np.zeros(self.n, bool)
        isbc[dofs] = True
        rbc, cbc = isbc[self.rows], isbc[self.cols]
        self._bc = dict(dofs=dofs, isbc=isbc,
                        kill=np.nonzero(rbc | cbc)[0],
                        diag=np.nonzero(rbc & (self.rows == self.cols))[0],
                        lift=np.nonzero(cbc & ~rbc)[0])
        if len(self._bc['diag']) != len(dofs):
            raise ValueError('Dirichlet dof without a diagonal entry in the pattern')

    @property
    def bc_dofs(self):
        return self._bc['dofs'] if self._bc else np.zeros(0, np.int64)

    def apply_dirichlet(self, data, rhs=None, values=None):
        """Symmetric elimination: zero BC rows/cols, unit diagonal.

        If ``rhs`` and ``values`` (full-length array holding the BC values at
        the BC dofs) are given, the right-hand side is lifted accordingly."""
        bc = self._bc
        if bc is None:
            return data, rhs
        if rhs is not None:
            k = bc['lift']
            rhs = rhs - np.bincount(self.rows[k], weights=data[k] * values[self.cols[k]], minlength=self.n)
            rhs[bc['dofs']] = values[bc['dofs']]
        data = data.copy()
        data[bc['kill']] = 0.0
        data[bc['diag']] = 1.0
        return data, rhs

    # ---- PETSc ----------------------------------------------------------------
    def create_mat(self, data=None, comm=PETSc.COMM_SELF):
        I, J = self._petsc_ij
        V = np.zeros(self.nnz) if data is None else data
        A = PETSc.Mat().createAIJ(size=(self.n, self.n), csr=(I, J, V.astype(PETSc.ScalarType)), comm=comm)
        A.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, True)
        A.assemble()
        return A

    def update_mat(self, A, data):
        """Overwrite the values of a matrix created by ``create_mat``."""
        from .linalg import CSRWriter
        ws = self.__dict__.setdefault('_writers', {})
        w = ws.get(A.handle)
        if w is None or w.M is not A:
            I, J = self._petsc_ij
            w = ws[A.handle] = CSRWriter(A, I, J)
        w.write(np.asarray(data, PETSc.ScalarType))
        return A
