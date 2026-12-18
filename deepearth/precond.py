"""Schur-complement preconditioners for variable-viscosity Stokes.

The viscosity-weighted pressure mass matrix (M_p/eta) is the textbook Schur
approximation, but it degrades badly when the viscosity varies by orders of
magnitude across an element (sharp slabs, plate boundaries): we measured 57
to 1000+ Krylov iterations at contrast 1e4 even with exact inner solves.  The
weighted BFBt approximation of Rudi, Stadler & Ghattas (2017, SIAM J. Sci.
Comput. 39, S272) is robust to such contrasts:

    S^-1 ~ -(B C^-1 B^T)^-1 (B C^-1 A C^-1 B^T) (B C^-1 B^T)^-1

with C = diag(M_u(sqrt(eta))), the diagonal of the velocity mass matrix
weighted by sqrt(viscosity).  (Our B is -div, so S = -B A^-1 B^T is negative;
hence the sign.)  Applying it costs two solves with the pressure-Poisson-like
matrix K = B C^-1 B^T (algebraic multigrid in the scalable setting, LU for
small problems) and one product with A.

Used through PCFIELDSPLIT: the Schur-complement sub-KSP gets a PCPYTHON whose
context is :class:`WBFBt`.  Options (prefix of the Schur sub-solver plus
``wbfbt_``) select the K solver, e.g. ``-stokes_fieldsplit_p_wbfbt_pc_type gamg``.
"""
import numpy as np
from petsc4py import PETSc

from .fem import NQ


def weighted_velocity_diag(mesh, eta_q, ncomp=2):
    """diag(M_u(sqrt(eta))) for an interleaved P2 velocity (length ncomp*nn)."""
    w = mesh.wdet * np.sqrt(eta_q)                        # (ne,nq)
    d = np.einsum('eq,qa->ea', w, NQ ** 2)                # int sqrt(eta) N_a^2
    dn = np.bincount(mesh.cells.ravel(), d.ravel(), minlength=mesh.nn)
    return np.repeat(dn, ncomp)


class WBFBt:
    """PCPYTHON context: weighted BFBt Schur-complement preconditioner."""

    def __init__(self, A, B, Bt, cdiag, bc_dofs=None, prefix='wbfbt_', nullspace=None, comm=None):
        comm = A.getComm() if comm is None else comm
        self.A, self.B, self.Bt = A, B, Bt
        cinv = 1.0 / np.asarray(cdiag, float)
        if bc_dofs is not None and len(bc_dofs):
            cinv[np.asarray(bc_dofs)] = 0.0              # fixed velocity dofs carry no pressure coupling
        self.cinv = PETSc.Vec().createWithArray(cinv, comm=comm)
        BC = B.duplicate(copy=True)
        BC.diagonalScale(R=self.cinv)                     # B C^-1
        self.BC = BC
        self.K = BC.matMult(Bt)                           # B C^-1 B^T
        if nullspace is not None:
            self.K.setNullSpace(nullspace)
        self.nullspace = nullspace
        self.kspK = PETSc.KSP().create(comm=comm)
        self.kspK.setOperators(self.K)
        self.kspK.setOptionsPrefix(prefix)
        opts = PETSc.Options()
        for k, v in {'ksp_type': 'preonly', 'pc_type': 'lu',
                     'pc_factor_mat_solver_type': 'mumps'}.items():
            if not opts.hasName(prefix + k):
                opts.setValue(prefix + k, v)
        if nullspace is not None and opts.getString(prefix + 'pc_type') == 'lu':
            # singular K (closed box): let MUMPS detect the null pivot
            if not opts.hasName(prefix + 'mat_mumps_icntl_24'):
                opts.setValue(prefix + 'mat_mumps_icntl_24', 1)
        self.kspK.setFromOptions()
        self.kspK.setUp()
        self._u1 = A.createVecRight()
        self._u2 = A.createVecRight()
        self._p = self.K.createVecRight()

    def setUp(self, pc):
        pass

    def apply(self, pc, r, y):
        self.kspK.solve(r, self._p)                       # K^-1 r
        if self.nullspace is not None:
            self.nullspace.remove(self._p)
        self.Bt.mult(self._p, self._u1)                   # B^T
        self._u1.pointwiseMult(self._u1, self.cinv)       # C^-1
        self.A.mult(self._u1, self._u2)                   # A
        self.BC.mult(self._u2, self._p)                   # B C^-1
        self.kspK.solve(self._p, y)                       # K^-1
        y.scale(-1.0)
        if self.nullspace is not None:
            self.nullspace.remove(y)


def attach_wbfbt(ksp, A, is_u, is_p, cdiag, bc_dofs=None, nullspace=None):
    """Configure an already-created fieldsplit-Schur KSP to use w-BFBt.

    Call after ``pc.setFieldSplitIS`` and ``ksp.setUp()``."""
    pc = ksp.getPC()
    Auu = A.createSubMatrix(is_u, is_u)
    B = A.createSubMatrix(is_p, is_u)
    Bt = A.createSubMatrix(is_u, is_p)
    sub = pc.getFieldSplitSubKSP()[1]
    prefix = sub.getOptionsPrefix() + 'wbfbt_'
    ctx = WBFBt(Auu, B, Bt, cdiag, bc_dofs=bc_dofs, prefix=prefix, nullspace=nullspace)
    spc = sub.getPC()
    spc.setType('python')
    spc.setPythonContext(ctx)
    return ctx
