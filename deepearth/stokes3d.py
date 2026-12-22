"""Incompressible Stokes flow in 3D with Q2-Q1 hexahedra (deepearth.hex).

Unknowns: [u_x0, u_y0, u_z0, u_x1, ...,  p_0, p_1, ...]: interleaved
velocity (block size 3) on the Q2 nodes, then pressures on the vertices.

Assembly is chunked over cells: the element matrices of a chunk (89 x 89
each) are formed with batched BLAS and added into the CSR values by a
compiled kernel (ckernels.csr_add), so memory stays O(nnz).  The Schur
complement preconditioner, the viscosity-weighted pressure mass matrix, is
assembled on its own (nv x nv) pattern.

Distributed boxes (deepearth.hexdist): each process assembles its cells and
one overlap layer into a local CSR and keeps the complete rows it owns
(deepearth.distributed.OwnedRows; the identity on one process).

Solvers: MUMPS for small problems; otherwise FGMRES with an upper
Schur-complement factorisation (PCFIELDSPLIT), the velocity block by one
V-cycle of geometric multigrid on the nested HexMesh hierarchy (Galerkin
coarse operators, Chebyshev/Jacobi smoothing; deepearth.gmg) or by algebraic
multigrid, and the Schur complement by Mp(1/eta).
"""
import numpy as np
from petsc4py import PETSc

from . import hex as hx
from . import linalg

CHUNK = 2048


def _csr_pattern(edofs, n):
    from . import ckernels
    ar = np.arange(n, dtype=np.int64)
    indptr, cols, _, _ = ckernels.csr_build(edofs, ar, ar, n, perm=False)
    return indptr, cols


def _petsc_mat(indptr, cols, data, comm=PETSc.COMM_SELF):
    n = len(indptr) - 1
    A = PETSc.Mat().createAIJ(size=(n, n), csr=(indptr.astype(PETSc.IntType), cols.astype(PETSc.IntType),
                                                 data.astype(PETSc.ScalarType)), comm=comm)
    A.assemble()
    return A


class _Pattern:
    def __init__(self, indptr, cols):
        self.indptr, self.cols = indptr, cols


def attach_layout(mesh):
    """Give a whole (serial) HexMesh the numbering attributes of a distributed
    part (deepearth.hexdist.BoxLayout.local_mesh), so one code path serves both."""
    if getattr(mesh, 'layout', None) is None:
        from .hexdist import serial_layout
        mesh.layout = serial_layout(mesh)
        mesh.gnode, mesh.node_owner = np.arange(mesh.nn), np.zeros(mesh.nn, np.int64)
        mesh.gvert, mesh.vert_owner = np.arange(mesh.nv), np.zeros(mesh.nv, np.int64)
        mesh.owned_node, mesh.owned_vert = np.ones(mesh.nn, bool), np.ones(mesh.nv, bool)
        mesh.own_cell = np.ones(mesh.ne, bool)
    return mesh.layout


class StokesProblem3D:
    def __init__(self, mesh, prefix='stokes_'):
        from .distributed import OwnedRows
        self.mesh, self.prefix = mesh, prefix
        lay = attach_layout(mesh)
        self.layout, self.comm = lay, lay.comm
        r = lay.rank
        nn, nv = mesh.nn, mesh.nv
        self.nu, self.ndof = 3 * nn, 3 * nn + nv
        c = mesh.cells
        self.edofs = np.hstack([3 * c, 3 * c + 1, 3 * c + 2, self.nu + mesh.pcells])
        self.indptr, self.cols = _csr_pattern(self.edofs, self.ndof)
        self.p_indptr, self.p_cols = _csr_pattern(mesh.pcells, nv)
        base = lay.stokes_numbers_of_nodes(mesh.gnode, mesh.node_owner)
        l2g = np.concatenate([(base[:, None] + np.arange(3)[None]).ravel(),
                              lay.stokes_numbers_of_vertices(mesh.gvert, mesh.vert_owner)])
        r0, r1 = int(lay.dof_off[r]), int(lay.dof_off[r + 1])
        self.rows = OwnedRows(l2g, r0, r1, int(lay.dof_off[-1]), _Pattern(self.indptr, self.cols), self.comm)
        self.prows = OwnedRows(np.asarray(mesh.gvert, np.int64), int(lay.vert_off[r]), int(lay.vert_off[r + 1]),
                               lay.nv, _Pattern(self.p_indptr, self.p_cols), self.comm)
        nu_own = 3 * int(lay.node_count[r])
        self.is_u = PETSc.IS().createStride(nu_own, r0, 1, comm=self.comm)
        self.is_u.setBlockSize(3)
        self.is_p = PETSc.IS().createStride(r1 - r0 - nu_own, r0 + nu_own, 1, comm=self.comm)
        self.global_size = int(lay.dof_off[-1])
        self.bc_dofs = np.zeros(0, np.int64)
        self.bc_vals = np.zeros(0)
        # reference integrals independent of the viscosity
        self._Bref = [-np.einsum('q,qi,qb->ib', hx.WQ, hx.LQ, hx.DNQ[:, :, k]) for k in range(3)]
        self._Mref = np.einsum('q,qi,qj->qij', hx.WQ, hx.LQ, hx.LQ)

    # ---- boundary conditions ------------------------------------------------
    def set_velocity_component_bc(self, nodes, comp, value):
        nodes = np.asarray(nodes, np.int64)
        self.bc_dofs = np.concatenate([self.bc_dofs, 3 * nodes + comp])
        self.bc_vals = np.concatenate([self.bc_vals, np.broadcast_to(np.asarray(value, float), nodes.shape)])

    def set_velocity_bc(self, nodes, u):
        """u: (3,) or (len(nodes), 3)."""
        u = np.broadcast_to(np.asarray(u, float), (len(nodes), 3))
        for k in range(3):
            self.set_velocity_component_bc(nodes, k, u[:, k])

    def free_slip(self, faces=('x0', 'x1', 'y0', 'y1', 'z0', 'z1')):
        """Zero normal velocity on the given box faces."""
        for f in faces:
            self.set_velocity_component_bc(self.mesh.boundary_nodes(f), 'xyz'.index(f[0]), 0.0)

    def pin_pressure(self, vertex=0, value=0.0):
        """Fix the pressure at a local vertex (for direct solves)."""
        self.bc_dofs = np.append(self.bc_dofs, self.nu + vertex)
        self.bc_vals = np.append(self.bc_vals, value)

    def pin_pressure_at(self, point=(0.0, 0.0, 0.0), value=0.0):
        """Fix the pressure at the vertex at ``point``, on every process that stores it."""
        xv = self.mesh.x[self.mesh.node_of_vertex()]
        i = np.nonzero(np.abs(xv - np.asarray(point, float)).max(1) < 1e-12)[0]
        if len(i):
            self.pin_pressure(int(i[0]), value)

    def _unique_bcs(self):
        d, idx = np.unique(self.bc_dofs[::-1], return_index=True)
        return d, self.bc_vals[::-1][idx]

    # ---- assembly -------------------------------------------------------------
    def element_matrices(self, eta_q, e0, e1):
        """Element matrices (e1 - e0, 89, 89) of cells e0..e1-1; eta_q (e1 - e0, 27)."""
        m = self.mesh
        s = 2.0 / m.h[e0:e1]                                   # d xi / d x per direction
        det = m.det[e0:e1]
        w = det[:, None] * hx.WQ[None] * eta_q                 # (nb, nq)
        D = hx.DNQ                                             # (nq, 27, 3)
        nb = e1 - e0
        G = {}
        for k in range(3):
            wk = (w[..., None] * D[None, :, :, k]).transpose(0, 2, 1)     # (nb, 27, nq)
            for l in range(3):
                if l < k:
                    continue
                G[k, l] = np.matmul(wk, D[:, :, l]) * (s[:, k] * s[:, l])[:, None, None]
                if l != k:
                    G[l, k] = G[k, l].transpose(0, 2, 1)
        trace = G[0, 0] + G[1, 1] + G[2, 2]
        Ke = np.zeros((nb, 89, 89))
        for i in range(3):
            for j in range(3):
                blk = G[j, i] if i != j else trace + G[i, i]
                Ke[:, 27 * i:27 * i + 27, 27 * j:27 * j + 27] = blk
            B = (det * s[:, i])[:, None, None] * self._Bref[i][None]          # (nb, 8, 27)
            Ke[:, 81:, 27 * i:27 * i + 27] = B
            Ke[:, 27 * i:27 * i + 27, 81:] = B.transpose(0, 2, 1)
        return Ke

    def assemble(self, eta_q, f_q=None):
        """System matrix values, right-hand side and the Schur preconditioner
        values (Dirichlet rows and columns eliminated symmetrically)."""
        from . import ckernels
        m = self.mesh
        data = np.zeros(len(self.cols))
        for e0 in range(0, m.ne, CHUNK):
            e1 = min(e0 + CHUNK, m.ne)
            ckernels.csr_add(self.edofs[e0:e1], self.element_matrices(eta_q[e0:e1], e0, e1),
                             self.indptr, self.cols, data)
        rhs = np.zeros(self.ndof)
        if f_q is not None:                                    # body force (ne, nq, 3)
            for k in range(3):
                fe = np.einsum('eq,qa,eq->ea', m.wdet, hx.NQ, f_q[..., k])
                rhs += np.bincount((3 * m.cells + k).ravel(), fe.ravel(), minlength=self.ndof)
        # cell-harmonic viscosity in the pressure mass matrix (robust across jumps)
        inv = (m.wdet / eta_q).sum(1) / m.wdet.sum(1)
        Mp = -np.einsum('e,qij->eij', m.det * inv, self._Mref)
        pdata = np.zeros(len(self.p_cols))
        for e0 in range(0, m.ne, 8 * CHUNK):
            e1 = min(e0 + 8 * CHUNK, m.ne)
            ckernels.csr_add(m.pcells[e0:e1], Mp[e0:e1], self.p_indptr, self.p_cols, pdata)
        d, v = self._unique_bcs()
        data, rhs = self._eliminate(data, rhs, d, v)
        return data, rhs, pdata

    def _eliminate(self, data, rhs, d, v):
        rows = np.repeat(np.arange(self.ndof), np.diff(self.indptr))
        isbc = np.zeros(self.ndof, bool)
        isbc[d] = True
        vals = np.zeros(self.ndof)
        vals[d] = v
        cb, rb = isbc[self.cols], isbc[rows]
        lift = cb & ~rb
        rhs = rhs - np.bincount(rows[lift], weights=data[lift] * vals[self.cols[lift]], minlength=self.ndof)
        rhs[d] = v
        data[cb | rb] = 0.0
        data[rb & (rows == self.cols)] = 1.0
        return data, rhs

    # ---- solve -------------------------------------------------------------------
    def solve(self, eta_q, f_q=None, solver='direct', velocity_pc='gmg', hierarchy=None, rtol=1e-8,
              options=None, krylov='fgmres', schur_pc='hypre'):
        """(u (nn, 3), p (nv,)).  solver: 'direct' (MUMPS) or 'iterative';
        velocity_pc: 'gmg' (needs ``hierarchy`` = [coarsest, ..., self.mesh])
        or any PETSc PC type (hypre, gamg, ...).  Options with prefix
        ``stokes_`` in the PETSc options database override the defaults."""
        from . import solvers
        pins = self.bc_dofs >= self.nu
        saved = None
        if solver == 'iterative' and pins.any():                # pure Neumann pressure: drop the pin
            saved = (self.bc_dofs, self.bc_vals)
            pin_dof, pin_val = self.bc_dofs[pins][-1], self.bc_vals[pins][-1]
            self.bc_dofs, self.bc_vals = self.bc_dofs[~pins], self.bc_vals[~pins]
        try:
            data, rhs, pdata = self.assemble(eta_q, f_q)
        finally:
            if saved is not None:
                self.bc_dofs, self.bc_vals = saved
        A = self.rows.create_mat(data)
        b = self.rows.create_vec(rhs)
        defaults = solvers.stokes_options(solver, krylov=krylov, velocity_pc=velocity_pc, schur_pc=schur_pc,
                                          rtol=rtol)
        if options:
            defaults.update(options)
        ksp = linalg.make_ksp(A, self.prefix, defaults)
        pc = ksp.getPC()
        Mp = gmg = None
        if pc.getType() == 'fieldsplit':
            pc.setFieldSplitIS(('u', self.is_u), ('p', self.is_p))
            Mp = self.prows.create_mat(pdata)
            pc.setFieldSplitSchurPreType(linalg.SCHUR_PRE_USER, Mp)
            ksp.setUp()
            if velocity_pc == 'gmg':
                from .gmg import VelocityGMG
                if hierarchy is None:
                    raise ValueError("velocity_pc='gmg' needs a mesh hierarchy")
                upc = pc.getFieldSplitSubKSP()[0].getPC()
                gmg = VelocityGMG(hierarchy, self.comm, prolongations=hex_prolongations(hierarchy))
                upc.setPythonContext(gmg)
        X = b.duplicate()
        try:
            ksp.solve(b, X)
            if ksp.getConvergedReason() < 0:
                raise RuntimeError(f'{self.prefix} KSP diverged, reason {ksp.getConvergedReason()}')
            x = self.rows.to_local(X)
        finally:
            self.last_its = ksp.getIterationNumber()
            ksp.reset()
            for o in (gmg, ksp, A, b, X, Mp):
                if o is not None:
                    o.destroy()
            linalg.clear_options(self.prefix, defaults)
            # the PCPYTHON context and the PC refer to each other: without a collection every solve
            # leaves its multigrid levels behind (about 230 MB per solve at 113k unknowns)
            linalg.release_garbage(self.comm)
        u = x[:self.nu].reshape(-1, 3)
        p = x[self.nu:]
        npin = 0.0
        if saved is not None and self.mesh.owned_vert[pin_dof - self.nu]:
            shift, npin = p[pin_dof - self.nu] - pin_val, 1.0
        else:
            shift = 0.0
        if self.comm.getSize() > 1:                            # the pinned vertex's owner tells the others
            from .distributed import allreduce_sum
            shift, npin = allreduce_sum([shift, npin], self.comm)
        if npin:
            p = p - shift / npin
        return u, p


def hex_prolongations(hierarchy):
    """PETSc prolongation matrices (velocity, interleaved) between consecutive
    levels: a list of BoxLayouts (deepearth.hexdist, distributed) or of whole HexMeshes."""
    from . import hexdist
    if isinstance(hierarchy[0], hexdist.BoxLayout):
        return hexdist.prolongations(hierarchy)
    Ps = []
    for c, f in zip(hierarchy[:-1], hierarchy[1:]):
        S = hx.prolongation(f, c).tocsr()
        S.sort_indices()
        P = PETSc.Mat().createAIJ(size=S.shape, csr=(S.indptr.astype(PETSc.IntType),
                                                     S.indices.astype(PETSc.IntType), S.data),
                                  comm=PETSc.COMM_SELF)
        P.assemble()
        Ps.append(P)
    return Ps
