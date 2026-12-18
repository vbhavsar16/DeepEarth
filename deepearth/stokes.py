"""Incompressible Stokes flow with P2-P1 Taylor-Hood elements.

Global unknown layout:  [u_x0, u_z0, u_x1, u_z1, ...,  p_0, p_1, ...]
i.e. interleaved velocity (block size 2, convenient for AMG) followed by
pressures on the mesh vertices.  Index sets for the two fields are exposed
so PCFIELDSPLIT can be used (-stokes_pc_type fieldsplit ...).
"""
import numpy as np
from petsc4py import PETSc
from .fem import NQ, LQ
from . import linalg


class StokesProblem:
    def __init__(self, mesh, prefix='stokes_'):
        self.mesh = mesh
        self.prefix = prefix
        nn, nv = mesh.nn, mesh.nv
        self.nu = 2 * nn
        self.ndof = 2 * nn + nv
        self.is_u = PETSc.IS().createStride(self.nu, 0, 1)
        self.is_u.setBlockSize(2)   # lets GAMG see the 2-component vector field
        self.is_p = PETSc.IS().createStride(nv, self.nu, 1)
        c = mesh.cells
        # element type: velocity nodes per cell, pressure (vertex) nodes per
        # cell and the basis values at the quadrature points
        self.nvl = c.shape[1]
        self.npl = getattr(mesh, 'npl', 3)
        self.Nv = getattr(mesh, 'Nv', NQ)
        self.Np = getattr(mesh, 'Np', LQ)
        self.edofs = np.hstack([2 * c, 2 * c + 1, self.nu + c[:, :self.npl]])  # ux uz p
        self.bc_dofs = np.zeros(0, np.int64)
        self.bc_vals = np.zeros(0)

    # ---- boundary conditions --------------------------------------------
    def set_velocity_bc(self, nodes, ux, uz):
        nodes = np.asarray(nodes, np.int64)
        d = np.concatenate([2 * nodes, 2 * nodes + 1])
        v = np.concatenate([np.broadcast_to(ux, nodes.shape), np.broadcast_to(uz, nodes.shape)])
        self.bc_dofs = np.concatenate([self.bc_dofs, d])
        self.bc_vals = np.concatenate([self.bc_vals, v])

    def set_velocity_component_bc(self, nodes, comp, value):
        """Fix one velocity component (0 = x, 1 = z) on ``nodes``, e.g. the
        normal component on a free-slip wall."""
        nodes = np.asarray(nodes, np.int64)
        self.bc_dofs = np.concatenate([self.bc_dofs, 2 * nodes + comp])
        self.bc_vals = np.concatenate([self.bc_vals, np.broadcast_to(value, nodes.shape)])

    def set_pressure_bc(self, vertex, value):
        self.bc_dofs = np.append(self.bc_dofs, self.nu + vertex)
        self.bc_vals = np.append(self.bc_vals, value)

    def pin_pressure(self, point=(0.0, 0.0), value=0.0):
        """Fix the pressure at the mesh vertex nearest ``point`` (the lowest
        numbered one on a tie)."""
        nv = self.mesh.nv
        dist = np.hypot(*(self.mesh.x[:nv] - np.asarray(point, float)).T)
        self.set_pressure_bc(int(np.argmin(dist)), value)

    def _unique_bcs(self):
        # later entries win
        d, idx = np.unique(self.bc_dofs[::-1], return_index=True)
        return d, self.bc_vals[::-1][idx]

    # ---- assembly ---------------------------------------------------------
    def element_matrices(self, eta_q, cells=None):
        """eta_q: viscosity at quadrature points (ne, nq) of the cells
        ``cells`` (default: all)."""
        m = self.mesh
        sel = slice(None) if cells is None else cells
        G = m.dNx[sel]                  # (ne,nq,6,2)
        wdet = m.wdet[sel]
        w = wdet * eta_q                # (ne,nq)
        gx, gz = G[..., 0], G[..., 1]
        # sum_q w_q g_a g_b as batched BLAS matmuls (much faster than einsum)
        wgx, wgz = (w[..., None] * gx).transpose(0, 2, 1), (w[..., None] * gz).transpose(0, 2, 1)
        Gxx, Gzz = np.matmul(wgx, gx), np.matmul(wgz, gz)
        Kxx = 2 * Gxx + Gzz
        Kzz = Gxx + 2 * Gzz
        Kxz = np.matmul(wgz, gx)                          # test x, trial z
        Kzx = Kxz.transpose(0, 2, 1)
        # B: -int q div u ; Bx[e,i,b] = -int L_i dN_b/dx
        Bx = -np.einsum('eq,qi,eqb->eib', wdet, self.Np, gx)
        Bz = -np.einsum('eq,qi,eqb->eib', wdet, self.Np, gz)
        ne = len(wdet)
        a, nu = self.nvl, 2 * self.nvl
        nd = nu + self.npl
        Ke = np.zeros((ne, nd, nd))
        Ke[:, :a, :a] = Kxx
        Ke[:, :a, a:nu] = Kxz
        Ke[:, a:nu, :a] = Kzx
        Ke[:, a:nu, a:nu] = Kzz
        Ke[:, nu:, :a] = Bx
        Ke[:, nu:, a:nu] = Bz
        Ke[:, :a, nu:] = Bx.transpose(0, 2, 1)
        Ke[:, a:nu, nu:] = Bz.transpose(0, 2, 1)
        return Ke

    def assemble(self, eta_q, f_q=None, schur_eta='harmonic'):
        """Assemble the system matrix, a pressure-mass preconditioner matrix and RHS.

        ``schur_eta`` sets the viscosity in the (1/eta)-weighted pressure mass
        matrix used as Schur-complement preconditioner: 'harmonic' (cell
        harmonic mean, robust when a cell cuts a sharp viscosity jump) or
        'quad' (quadrature-point values)."""
        m = self.mesh
        Ke = self.element_matrices(eta_q)
        ed = self.edofs
        nd = ed.shape[1]
        rows = np.repeat(ed[:, :, None], nd, axis=2)
        cols = np.repeat(ed[:, None, :], nd, axis=1)
        A = linalg.coo_matrix(rows, cols, Ke, self.ndof)
        # Preconditioner: same velocity block, (1/eta)-scaled pressure mass matrix
        if schur_eta == 'harmonic':
            inv = (m.wdet / eta_q).sum(1, keepdims=True) / m.wdet.sum(1, keepdims=True)
            inv = np.broadcast_to(inv, eta_q.shape)
        else:
            inv = 1.0 / eta_q
        Mp = -np.einsum("eq,qi,qj->eij", m.wdet * inv, self.Np, self.Np)   # negative, like S = -B A^-1 B^T
        nu = 2 * self.nvl
        Pe = Ke.copy()
        Pe[:, nu:, :nu] = 0
        Pe[:, :nu, nu:] = 0
        Pe[:, nu:, nu:] = Mp
        P = linalg.coo_matrix(rows, cols, Pe, self.ndof)
        rhs = np.zeros(self.ndof)
        if f_q is not None:  # body force (ne,nq,2)
            fe = np.concatenate([np.einsum('eq,qa,eq->ea', m.wdet, self.Nv, f_q[..., 0]),
                                 np.einsum('eq,qa,eq->ea', m.wdet, self.Nv, f_q[..., 1])], axis=1)
            rhs += np.bincount(ed[:, :nu].ravel(), fe.ravel(), minlength=self.ndof)
        b = linalg.vec_from_array(rhs)
        d, v = self._unique_bcs()
        linalg.apply_dirichlet(A, b, d, v)
        P.zeroRowsColumns(np.asarray(d, dtype=PETSc.IntType), diag=1.0)
        return A, P, b

    def solve(self, eta_q, f_q=None, options=None, solver='auto', **solver_kw):
        """Solve for (u, p).

        solver : 'auto' | 'direct' | 'iterative' (see deepearth.solvers); keyword
            arguments (krylov, velocity_pc, schur_pc, velocity_its, rtol,
            schur_fact) tune the iterative solver.  ``options`` (dict, no
            prefix) and the PETSc options database (prefix ``stokes_``)
            override everything.  'auto' falls back to 'direct' if the
            iterative solve fails.

        A pinned pressure (set_pressure_bc) is kept for the direct solver;
        the iterative solver drops the pin (a pinned node spoils the Schur
        preconditioner), solves the consistent singular system and then
        shifts p so the pinned value holds."""
        from . import solvers
        kind = solvers.choose(solver, self.ndof)
        if kind == 'iterative':
            try:
                return self._solve(eta_q, f_q, options, kind, solver_kw)
            except RuntimeError:
                if solver != 'auto':
                    raise
                kind = 'direct'
        return self._solve(eta_q, f_q, options, kind, solver_kw)

    def _solve(self, eta_q, f_q, options, kind, solver_kw):
        from . import solvers
        pins = self.bc_dofs >= self.nu
        saved = None
        if kind == 'iterative' and pins.any():
            saved = (self.bc_dofs, self.bc_vals)
            pin_dof, pin_val = self.bc_dofs[pins][-1], self.bc_vals[pins][-1]
            self.bc_dofs, self.bc_vals = self.bc_dofs[~pins], self.bc_vals[~pins]
        try:
            A, P, b = self.assemble(eta_q, f_q)
        finally:
            if saved is not None:
                self.bc_dofs, self.bc_vals = saved
        defaults = solvers.stokes_options(kind, **solver_kw)
        if options:
            defaults.update(options)
        # A is also the preconditioning matrix (PCFIELDSPLIT takes the Schur
        # complement's B blocks from it); the Schur complement is
        # preconditioned with P's viscosity-scaled pressure mass matrix.
        ksp = linalg.make_ksp(A, self.prefix, defaults)
        pc = ksp.getPC()
        Sp = None
        if pc.getType() == 'fieldsplit':
            pc.setFieldSplitIS(('u', self.is_u), ('p', self.is_p))
            Sp = linalg.schur_pressure_pre(pc, P, self.is_p, self.prefix, defaults)
            ksp.setUp()
        try:
            x = linalg.solve(ksp, b)
        finally:
            self.last_its = ksp.getIterationNumber()
            self.last_solver = kind
            # Free the factorization each Picard step (KSPReset drops the
            # references the PC handle holds on the factors).
            ksp.reset()
            for o in (pc, ksp, A, P, b, Sp):
                if o is not None:
                    o.destroy()
            linalg.clear_options(self.prefix, defaults)
        u = x[:self.nu].reshape(-1, 2)
        p = x[self.nu:]
        if saved is not None:
            p = p - p[pin_dof - self.nu] + pin_val
        return u, p


def strain_rate_invariant(mesh, u):
    """Second invariant sqrt(0.5 e:e) of the strain-rate tensor at quadrature points."""
    gux = mesh.grad_at_quad(u[:, 0])
    guz = mesh.grad_at_quad(u[:, 1])
    exx, ezz = gux[..., 0], guz[..., 1]
    exz = 0.5 * (gux[..., 1] + guz[..., 0])
    return np.sqrt(0.5 * (exx ** 2 + ezz ** 2) + exz ** 2)
