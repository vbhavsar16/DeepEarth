"""Steady (and later time-dependent) advection-diffusion of heat, P2 Galerkin.

    rho_cp * v . grad T = div(k grad T) + H

All coefficients are given at quadrature points so material regions with
different k, rho_cp, H (crust / mantle) are handled cell by cell.
"""
import numpy as np
from petsc4py import PETSc
from .fem import NQ
from . import linalg


class HeatProblem:
    """dist: optional deepearth.distributed.DistributedMesh whose local mesh is
    ``mesh``; then the solve runs on all its processes (BC nodes, coefficients
    and the returned T are local)."""

    def __init__(self, mesh, prefix='heat_', dist=None):
        self.mesh = mesh
        self.prefix = prefix
        self.dist = dist
        self.bc_nodes = np.zeros(0, np.int64)
        self.bc_vals = np.zeros(0)

    def set_bc(self, nodes, values):
        nodes = np.asarray(nodes, np.int64)
        self.bc_nodes = np.concatenate([self.bc_nodes, nodes])
        self.bc_vals = np.concatenate([self.bc_vals, np.broadcast_to(values, nodes.shape)])

    def clear_bcs(self):
        self.bc_nodes = np.zeros(0, np.int64)
        self.bc_vals = np.zeros(0)

    def assemble(self, k_q, rhocp_q, v_q, H_q):
        """k_q, rhocp_q, H_q: (ne,nq); v_q: velocity at quad points (ne,nq,2)."""
        m = self.mesh
        G = m.dNx
        Ke = np.einsum('eq,eqak,eqbk->eab', m.wdet * k_q, G, G)
        if v_q is not None:
            vg = np.einsum('eqk,eqbk->eqb', v_q, G)           # v . grad N_b
            Ke += np.einsum('eq,qa,eqb->eab', m.wdet * rhocp_q, getattr(m, 'Nv', NQ), vg)
        c = m.cells
        nb = c.shape[1]
        rows = np.repeat(c[:, :, None], nb, axis=2)
        cols = np.repeat(c[:, None, :], nb, axis=1)
        A = linalg.coo_matrix(rows, cols, Ke, m.nn)
        fe = np.einsum('eq,qa->ea', m.wdet * H_q, getattr(m, 'Nv', NQ))
        b = linalg.vec_from_array(np.bincount(c.ravel(), fe.ravel(), minlength=m.nn))
        d, idx = np.unique(self.bc_nodes[::-1], return_index=True)
        linalg.apply_dirichlet(A, b, d, self.bc_vals[::-1][idx])
        return A, b

    def _element_system(self, k_q, rhocp_q, v_q, H_q):
        m = self.mesh
        G = m.dNx
        Ke = np.einsum('eq,eqak,eqbk->eab', m.wdet * k_q, G, G)
        if v_q is not None:
            vg = np.einsum('eqk,eqbk->eqb', v_q, G)
            Ke += np.einsum('eq,qa,eqb->eab', m.wdet * rhocp_q, getattr(m, 'Nv', NQ), vg)
        fe = np.einsum('eq,qa->ea', m.wdet * H_q, getattr(m, 'Nv', NQ))
        return Ke, fe

    def _solve_distributed(self, k_q, rhocp_q, v_q, H_q, options):
        from .assembly import CSRPattern
        from .distributed import OwnedRows
        m, d = self.mesh, self.dist
        if getattr(self, '_rows', None) is None:
            self._pattern = CSRPattern([m.cells], m.nn)
            r = d.rank
            self._rows = OwnedRows(d.gnode, int(d.node_ranges[r]), int(d.node_ranges[r + 1]),
                                   d.nn_global, self._pattern, d.comm)
        P, rows = self._pattern, self._rows
        Ke, fe = self._element_system(k_q, rhocp_q, v_q, H_q)
        data = P.assemble([Ke])
        rhs = P.assemble_vector([fe])
        dofs, idx = np.unique(self.bc_nodes[::-1], return_index=True)
        vals = np.zeros(m.nn)
        vals[dofs] = self.bc_vals[::-1][idx]
        P.set_dirichlet(dofs)
        data, rhs = P.apply_dirichlet(data, rhs, vals)
        A = rows.create_mat(data)
        b = rows.create_vec(rhs)
        defaults = dict(linalg.DIRECT)
        if options:
            defaults.update(options)
        ksp = linalg.make_ksp(A, self.prefix, defaults)
        X = b.duplicate()
        try:
            ksp.solve(b, X)
            if ksp.getConvergedReason() < 0:
                raise RuntimeError(f'{self.prefix} KSP diverged, reason {ksp.getConvergedReason()}')
            T = rows.to_local(X)
        finally:
            ksp.reset()
            for o in (ksp, A, b, X):
                o.destroy()
            linalg.clear_options(self.prefix, defaults)
        return T

    def solve(self, k_q, rhocp_q, v_q, H_q, options=None):
        if self.dist is not None:
            return self._solve_distributed(k_q, rhocp_q, v_q, H_q, options)
        A, b = self.assemble(k_q, rhocp_q, v_q, H_q)
        defaults = dict(linalg.DIRECT)
        if options:
            defaults.update(options)
        ksp = linalg.make_ksp(A, self.prefix, defaults)
        T = linalg.solve(ksp, b)
        ksp.reset()
        for o in (ksp, A, b):
            o.destroy()
        return T
