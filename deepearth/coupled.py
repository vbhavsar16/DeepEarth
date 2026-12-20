"""Steady coupled Stokes + heat problem solved with PETSc SNES.

Unknowns (one global vector):

    [ u (2 per P2 node of the flow mesh, interleaved) | p (P1, flow mesh) | T (P2, full mesh) ]

The flow (Stokes) problem lives on a sub-mesh (e.g. the mantle wedge); the
temperature lives on the whole mesh.  On cells outside the flow mesh the
velocity is prescribed (kinematic slab, rigid plate).  The viscosity
depends on temperature and strain rate through any ``deepearth.rheology`` flow law.

Residual
    R_u = int 2 eta(T, edot) eps(v):eps(u) - p div v
    R_p = -int q div u
    R_T = int k grad w . grad T + rho_cp w u . grad T - H w

Nonlinear solvers (all user-selectable, all through SNES so every PETSc
option -coupled_snes_* / -coupled_ksp_* / -coupled_pc_* applies):

* ``picard``         Jacobian without the viscosity derivatives (a
                     defect-correction Picard iteration, as in ASPECT's
                     "iterated defect correction Stokes").
* ``newton``         exact Jacobian: adds d eta/d edot (strain-rate
                     weakening), d eta/dT (thermal coupling into Stokes) and
                     the u.grad T coupling of heat to velocity.
* ``picard-newton``  Picard until the residual has dropped by
                     ``switch_rtol`` (or ``max_picard`` steps), then Newton.
                     Robust for strongly nonlinear laws.
* ``auto``           (default) Newton from the initial guess, at most
                     ``newton_budget`` steps; if it fails (line search,
                     divergence, linear-solver breakdown or budget) start
                     again from the same guess with ``picard-newton``.
                     Fast where Newton works from a cold start, as robust
                     as picard-newton where it does not.

Newtonian (linear viscous) rheology is the special case d eta/d edot = 0,
handled by exactly the same code.
"""
import time
import numpy as np
from petsc4py import PETSc

from .fem import NQ, LQ
from .assembly import CSRPattern

_D = np.array([1.0, 1.0, 0.5])   # eps:eps = exx^2 + ezz^2 + gamma^2/2 with gamma = 2 exz

DIRECT = {'ksp_type': 'preonly', 'pc_type': 'lu', 'pc_factor_mat_solver_type': 'mumps'}

# Linear-solver presets for the coupled Jacobian (any PETSc option with the
# prefix overrides them).  All are exact or converge to tight tolerance, so
# the choice changes speed, not the answer.
_SPLIT = {'ksp_type': 'fgmres', 'ksp_rtol': 1e-10, 'pc_type': 'fieldsplit',
          'pc_fieldsplit_type': 'multiplicative',
          'fieldsplit_T_ksp_type': 'preonly', 'fieldsplit_T_pc_type': 'lu',
          'fieldsplit_T_pc_factor_mat_solver_type': 'mumps'}
def _block_iterative(velocity_pc='hypre', schur_pc='hypre', heat_pc='lu'):
    """Three-field block Gauss-Seidel [u | p | T] inside FGMRES (modified
    Gram-Schmidt).  With the viscosity-weighted pressure mass matrix in the
    (p,p) block of the preconditioning matrix this is the block-triangular
    Schur-complement preconditioner for Stokes, followed by the T solve:
    velocity by AMG (``velocity_pc``), Schur complement by ``schur_pc`` on
    Mp(1/eta), temperature by ``heat_pc``."""
    from .solvers import krylov_options
    o = krylov_options('fgmres', 1e-6)
    o.update({'pc_type': 'fieldsplit', 'pc_fieldsplit_type': 'multiplicative',
              'fieldsplit_u_ksp_type': 'preonly', 'fieldsplit_u_pc_type': velocity_pc,
              'fieldsplit_p_ksp_type': 'preonly', 'fieldsplit_p_pc_type': schur_pc,
              'fieldsplit_T_ksp_type': 'preonly', 'fieldsplit_T_pc_type': heat_pc})
    for f, pc in (('u', velocity_pc), ('p', schur_pc), ('T', heat_pc)):
        if pc == 'lu':
            o[f'fieldsplit_{f}_pc_factor_mat_solver_type'] = 'mumps'
    if heat_pc != 'lu':
        o.update(fieldsplit_T_ksp_type='gmres', fieldsplit_T_ksp_rtol=1e-3, fieldsplit_T_ksp_max_it=50)
    if heat_pc == 'bjacobi':
        o['fieldsplit_T_sub_pc_type'] = 'ilu'
    return o


LINEAR_PRESETS = {
    # one LU of the whole (u,p,T) Jacobian: most robust, most memory
    'direct': dict(DIRECT),
    # block Gauss-Seidel [Stokes | T], exact LU on each block, FGMRES outside;
    # exact for the Picard Jacobian (block triangular), a few its for Newton
    'block-direct': dict(_SPLIT, fieldsplit_up_ksp_type='preonly', fieldsplit_up_pc_type='lu',
                         fieldsplit_up_pc_factor_mat_solver_type='mumps', snes_ksp_ew=True),
    # scalable: Schur complement + BoomerAMG for Stokes, LU for T (2D T is small)
    'block-iterative': _block_iterative(),
    # everything iterative (T by GMRES with block-Jacobi ILU(0): plain ILU
    # in serial, one ILU block per process in MPI)
    'iterative': _block_iterative(heat_pc='bjacobi'),
}
# 'auto' picks block-direct below deepearth.solvers.AUTO_DIRECT_MAX_DOFS Stokes
# unknowns, block-iterative above, and falls back to block-direct on failure.
NONLINEAR_METHODS = ('auto', 'newton', 'picard-newton', 'picard')


def _reason_name(reason):
    for k, v in vars(PETSc.SNES.ConvergedReason).items():
        if not k.startswith('_') and v == reason and k.isupper():
            return k
    return str(reason)


class NonlinearSolveError(RuntimeError):
    """The nonlinear (SNES) solve did not converge."""
LINEAR_SOLVERS = ('auto',) + tuple(LINEAR_PRESETS)


class SteadyCoupledProblem:
    """Parameters
    ----------
    mesh : P2Mesh or Q2Mesh, full mesh (temperature).
    flow : same element, sub-mesh where Stokes is solved; must have ``parent_cells``.
    node_map : (flow.nn,) parent P2 node of every flow node.
    viscosity : callable (T_q, edot_q) -> (eta, s_e, s_T) on flow quadrature
        points; ``edot_q`` is the (nondimensional) second invariant
        sqrt(eps:eps/2), ``eta`` nondimensional, ``s_e = dln eta/dln edot``,
        ``s_T = dln eta/dT``.
    k_q, rhocp_q, H_q : (mesh.ne, nq) coefficients.
    v_fixed : (mesh.ne, nodes per cell, 2) prescribed velocity on cells outside ``flow``.
    dist : optional deepearth.distributed.DistributedMesh whose local mesh is
        ``mesh``: the problem is then solved on all its processes.  Every
        array argument and every array this class takes or returns (BCs,
        initial guess, solution) is then local: the dofs of this process's
        own and overlap cells.  Without ``dist`` everything is serial.
    hierarchy : optional nested flow meshes [coarsest, ..., flow] (replicated
        meshes, or deepearth.distributed.DistributedMesh levels whose finest is the
        flow's): with an iterative linear solver the velocity block is then
        preconditioned by geometric multigrid (``solve(velocity_pc='gmg')``,
        the default when a hierarchy is given).
    device : 'cpu' (default, or $DEEPEARTH_DEVICE), 'cuda', 'hip' or 'kokkos': the
        Jacobian, its preconditioning matrix, the SNES vectors and the
        multigrid prolongations live on the GPU (needs a GPU-enabled PETSc);
        assembly stays on the CPU.  linear_solver='auto' then means the
        'iterative' preset with GMG (hierarchy) or GAMG on the velocity and
        Jacobi on the Schur complement, as for the GPU Stokes solver.
    buoyancy : optional (Ra, (gx, gz)): Boussinesq body force Ra T g_hat.
    body_force : optional fixed body force (flow.ne, nq, 2) at the flow
        quadrature points, added to the buoyancy (e.g. a manufactured-solution
        forcing).

    MPI: each process assembles element blocks of all its local cells, but
    keeps only the rows of the dofs it owns ("owner computes"); the global
    unknowns are [u | p | T] contiguous per process.
    """

    def __init__(self, mesh, flow, node_map, viscosity, k_q, rhocp_q, H_q, v_fixed,
                 prefix='coupled_', buoyancy=None, dist=None, hierarchy=None, device=None,
                 body_force=None):
        import os
        from .parallel import GPU_MAT_TYPES
        self.mesh, self.flow, self.viscosity = mesh, flow, viscosity
        self.dist = dist
        self.hierarchy = list(hierarchy) if hierarchy else None
        self.device = device or os.environ.get('DEEPEARTH_DEVICE', 'cpu')
        if self.device != 'cpu' and self.device not in GPU_MAT_TYPES:
            raise ValueError(f"device must be 'cpu' or one of {sorted(GPU_MAT_TYPES)}")
        self.comm = dist.comm if dist is not None else PETSc.COMM_SELF
        self.rank, self.size = self.comm.getRank(), self.comm.getSize()
        self.prefix = prefix
        # element: P2-P1 triangles (6 velocity nodes, 3 pressure) or Q2-Q1
        # quadrilaterals (9 and 4); element dofs [ux (nb) | uz (nb) | p (npl) | T (nb)]
        nb, npl = flow.cells.shape[1], getattr(flow, 'npl', 3)
        if mesh.cells.shape[1] != nb:
            raise ValueError('mesh and flow sub-mesh must use the same element')
        self.nb, self.npl, self.nd = nb, npl, 3 * nb + npl
        self.NQ, self.LQ = getattr(flow, 'Nv', NQ), getattr(flow, 'Np', LQ)
        self.su, self.sp = slice(0, 2 * nb), slice(2 * nb, 2 * nb + npl)
        self.sT = slice(2 * nb + npl, 3 * nb + npl)
        self.fc = flow.parent_cells
        assert np.array_equal(node_map[flow.cells], mesh.cells[self.fc]), 'sub-mesh node order'
        other = np.ones(mesh.ne, bool)
        other[self.fc] = False
        self.oc = np.nonzero(other)[0]
        self.k_q, self.rhocp_q, self.H_q = k_q, rhocp_q, H_q
        self.nu = 2 * flow.nn
        self.offp = self.nu
        self.offT = self.nu + flow.nv
        self.n = self.offT + mesh.nn
        c = flow.cells
        Tc = mesh.cells
        self.edofs_w = np.hstack([2 * c, 2 * c + 1, self.offp + c[:, :npl], self.offT + Tc[self.fc]])
        self.edofs_o = self.offT + Tc[self.oc]
        self.pattern = CSRPattern([self.edofs_w, self.edofs_o], self.n)
        self._layout(node_map)
        # constant part: heat on the cells with prescribed velocity
        self.Ko = self._heat_matrix(self.oc, v_fixed[self.oc])
        self.data_o = self.pattern.assemble_part(1, self.Ko)
        self.fo = np.einsum('eq,qa->ea', mesh.wdet[self.oc] * H_q[self.oc], self.NQ)
        self.fw = np.einsum('eq,qa->ea', mesh.wdet[self.fc] * H_q[self.fc], self.NQ)
        # Boussinesq buoyancy: body force Ra * T * g_hat on the flow, with
        # buoyancy = (Ra, (gx, gz)) giving the direction in which hot material
        # is pushed (e.g. (0, 1) for z = height).  None for kinematic models.
        if buoyancy is not None:
            Ra, gdir = buoyancy
            gdir = np.asarray(gdir, float)
            w = flow.wdet
            # Kb[e, a(2nb), b(nb)] = -int Ra (N_a e_comp . g) N_b  (R_u gets -f)
            Kb = np.zeros((flow.ne, 2 * nb, nb))
            M = np.einsum('eq,qa,qb->eab', w, self.NQ, self.NQ)
            Kb[:, :nb, :] = -Ra * gdir[0] * M
            Kb[:, nb:, :] = -Ra * gdir[1] * M
            self.Kb = Kb
        else:
            self.Kb = None
        # optional fixed body force f (flow cells, quadrature points, (ne,nq,2)),
        # e.g. a manufactured-solution forcing: R_u gets -int N_a f
        if body_force is not None:
            fq = np.asarray(body_force, float)
            wN = np.einsum('eq,qa->eqa', flow.wdet, self.NQ)
            self.fu = np.concatenate([np.einsum('eqa,eq->ea', wN, fq[..., 0]),
                                      np.einsum('eqa,eq->ea', wN, fq[..., 1])], axis=1)
        else:
            self.fu = None
        # geometry of the flow cells
        G = flow.dNx
        gx, gz = G[..., 0], G[..., 1]
        ne, nq = gx.shape[:2]
        B = np.zeros((ne, nq, 3, 2 * nb))
        B[..., 0, :nb] = gx
        B[..., 1, nb:] = gz
        B[..., 2, :nb] = gz
        B[..., 2, nb:] = gx
        self.B = B
        self.BD = B * _D[:, None]
        self.div = np.concatenate([gx, gz], axis=-1)               # (ne,nq,2nb)
        self.Kpu = -np.einsum('eq,qi,eqb->eib', flow.wdet, self.LQ, self.div)
        self.bc_dofs = np.zeros(0, np.int64)
        self.bc_vals = np.zeros(0)
        self.stats = {}
        # compiled element kernels (deepearth/_c/kernels.c) when a C compiler is
        # available and the flow cells carry the same geometry as the heat
        # mesh; otherwise the numpy kernels below
        from . import ckernels
        self._data_c = None
        self.use_c = bool(ckernels.available() and not getattr(self, 'force_numpy', False)
                          and np.allclose(flow.dNx, mesh.dNx[self.fc], rtol=1e-12, atol=0)
                          and np.allclose(flow.wdet, mesh.wdet[self.fc], rtol=1e-12, atol=0))

    # ---- boundary conditions ---------------------------------------------------
    def set_velocity_bc(self, nodes, ux, uz):
        nodes = np.asarray(nodes, np.int64)
        self._add_bc(np.concatenate([2 * nodes, 2 * nodes + 1]),
                     np.concatenate([np.broadcast_to(ux, nodes.shape), np.broadcast_to(uz, nodes.shape)]))

    def set_temperature_bc(self, nodes, values):
        nodes = np.asarray(nodes, np.int64)
        self._add_bc(self.offT + nodes, np.broadcast_to(values, nodes.shape))

    def pin_pressure(self, vertex=0, value=0.0, point=None):
        """Fix the pressure null space (closed box) by pinning one vertex of
        the flow mesh: local ``vertex``, or the vertex nearest ``point``
        (required with a distributed mesh; ties go to the lowest global
        number).  Direct solvers keep the pin; iterative ones drop it (it
        spoils the Schur preconditioner), solve the consistent singular
        system and shift the pressure afterwards."""
        if point is None:
            if self.size > 1:
                raise ValueError('with a distributed mesh give the pin as point=(x, z)')
            self._pin = (self.offp + int(vertex), float(value))
            return
        from .distributed import allreduce_max
        nv = self.flow.nv
        dist = np.hypot(*(self.flow.x[:nv] - np.asarray(point, float)).T)
        best = dist.min() if nv else np.inf
        dmin = -allreduce_max([-best], self.comm)[0] if self.size > 1 else best
        cand = self._fvid[dist <= dmin * (1 + 1e-12) + 1e-300]
        cmin = cand.min() if len(cand) else np.inf
        g = -allreduce_max([-cmin], self.comm)[0] if self.size > 1 else cmin
        loc = np.nonzero(self._fvid == g)[0]
        self._pin = (self.offp + int(loc[0]) if len(loc) else None, float(value))

    # ---- parallel layout ---------------------------------------------------------
    def _layout(self, node_map):
        """Global numbers of the local dofs (l2g), my row range, and the CSR
        of my rows (columns in global numbers)."""
        flow, mesh = self.flow, self.mesh
        if self.dist is None:
            self.l2g = np.arange(self.n)
            self.rstart, self.rend, self.N = 0, self.n, self.n
            self.nu_own, self.np_own = self.nu, flow.nv
            self.N_T = mesh.nn
            self._fvid = np.arange(flow.nv)
        else:
            d = self.dist
            in_f = np.zeros(mesh.nn, bool)
            in_f[node_map] = True
            fid, fr = d.subset_ids(in_f, 'node')
            in_fv = np.zeros(mesh.nv, bool)
            in_fv[node_map[:flow.nv]] = True
            fvid, fvr = d.subset_ids(in_fv, 'vertex')
            fid, fvid = fid[node_map], fvid[node_map[:flow.nv]]
            nr = d.node_ranges
            nf_r, nfv_r, nn_r = np.diff(fr), np.diff(fvr), np.diff(nr)
            start = np.concatenate([[0], np.cumsum(2 * nf_r + nfv_r + nn_r)])
            of = np.searchsorted(fr, fid, side='right') - 1
            ug = start[of] + 2 * (fid - fr[of])
            ov = np.searchsorted(fvr, fvid, side='right') - 1
            pg = start[ov] + 2 * nf_r[ov] + (fvid - fvr[ov])
            ot = d.owner
            tg = start[ot] + 2 * nf_r[ot] + nfv_r[ot] + (d.gnode - nr[ot])
            self.l2g = np.concatenate([np.column_stack([ug, ug + 1]).ravel(), pg, tg])
            r = self.rank
            self.rstart, self.rend, self.N = int(start[r]), int(start[r + 1]), int(start[-1])
            self.nu_own, self.np_own = 2 * int(nf_r[r]), int(nfv_r[r])
            self.N_T = int(nr[-1])
            self._fvid = fvid
            self._fnid, self._fnode = fid, np.asarray(node_map)
        from .distributed import OwnedRows
        self.rows = OwnedRows(self.l2g, self.rstart, self.rend, self.N, self.pattern, self.comm)
        self.nloc, self.row_order = self.rows.nloc, self.rows.row_order

    def _create_mat(self):
        return self.rows.create_mat()

    def _update_mat(self, A, data):
        self.rows.update_mat(A, data)

    def to_local(self, X):
        """Values of a global vector at this process's local dofs."""
        return self.rows.to_local(X)

    def norm(self, R):
        """Global 2-norm of a local residual array (my rows only)."""
        return self.rows.norm(R)

    def _add_bc(self, d, v):
        self.bc_dofs = np.concatenate([self.bc_dofs, d])
        self.bc_vals = np.concatenate([self.bc_vals, v])

    def _finalize_bcs(self, keep_pin=True):
        dofs, vals = self.bc_dofs, self.bc_vals
        pin = getattr(self, '_pin', None)
        if pin is not None and keep_pin and pin[0] is not None:
            dofs, vals = np.append(dofs, pin[0]), np.append(vals, pin[1])
        d, idx = np.unique(dofs[::-1], return_index=True)
        self._bcd, self._bcv = d, vals[::-1][idx]
        self.pattern.set_dirichlet(d)

    # ---- element kernels ---------------------------------------------------------
    # Element integrals are written as batched matrix products (numpy matmul
    # -> BLAS) over all cells at once: sum_q w_q X_q^T Y_q = (w X)^T Y with
    # the quadrature (and component) axes flattened.

    @staticmethod
    def _wtw(w, X, Y):
        """sum_q w[e,q] X[e,q,...,a] Y[e,q,...,b] -> (ne,a,b); X, Y (ne,nq,m,n)."""
        ne = X.shape[0]
        if ne == 0:
            return np.zeros((0, X.shape[-1], Y.shape[-1]))
        Xw = (X * w.reshape(w.shape + (1,) * (X.ndim - 2))).reshape(ne, -1, X.shape[-1])
        return np.matmul(Xw.transpose(0, 2, 1), Y.reshape(ne, -1, Y.shape[-1]))

    def _heat_geometry(self, cells):
        m = self.mesh
        return m.dNx[cells].transpose(0, 1, 3, 2)          # (ne,nq,2,nb)

    def _heat_matrix(self, cells, v_e):
        m = self.mesh
        Gt = self._heat_geometry(cells)
        w = m.wdet[cells]
        v_q = np.matmul(self.NQ, v_e)                        # (ne,nq,2)
        K = self._wtw(w * self.k_q[cells], Gt, Gt)
        vg = np.einsum('eqk,eqkb->eqb', v_q, Gt)             # v . grad N_b
        K += self._wtw(w * self.rhocp_q[cells], np.broadcast_to(self.NQ, vg.shape)[..., None, :],
                       vg[..., None, :])
        return K

    def split(self, x):
        u = x[:self.nu].reshape(-1, 2)
        return u, x[self.offp:self.offT], x[self.offT:]

    def _state(self, x):
        """Strain rates, viscosity and derived quantities on flow cells."""
        u, p, T = self.split(x)
        c = self.flow.cells
        ue = np.concatenate([u[c, 0], u[c, 1]], axis=1)                  # (ne,2nb)
        if self.use_c:
            from . import ckernels
            Te = T[self.mesh.cells[self.fc]]
            eps, edot, T_q, gT, vq = ckernels.coupled_qp(self.flow.dNx, self.NQ, ue, Te)
            eta, s_e, s_T = self.viscosity(T_q, edot)
            shp = edot.shape
            return dict(ue=ue, eps=eps, edot=edot, Te=Te, eta=np.broadcast_to(eta, shp),
                        s_e=np.broadcast_to(s_e, shp), s_T=np.broadcast_to(s_T, shp),
                        v_e=u[c], gT=gT, vq=vq, p=p[c[:, :self.npl]])
        eps = np.matmul(self.B, ue[:, None, :, None])[..., 0]            # (ne,nq,3)
        edot = np.sqrt(np.maximum(0.5 * np.sum(eps * eps * _D, axis=-1), 0.0))
        Te = T[self.mesh.cells[self.fc]]
        T_q = Te @ self.NQ.T                                              # (ne,nq)
        eta, s_e, s_T = self.viscosity(T_q, edot)
        v_e = u[c]
        Gt = self._heat_geometry(self.fc)
        gT = np.matmul(Gt, Te[:, None, :, None])[..., 0]                 # (ne,nq,2)
        return dict(ue=ue, eps=eps, edot=edot, Te=Te, eta=eta, s_e=s_e, s_T=s_T,
                    v_e=v_e, gT=gT, p=p[c[:, :self.npl]])

    def _flow_blocks(self, st, newton, schur_mass=False):
        """Element Jacobian (ne,nd,nd) on the flow cells (Picard or Newton),
        and optionally the Schur-complement preconditioning matrix."""
        fl = self.flow
        w = fl.wdet
        eta = st['eta']
        ne = fl.ne
        nb, U, Pp, Tt = self.nb, self.su, self.sp, self.sT
        NQ_, LQ_ = self.NQ, self.LQ
        J = np.zeros((ne, self.nd, self.nd))
        J[:, U, U] = 2.0 * self._wtw(w * eta, self.BD, self.B)
        J[:, Pp, U] = self.Kpu
        J[:, U, Pp] = self.Kpu.transpose(0, 2, 1)
        J[:, Tt, Tt] = self._heat_matrix(self.fc, st['v_e'])
        P = None
        if schur_mass:
            # Preconditioning matrix: the Picard (isotropic, SPD) velocity
            # block even for Newton -- AMG handles it far better than the
            # anisotropic Newton block (cf. Fraters et al. 2019) -- and the
            # viscosity-weighted pressure mass matrix for the Schur complement.
            # P must keep J's off-diagonal blocks (B, B^T, u-T couplings):
            # PCFIELDSPLIT takes them from Pmat, and the multiplicative
            # [u | p | T] sweep is then the block lower-triangular Schur
            # preconditioner (with zero B blocks it would be block-diagonal).
            P = J.copy()
            inv = (w / eta).sum(1, keepdims=True) / w.sum(1, keepdims=True)
            P[:, Pp, Pp] = -np.einsum('eq,qi,qj->eij', w * inv, LQ_, LQ_)
        if newton:
            g = np.matmul(st['eps'][..., None, :], self.BD)[..., 0, :]    # (ne,nq,2nb)
            e2 = np.maximum(st['edot'] ** 2, 1e-300)
            J[:, U, U] += self._wtw(w * eta * st['s_e'] / e2, g[..., None, :], g[..., None, :])
            NQb = np.broadcast_to(NQ_, (ne,) + NQ_.shape)[..., None, :]
            J[:, U, Tt] += 2.0 * self._wtw(w * eta * st['s_T'], g[..., None, :], NQb)
        # heat depends on u through u.grad T: exact in both modes (it is cheap
        # and the Picard phase then still couples T to the new velocity)
        wr = w * self.rhocp_q[self.fc]
        NQb = np.broadcast_to(NQ_, (ne,) + NQ_.shape)[..., None, :]
        J[:, Tt, :nb] += self._wtw(wr * st['gT'][..., 0], NQb, NQb)
        J[:, Tt, nb:2 * nb] += self._wtw(wr * st['gT'][..., 1], NQb, NQb)
        if self.Kb is not None:
            J[:, U, Tt] += self.Kb
        if P is not None:     # same couplings as J outside the velocity block
            P[:, Tt, U] = J[:, Tt, U]
            P[:, U, Tt] = J[:, U, Tt]
        return J, P

    # ---- SNES callbacks -------------------------------------------------------------
    def residual_array(self, x, st=None):
        """Matrix-free residual (element vectors straight from fields)."""
        st = self._state(x) if st is None else st
        if self.use_c and 'vq' in st:
            return self._residual_c(x, st)
        fl = self.flow
        w = fl.wdet
        ne = fl.ne
        U, Pp, Tt = self.su, self.sp, self.sT
        Rw = np.empty((ne, self.nd))
        # R_u = int 2 eta eps(v):eps(u) - p div v ; R_p = -int q div u
        sig = (2.0 * w * st['eta'])[..., None] * st['eps']                  # (ne,nq,3)
        Rw[:, U] = np.matmul(sig[..., None, :], self.BD)[..., 0, :].sum(axis=1)
        Rw[:, U] += np.matmul(self.Kpu.transpose(0, 2, 1), st['p'][..., None])[..., 0]
        Rw[:, Pp] = np.matmul(self.Kpu, st['ue'][..., None])[..., 0]
        # R_T = int k grad w.grad T + rho_cp w v.grad T - H w
        Gt = self._heat_geometry(self.fc)
        gT = st['gT']
        kq = (w * self.k_q[self.fc])[..., None] * gT                        # (ne,nq,2)
        Rw[:, Tt] = np.matmul(kq[..., None, :], Gt)[..., 0, :].sum(axis=1)
        vq = np.matmul(self.NQ, st['v_e'])
        adv = w * self.rhocp_q[self.fc] * np.sum(vq * gT, axis=-1)          # (ne,nq)
        Rw[:, Tt] += adv @ self.NQ - self.fw
        if self.Kb is not None:
            Rw[:, U] += np.matmul(self.Kb, st['Te'][..., None])[..., 0]
        if self.fu is not None:
            Rw[:, U] -= self.fu
        Ro = np.matmul(self.Ko, x[self.edofs_o][..., None])[..., 0] - self.fo
        R = self.pattern.assemble_vector([Rw, Ro])
        R[self._bcd] = x[self._bcd] - self._bcv
        return R

    def _residual_c(self, x, st):
        from . import ckernels
        fl, fc = self.flow, self.fc
        w = fl.wdet
        U, Pp, Tt = self.su, self.sp, self.sT
        Rw = ckernels.coupled_res(fl.dNx, self.NQ, self.npl, w * st['eta'], st['eps'],
                                  w * self.k_q[fc], w * self.rhocp_q[fc], st['vq'], st['gT'])
        Rw[:, U] += np.matmul(self.Kpu.transpose(0, 2, 1), st['p'][..., None])[..., 0]
        Rw[:, Pp] = np.matmul(self.Kpu, st['ue'][..., None])[..., 0]
        Rw[:, Tt] -= self.fw
        if self.Kb is not None:
            Rw[:, U] += np.matmul(self.Kb, st['Te'][..., None])[..., 0]
        if self.fu is not None:
            Rw[:, U] -= self.fu
        Ro = np.matmul(self.Ko, x[self.edofs_o][..., None])[..., 0] - self.fo
        R = self.pattern.assemble_vector([Rw, Ro])
        R[self._bcd] = x[self._bcd] - self._bcv
        return R

    def _time_coeffs(self):
        """(theta, mass coefficient) of the energy equation; (1, 0) when steady."""
        return 1.0, 0.0

    def _jacobian_c(self, st, newton, schur_mass):
        """CSR values of the Jacobian (and of the preconditioning matrix)
        with the compiled kernel; same matrices as _flow_blocks + assembly."""
        from . import ckernels
        fl, fc = self.flow, self.fc
        w = fl.wdet
        P = self.pattern
        if self._data_c is None:          # state-independent couplings
            Kc = np.zeros((fl.ne, self.nd, self.nd))
            Kc[:, self.sp, self.su] = self.Kpu
            Kc[:, self.su, self.sp] = self.Kpu.transpose(0, 2, 1)
            if self.Kb is not None:
                Kc[:, self.su, self.sT] += self.Kb
            self._data_c = P.assemble_part(0, Kc)
        data = self._data_c + self.data_o
        dp = data.copy() if schur_mass else None
        eta = st['eta']
        wn = wnT = winv = None
        if newton:
            e2 = np.maximum(st['edot'] ** 2, 1e-300)
            wn = w * eta * st['s_e'] / e2
            wnT = w * eta * st['s_T']
        if schur_mass:
            winv = w * ((w / eta).sum(1, keepdims=True) / w.sum(1, keepdims=True))
        theta, mcoef = self._time_coeffs()
        ckernels.coupled_jac(fl.dNx, self.NQ, self.LQ, w * eta, wn, wnT, st['eps'], w * self.k_q[fc],
                             w * self.rhocp_q[fc], st['vq'], st['gT'], winv, theta, mcoef,
                             P.perm[P._offsets[0]:P._offsets[1]], data, dp)
        return data, dp

    def _formFunction(self, snes, X, F):
        t = time.perf_counter()
        F.setArray(self.residual_array(self.to_local(X))[self.row_order])
        self.stats['t_residual'] += time.perf_counter() - t

    def _formJacobian(self, snes, X, J, P):
        t = time.perf_counter()
        x = self.to_local(X)
        newton = self._newton
        self.stats['newton_its' if newton else 'picard_its'] += 1
        st = self._state(x)
        if self.use_c and 'vq' in st:
            data, dp = self._jacobian_c(st, newton, self._schur_mass)
        else:
            Jw, Pw = self._flow_blocks(st, newton, schur_mass=self._schur_mass)
            data = self.pattern.assemble_part(0, Jw) + self.data_o
            dp = self.pattern.assemble_part(0, Pw) + self.data_o if self._schur_mass else None
        data, _ = self.pattern.apply_dirichlet(data)
        self._update_mat(J, data)
        if self._schur_mass:
            dp, _ = self.pattern.apply_dirichlet(dp)
            self._update_mat(P, dp)
        self.stats['t_jacobian'] += time.perf_counter() - t

    def solve(self, x0, method='auto', rtol=1e-8, atol=1e-12, max_it=100,
              switch_rtol=1e-3, max_picard=30, max_restarts=3, linear_solver='block-direct',
              options=None, monitor=False, newton_budget=15, newton_stall=4, velocity_pc='auto'):
        """Solve from initial guess x0 (BC values are imposed on it).

        picard-newton runs two SNES phases: (1) Picard steps with full step
        length (a Picard step is not a descent direction for ``|F|``, so a
        backtracking line search must not be used on it) until
        ``|F|`` < switch_rtol ``|F0|``; (2) Newton with a backtracking line search.
        If Newton fails, more Picard steps are taken (switch_rtol / 10) and
        Newton is retried, up to ``max_restarts`` times.

        auto: Newton first, then picard-newton from x0 if Newton fails.  Newton
        is given up after ``newton_budget`` steps, or as soon as
        ``newton_stall`` consecutive steps each reduce ``|F|`` by less than 2x
        (damped, far from the quadratic regime); ``stats['fallback']`` says
        whether it fell back.

        velocity_pc: preconditioner of the velocity block for the iterative
        presets ('block-iterative', 'iterative'): 'hypre' (BoomerAMG), 'gamg',
        'gmg' (geometric multigrid on ``hierarchy``), any other PETSc PC type,
        or 'auto' (gmg when a hierarchy was given, else the preset's hypre).  Ignored by the
        direct presets."""
        if method not in NONLINEAR_METHODS:
            raise ValueError(f'unknown nonlinear solver {method!r}')
        self.stats = dict(t_residual=0.0, t_jacobian=0.0, picard_its=0, newton_its=0, t_snes=0.0,
                          lin_its=0)
        if linear_solver not in LINEAR_SOLVERS:
            raise ValueError(f'unknown linear solver {linear_solver!r}; choose one of {LINEAR_SOLVERS}')
        gpu = {}
        if self.device != 'cpu' and linear_solver == 'auto':
            # sparse direct factorizations stay on the host: iterate on the GPU
            linear_solver = 'iterative'
            gpu = {'fieldsplit_p_pc_type': 'jacobi'}
            if velocity_pc == 'auto' and not self.hierarchy:
                # no mesh hierarchy: smoothed-aggregation AMG.  With PETSc's
                # defaults GAMG needs ~10x the outer iterations of BoomerAMG
                # on the Newton Jacobian (power-law box); these settings bring
                # it to ~2x.  A hierarchy (GMG) is the better choice on GPUs.
                velocity_pc = 'gamg'
                gpu.update({'fieldsplit_u_pc_gamg_threshold': 0.05,
                            'fieldsplit_u_mg_levels_ksp_chebyshev_esteig': '0,0.2,0,1.1',
                            'fieldsplit_u_mg_levels_ksp_max_it': 2})
        if linear_solver == 'auto':
            from .solvers import AUTO_DIRECT_MAX_DOFS
            nstokes = self.N - self.N_T
            kind = 'block-direct' if nstokes <= AUTO_DIRECT_MAX_DOFS * self.size else 'block-iterative'
            if kind == 'block-iterative':
                try:
                    return self.solve(x0, method, rtol, atol, max_it, switch_rtol, max_picard,
                                      max_restarts, kind, options, monitor, newton_budget, newton_stall,
                                      velocity_pc)
                except RuntimeError:
                    kind = 'block-direct'
            return self.solve(x0, method, rtol, atol, max_it, switch_rtol, max_picard,
                              max_restarts, kind, options, monitor, newton_budget, newton_stall, velocity_pc)
        self.stats['linear_solver'] = linear_solver
        direct = linear_solver in ('direct', 'block-direct')
        self._finalize_bcs(keep_pin=direct)
        x = np.array(x0, float)
        x[self._bcd] = self._bcv
        opts = dict(LINEAR_PRESETS[linear_solver], **gpu)
        self.stats['device'] = self.device
        self._gmg = False
        if 'fieldsplit_u_pc_type' in opts:              # iterative presets: velocity block
            vpc = velocity_pc
            if vpc == 'auto':
                vpc = 'gmg' if self.hierarchy else opts['fieldsplit_u_pc_type']
            if vpc == 'gmg':
                if not self.hierarchy:
                    raise ValueError("velocity_pc='gmg' needs SteadyCoupledProblem(..., hierarchy=[...])")
                opts['fieldsplit_u_pc_type'] = 'python'
                self._gmg = True
            else:                                       # hypre, gamg, lu, or any PETSc PC type
                opts['fieldsplit_u_pc_type'] = vpc
                if vpc == 'lu':
                    opts['fieldsplit_u_pc_factor_mat_solver_type'] = 'mumps'
            self.stats['velocity_pc'] = vpc
        opts.update(options or {})
        if opts.get('fieldsplit_u_pc_type') != 'python':
            self._gmg = False
        persistent = getattr(self, 'persistent', False)
        key = (linear_solver, tuple(sorted((k, str(v)) for k, v in opts.items())), self._gmg)
        if persistent and getattr(self, '_pkey', None) == key:
            pass                              # matrices, vectors and SNES objects are kept
        else:
            self.release()
            self._setup(opts)
            self._pkey = key if persistent else None
            self._snes_cache = {}
        self._monitor = monitor
        F0 = self.norm(self.residual_array(x))
        self.stats['F0'] = float(F0)
        target = max(rtol * F0, atol)
        try:
            if method == 'picard':
                x, ok = self._phase(x, False, target, max_it, 'basic')
            elif method == 'newton':
                x, ok = self._phase(x, True, target, max_it, None)
            else:
                ok = False
                if method == 'auto':
                    self.stats['fallback'] = False
                    try:
                        xn, ok = self._phase(x, True, target, min(max_it, newton_budget), None,
                                             stall=newton_stall)
                        ok = ok and np.all(np.isfinite(xn))
                    except (PETSc.Error, FloatingPointError, ValueError, RuntimeError):
                        ok = False
                    if ok:
                        x = xn
                    else:
                        self.stats['fallback'] = True
                        self.stats['newton_its_failed'] = self.stats['newton_its']
                        if monitor:
                            print('  auto: Newton from the initial guess failed; '
                                  'restarting with picard-newton', flush=True)
                if not ok:
                    x, ok = self._picard_newton(x, F0, target, max_it, switch_rtol, max_picard,
                                                max_restarts, monitor)
        finally:
            if not persistent:
                self._teardown()
                self._pkey = None
        self.stats['its'] = self.stats['picard_its'] + self.stats['newton_its']
        self.stats['F_rel'] = float(self.norm(self.residual_array(x)) / F0)
        if not ok:
            hint = (" Pure Newton needs a good initial guess; use method='picard-newton'."
                    if method == 'newton' else '')
            last = self.stats.get('F_last', np.inf) / F0 if F0 > 0 else np.inf
            where = (f'; the last solve reached {last:.1e} and stopped with {self.stats["snes_reason"]}'
                     if last < self.stats['F_rel'] else '')
            raise NonlinearSolveError(f'nonlinear solve did not converge '
                               f'(|F|/|F0| = {self.stats["F_rel"]:.1e}{where}).{hint}')
        pin = getattr(self, '_pin', None)
        if pin is not None and not direct:        # restore the pinned pressure value
            own = pin[0] is not None and self.rstart <= self.l2g[pin[0]] < self.rend
            shift = (x[pin[0]] - pin[1]) if own else 0.0
            if self.size > 1:
                from .distributed import allreduce_sum
                tot = allreduce_sum([shift, float(own)], self.comm)
                shift = tot[0] / max(tot[1], 1.0)
            x[self.offp:self.offT] -= shift
        return x

    def _picard_newton(self, x, F0, target, max_it, switch_rtol, max_picard, max_restarts, monitor):
        sw, ok = switch_rtol, False
        for attempt in range(max_restarts + 1):
            x, _ = self._phase(x, False, max(sw * F0, target), max_picard, 'basic')
            self.stats.setdefault('switch_it', self.stats['picard_its'])
            x_save = x.copy()
            x, ok = self._phase(x, True, target, max_it, None)
            if ok:
                break
            x, sw = x_save, sw * 0.1
            if monitor:
                print(f'  Newton failed; more Picard steps (switch at {sw:.0e} |F0|)', flush=True)
        self.stats['restarts'] = attempt
        return x, ok

    def _setup(self, options):
        opts = PETSc.Options()
        defaults = {'snes_linesearch_type': 'bt', 'snes_stol': 0.0}
        if options:
            defaults.update(options)
        self._inserted = []
        for k, v in defaults.items():
            if not opts.hasName(self.prefix + k):
                opts.setValue(self.prefix + k, v)
                self._inserted.append(self.prefix + k)
        self._split = opts.getString(self.prefix + 'pc_type', 'lu') == 'fieldsplit'
        # three-field split [u | p | T] (iterative Stokes): needs the
        # viscosity-weighted pressure mass matrix in the preconditioning matrix
        self._three = self._split and opts.hasName(self.prefix + 'fieldsplit_p_pc_type')
        self._schur_mass = self._three
        self._J = self._create_mat()
        self._P = self._create_mat() if self._schur_mass else self._J
        if self.device != 'cpu':
            from .parallel import to_device
            to_device(self._J, self.device)
            if self._P is not self._J:
                to_device(self._P, self.device)
            self._X, self._F = self._J.createVecs()     # device vectors
        else:
            self._F = PETSc.Vec().createMPI((self.nloc, self.N), comm=self.comm)
            self._X = self._F.duplicate()

    def release(self):
        """Free the matrices, vectors and solvers a persistent problem keeps
        between solves (``self.persistent = True``, e.g. for time stepping:
        symbolic factorizations and preconditioner set-up are then reused)."""
        if getattr(self, '_pkey', None) is not None:
            for snes in getattr(self, '_snes_cache', {}).values():
                snes.destroy()
            self._snes_cache = {}
            self._teardown()
            self._pkey = None

    def _teardown(self):
        opts = PETSc.Options()
        for k in self._inserted:      # leave the options database as we found it
            opts.delValue(k)
        for o in {id(self._J): self._J, id(self._P): self._P}.values():
            o.destroy()
        self._F.destroy()
        self._X.destroy()
        self.rows.destroy()

    def _phase(self, x, newton, fatol, max_it, linesearch, stall=None):
        """One SNES solve with a fixed linearization (Picard or Newton).
        stall=k: stop (as diverged) after k consecutive steps that each reduce
        ``|F|`` by less than 2x."""
        self._newton = newton
        name = 'Newton' if newton else 'Picard'
        ckey = (newton, linesearch)
        cache = self._snes_cache if (getattr(self, '_pkey', None) is not None and not stall) else None
        if cache is not None and ckey in cache:
            snes = cache[ckey]
            snes.setTolerances(rtol=0.0, atol=fatol, max_it=max_it)
            self._linear_floor(snes, fatol)
            return self._run_snes(snes, x, newton, keep=True)
        snes = PETSc.SNES().create(comm=self.comm)
        snes.setOptionsPrefix(self.prefix)
        snes.setFunction(self._formFunction, self._F)
        snes.setJacobian(self._formJacobian, self._J, self._P)
        if self._monitor and self.rank == 0:
            snes.setMonitor(lambda s, it, fn: print(f'  {name} {it:3d}  |F| = {fn:.3e}', flush=True))
        if self._split:
            pc = snes.getKSP().getPC()
            pc.setType('fieldsplit')
            c, r0, nu, npr = self.comm, self.rstart, self.nu_own, self.np_own
            iT = PETSc.IS().createStride(self.nloc - nu - npr, r0 + nu + npr, 1, comm=c)
            if self._three:     # [u | p | T]
                iu = PETSc.IS().createStride(nu, r0, 1, comm=c)
                iu.setBlockSize(2)
                ip = PETSc.IS().createStride(npr, r0 + nu, 1, comm=c)
                pc.setFieldSplitIS(('u', iu), ('p', ip), ('T', iT))
            else:               # [Stokes (u,p) | T]
                iup = PETSc.IS().createStride(nu + npr, r0, 1, comm=c)
                pc.setFieldSplitIS(('up', iup), ('T', iT))
        opts = PETSc.Options()
        key = self.prefix + 'snes_linesearch_type'
        user_ls = opts.getString(key, 'bt')
        if linesearch is not None:
            opts.setValue(key, linesearch)
        snes.setFromOptions()
        opts.setValue(key, user_ls)
        if self._gmg:
            # the fieldsplit sub-solvers exist only after a set-up with the
            # operators; the velocity PC (PCPYTHON) is configured lazily, so
            # the multigrid context can be attached now
            from .gmg import VelocityGMG
            ksp = snes.getKSP()
            ksp.setOperators(self._J, self._P)
            ksp.setUp()
            uk = ksp.getPC().getFieldSplitSubKSP()[0]
            # two smoothing sweeps: the coupled Jacobian's velocity block has the
            # full (Newton) viscosity variation; 2 sweeps cut the outer its ~35%
            uk.getPC().setPythonContext(VelocityGMG(self.hierarchy, self.comm, self.prefix + 'gmg_',
                                                    options={'mg_levels_ksp_max_it': 2},
                                                    device=self.device))
        snes.setTolerances(rtol=0.0, atol=fatol, max_it=max_it)
        self._linear_floor(snes, fatol)
        if stall:
            hist = []

            def test(snes, it, norms):
                fnorm = norms[2]
                hist.append(fnorm)
                if not np.isfinite(fnorm):
                    return PETSc.SNES.ConvergedReason.DIVERGED_FNORM_NAN
                if fnorm <= fatol:
                    return PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS
                if it >= max_it:
                    return PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT
                if len(hist) > stall and all(hist[-i] > 0.5 * hist[-i - 1] for i in range(1, stall + 1)):
                    self.stats['newton_stalled'] = True
                    return PETSc.SNES.ConvergedReason.DIVERGED_DTOL
                return PETSc.SNES.ConvergedReason.CONVERGED_ITERATING
            snes.setConvergenceTest(test)
        if cache is not None:
            cache[ckey] = snes
        return self._run_snes(snes, x, newton, keep=cache is not None)

    def _linear_floor(self, snes, fatol):
        """Absolute tolerance of the linear solve: 1 % of the nonlinear target.

        The Krylov tolerance is relative to the current residual, so close to
        convergence (``|F|`` near the target) it asks for a residual far below the
        target, which an iterative solver may not reach in floating point: it
        then stagnates until max_it and the whole Newton solve is reported as
        failed one step from convergence (seen with some BLAS kernels).  A
        linear residual of 1 % of the target is all the Newton step needs.  A
        user's own ksp_atol option wins."""
        if PETSc.Options().hasName(self.prefix + 'ksp_atol'):
            return
        ksp = snes.getKSP()
        rtol, _, dtol, mit = ksp.getTolerances()
        ksp.setTolerances(rtol=rtol, atol=0.01 * fatol, divtol=dtol, max_it=mit)

    def _run_snes(self, snes, x, newton, keep):
        self._newton = newton
        self._X.setArray(x[self.row_order])
        t = time.perf_counter()
        snes.solve(None, self._X)
        self.stats['t_snes'] += time.perf_counter() - t
        self.stats['lin_its'] += snes.getLinearSolveIterations()
        reason = snes.getConvergedReason()
        ok = reason > 0
        self.stats['snes_reason'] = _reason_name(reason)
        self.stats['F_last'] = float(snes.getFunctionNorm())
        x_new = self.to_local(self._X)
        if not keep:
            snes.destroy()
        if newton and not ok:
            return x, False
        return x_new, ok
