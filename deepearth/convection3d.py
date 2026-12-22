"""Steady 3D Boussinesq convection in a box (Q2-Q1 hexahedra) and the
Busse et al. (1994) benchmark.

Nondimensional equations (z up, layer depth 1):

    -div(2 eta e(u)) + grad p = Ra T e_z,   div u = 0,   u . grad T = lap T

T = 1 at z = 0, T = 0 at z = 1, insulated sides; velocity rigid (no-slip) or
free slip at top and bottom, free slip (mirror symmetry) on the sides.

The steady state is found by Picard iteration: Stokes with the current
temperature (deepearth.stokes3d), then the steady advection-diffusion
equation with that velocity (Q2, streamline-upwind Petrov-Galerkin).  The
temperature update is accelerated with Anderson mixing (depth 5, mixing
0.6), which cuts the Picard count from ~185 to ~20 on the Busse cases.

Reference values: Busse et al. (1994) standard values, as tabulated with
their uncertainties by Kameyama, Kageyama & Sato (2005, arXiv:physics/0410249,
Table 2).
"""
import time

import numpy as np
from petsc4py import PETSc

from . import hex as hx
from . import hexdist
from . import linalg
from .distributed import OwnedRows, allreduce_sum
from .stokes3d import StokesProblem3D, _csr_pattern, _Pattern, attach_layout, CHUNK

# Busse et al. (1994) benchmark standard values (rigid top and bottom, mirror-symmetric sides)
BUSSE = {
    '1a': dict(Ra=3e4, a=1.0079, b=0.6283, r_eta=1.0,
               ref={'Nu': (3.5374, 0.0005), 'Vrms': (40.999, 0.004), 'w(0,0,0.5)': (116.625, 0.030),
                    'w(0,b,0.5)': (40.500, 0.030), 'T(0,0,0.5)': (0.80130, 0.00005),
                    'T(0,b,0.5)': (0.61876, 0.00005), 'Q(0,0)': (6.7127, 0.05), 'Q(a,0)': (1.5080, 0.05),
                    'Q(0,b)': (3.1740, 0.05), 'Q(a,b)': (0.7140, 0.05)}),
    '2': dict(Ra=2e4, a=1.0, b=1.0, r_eta=20.0,
              ref={'Nu': (3.0393, 0.0050), 'Vrms': (35.13, 0.05), 'w(0,0,0.5)': (165.9, 1.0),
                   'w(0,b,0.5)': (-26.72, 0.1), 'w(a,b,0.5)': (-58.23, 0.1), 'T(0,0,0.5)': (0.90529, 0.0010),
                   'T(0,b,0.5)': (0.49565, 0.0010), 'T(a,b,0.5)': (0.23925, 0.0010), 'Q(0,0)': (5.834, 0.015),
                   'Q(a,0)': (1.714, 0.015), 'Q(a,b)': (0.768, 0.015)}),
}


# Every reference a convection3d run can be compared with: setup and published (value, uncertainty).
# blankenbach_1a: the 2D Blankenbach et al. (1989) case 1a (Table 9, as distributed with ASPECT; best
# estimates, no uncertainty given) in a 3D box with free slip everywhere and an x-only perturbation, as
# used by the GAUZZ code paper (Lee et al. 2026, 1 x 0.4 x 1 box): the steady state is y-invariant rolls.
REFERENCES = {f'busse_{k}': dict(v, rigid=True) for k, v in BUSSE.items()}
REFERENCES['blankenbach_1a'] = dict(Ra=1e4, a=1.0, b=None, r_eta=1.0, rigid=False,
                                    ref={'Nu': (4.884409, 0.0), 'Vrms': (42.864947, 0.0)})


def busse_viscosity(r_eta):
    """Case 2 law eta(T) = exp[Q/(T + G) - Q/(0.5 + G)], Q = 225/ln r - 0.25 ln r,
    G = 15/ln r - 0.5 (eta(0.5) = 1, eta(0)/eta(1) = r)."""
    if r_eta == 1.0:
        return lambda T: np.ones_like(T)
    L = np.log(r_eta)
    Q, G = 225.0 / L - 0.25 * L, 15.0 / L - 0.5
    return lambda T: np.exp(Q / (T + G) - Q / (0.5 + G))


class HeatProblem3D:
    """Steady advection-diffusion of T (Q2 on the velocity nodes), SUPG."""

    def __init__(self, mesh):
        self.mesh = mesh
        lay = attach_layout(mesh)
        self.layout, self.comm = lay, lay.comm
        self.indptr, self.cols = _csr_pattern(mesh.cells, mesh.nn)
        r = lay.rank
        self.rows = OwnedRows(np.asarray(mesh.gnode, np.int64), int(lay.node_off[r]), int(lay.node_off[r + 1]),
                              lay.nn, _Pattern(self.indptr, self.cols), self.comm)
        self.top = mesh.boundary_nodes('z1')
        self.bottom = mesh.boundary_nodes('z0')
        self.owned = np.nonzero(mesh.owned_node)[0]

    def element_matrices(self, uq, e0, e1, supg=True):
        m = self.mesh
        s = 2.0 / m.h[e0:e1]
        dN = hx.DNQ[None] * s[:, None, None, :]                       # (nb, nq, 27, 3)
        wd = m.wdet[e0:e1]                                             # (nb, nq)
        u = uq[e0:e1]                                                  # (nb, nq, 3)
        adv = np.einsum('eqk,eqak->eqa', u, dN)                        # u . grad N_b
        K = np.einsum('eq,eqak,eqbk->eab', wd, dN, dN)
        test = np.broadcast_to(hx.NQ[None], adv.shape)
        if supg:
            umag = np.sqrt((u ** 2).sum(-1)) + 1e-300
            hdir = umag / (np.abs(u) / (0.5 * m.h[e0:e1])[:, None, :]).sum(-1).clip(1e-300)   # node spacing along u
            pe = 0.5 * umag * hdir
            tau = np.where(pe > 1e-8, hdir / (2 * umag) * (1 / np.tanh(np.maximum(pe, 1e-8)) - 1 / np.maximum(pe, 1e-8)),
                           0.0)
            test = test + tau[..., None] * adv
        K += np.einsum('eq,eqa,eqb->eab', wd, test, adv)
        return K

    def solve(self, u, T_bottom=1.0, T_top=0.0):
        from . import ckernels
        m = self.mesh
        uq = np.einsum('qa,eak->eqk', hx.NQ, u[m.cells])
        data = np.zeros(len(self.cols))
        for e0 in range(0, m.ne, CHUNK):
            e1 = min(e0 + CHUNK, m.ne)
            ckernels.csr_add(m.cells[e0:e1], self.element_matrices(uq, e0, e1), self.indptr, self.cols, data)
        rhs = np.zeros(m.nn)
        d = np.concatenate([self.bottom, self.top])
        v = np.concatenate([np.full(len(self.bottom), T_bottom), np.full(len(self.top), T_top)])
        data, rhs = _eliminate(self.indptr, self.cols, data, rhs, d, v, m.nn)
        A = self.rows.create_mat(data)
        b = self.rows.create_vec(rhs)
        X = b.duplicate()
        opts = ({'ksp_type': 'preonly', 'pc_type': 'lu', 'pc_factor_mat_solver_type': 'mumps'}
                if self.layout.nn < 60000 else
                {'ksp_type': 'gmres', 'ksp_rtol': 1e-10, 'pc_type': 'hypre', 'ksp_gmres_restart': 100})
        ksp = linalg.make_ksp(A, 'heat3d_', opts)
        try:
            ksp.solve(b, X)
            if ksp.getConvergedReason() < 0:
                raise RuntimeError(f'heat3d_ KSP diverged, reason {ksp.getConvergedReason()}')
            T = self.rows.to_local(X)
        finally:
            for o in (ksp, A, b, X):
                o.destroy()
            linalg.clear_options('heat3d_', opts)
        return T

    def from_owned(self, T, owned_values):
        """Local array (with the overlap) from new values at this process's owned nodes."""
        t = np.array(T, float)
        t[self.owned] = owned_values
        if self.comm.getSize() == 1:
            return t
        X = self.rows.create_vec(t)
        out = self.rows.to_local(X)
        X.destroy()
        return out

    def top_flux(self, T, u):
        """Heat leaving through the top at each top node this process owns,
        from the Galerkin residual there (consistent boundary flux)."""
        m = self.mesh
        top = self.top[m.owned_node[self.top]]
        uq = np.einsum('qa,eak->eqk', hx.NQ, u[m.cells])
        top_cells = np.nonzero(np.isin(m.cells, top).any(1))[0]
        r = np.zeros(m.nn)
        for e0 in range(0, len(top_cells), CHUNK):
            sel = top_cells[e0:e0 + CHUNK]
            Ke = self._gal(uq, sel)
            np.add.at(r, m.cells[sel].ravel(), np.einsum('eab,eb->ea', Ke, T[m.cells[sel]]).ravel())
        return -r[top]

    def _gal(self, uq, sel):
        m = self.mesh
        s = 2.0 / m.h[sel]
        dN = hx.DNQ[None] * s[:, None, None, :]
        wd = m.wdet[sel]
        u = uq[sel]
        adv = np.einsum('eqk,eqak->eqa', u, dN)
        return np.einsum('eq,eqak,eqbk->eab', wd, dN, dN) + np.einsum('eq,qa,eqb->eab', wd, hx.NQ, adv)


def _eliminate(indptr, cols, data, rhs, d, v, n):
    rows = np.repeat(np.arange(n), np.diff(indptr))
    isbc = np.zeros(n, bool)
    isbc[d] = True
    vals = np.zeros(n)
    vals[d] = v
    cb, rb = isbc[cols], isbc[rows]
    lift = cb & ~rb
    rhs = rhs - np.bincount(rows[lift], weights=data[lift] * vals[cols[lift]], minlength=n)
    rhs[d] = v
    data[cb | rb] = 0.0
    data[rb & (rows == cols)] = 1.0
    return data, rhs


def _anderson(st, x, f, beta, depth, comm=None):
    """One step of Anderson acceleration (type II, window ``depth``) of the
    fixed-point iteration x <- x + f(x); depth 0 is plain relaxation.  With
    a parallel ``comm``, x and f are this process's owned entries and the
    least-squares problem is solved through its (summed) normal equations."""
    if depth <= 0:
        return x + beta * f
    X, F = st['X'], st['F']
    X.append(x.copy())
    F.append(f.copy())
    if len(X) > depth + 1:
        X.pop(0)
        F.pop(0)
    if len(X) == 1:
        return x + beta * f
    dF = np.column_stack([F[i + 1] - F[i] for i in range(len(F) - 1)])
    dX = np.column_stack([X[i + 1] - X[i] for i in range(len(X) - 1)])
    if comm is not None and comm.getSize() > 1:
        k = dF.shape[1]
        G = allreduce_sum(np.concatenate([(dF.T @ dF).ravel(), dF.T @ f]), comm)
        gamma = np.linalg.lstsq(G[:k * k].reshape(k, k), G[k * k:], rcond=1e-13)[0]
    else:
        gamma = np.linalg.lstsq(dF, f, rcond=None)[0]
    return x + beta * f - (dX + beta * dF) @ gamma


def _node_at(mesh, p, owned=False):
    """Local node at point p (None if this process does not store it, or with
    ``owned`` does not own it)."""
    i = int(np.argmin(((mesh.x - np.asarray(p, float)) ** 2).sum(1)))
    if np.abs(mesh.x[i] - p).max() > 1e-12:
        if mesh.layout.size == 1:
            raise ValueError(f'no mesh node at {p}')
        return None
    if owned and not mesh.owned_node[i]:
        return None
    return i


def steady_convection(n, Ra, a, b, eta_of_T, rigid=True, amplitude=0.05, relax=0.6, tol=1e-6, max_it=200,
                      solver='auto', verbose=False, depth=5, rtol=1e-9, stokes_kw=None, comm=None,
                      perturbation='xy', y_weight=1.0):
    """Steady convection in the box a x b x 1 with n = (nx, ny, nz) cells.

    solver: 'auto' (iterative with geometric multigrid when the cell counts
    can be halved at least once, else direct), 'iterative' or 'direct';
    rtol: relative tolerance of each iterative Stokes solve; stokes_kw:
    extra keywords for StokesProblem3D.solve (krylov, velocity_pc,
    schur_pc); perturbation: 'xy' (Busse et al. 1994: cos(pi x/a) + cos(pi y/b))
    or 'x' (cos(pi x/a) only: two-dimensional rolls); y_weight: factor on the
    cos(pi y/b) term of 'xy' (case 1a has a second steady state, with a
    downwelling at (0, b), which y_weight = 2 reaches); comm: the processes that share the box (default
    PETSc.COMM_WORLD; deepearth.hexdist splits it into blocks).  Returns
    (mesh, u, p, T, info, heat), mesh and fields being this process's part."""
    comm = comm or PETSc.COMM_WORLD
    hier, m = hexdist.distribute(n, (a, b, 1.0), comm, coarsest=2)
    if solver == 'auto':
        solver = 'iterative' if len(hier) > 1 else 'direct'
    skw = dict(stokes_kw or {})
    st = StokesProblem3D(m)
    st.free_slip(('x0', 'x1', 'y0', 'y1'))
    for f in ('z0', 'z1'):
        nodes = m.boundary_nodes(f)
        if rigid:
            st.set_velocity_bc(nodes, (0.0, 0.0, 0.0))
        else:
            st.set_velocity_component_bc(nodes, 2, 0.0)
    st.pin_pressure_at((0.0, 0.0, 0.0))
    heat = HeatProblem3D(m)
    X, Y, Z = m.x.T
    # Busse et al.: a perturbation with an upwelling at (0, 0) and a downwelling at (a, b)
    lateral = np.cos(np.pi * X / a) + (y_weight * np.cos(np.pi * Y / b) if perturbation == 'xy' else 0.0)
    T = 1.0 - Z + amplitude * lateral * np.sin(np.pi * Z)
    t0 = time.perf_counter()
    hist, its = [], []
    aa = {'X': [], 'F': []}
    for it in range(1, max_it + 1):
        Tq = m.at_quad(T)
        f = np.zeros(Tq.shape + (3,))
        f[..., 2] = Ra * Tq
        u, p = st.solve(eta_of_T(Tq), f, solver=solver, hierarchy=hier, rtol=rtol, **skw)
        Tn = heat.solve(u)
        own = heat.owned
        dT = hexdist.allreduce_max(np.abs(Tn[own] - T[own]).max(initial=0.0), comm)
        T = heat.from_owned(T, _anderson(aa, T[own], Tn[own] - T[own], relax, depth, comm))
        hist.append(dT)
        its.append(st.last_its)
        if verbose and comm.getRank() == 0:
            print(f'  Picard {it:3d}  max|dT| {dT:.3e}  stokes its {st.last_its}', flush=True)
        if dT < tol:
            break
    Tq = m.at_quad(T)
    f = np.zeros(Tq.shape + (3,))
    f[..., 2] = Ra * Tq
    u, p = st.solve(eta_of_T(Tq), f, solver=solver, hierarchy=hier, rtol=0.1 * rtol, **skw)
    info = {'picard_iterations': it, 'last_change': hist[-1], 'converged': bool(hist[-1] < tol),
            'wall_time_s': time.perf_counter() - t0, 'unknowns_stokes': st.global_size,
            'unknowns_heat': m.layout.nn, 'multigrid_levels': len(hier) if solver == 'iterative' else 0,
            'processes': comm.getSize(), 'process_grid': list(m.layout.pgrid),
            'stokes_iterations_max': int(max(its)) if solver == 'iterative' else 0}
    return m, u, p, T, info, heat


def diagnostics(m, u, T, heat, a, b):
    """Busse et al. (1994) diagnostics, the same on every process."""
    vol = a * b
    uq = np.einsum('qa,eak->eqk', hx.NQ, u[m.cells])
    own = m.own_cell
    vals = {'Nu': heat.top_flux(T, u).sum() / vol,
            'Vrms2': (m.wdet[own] * (uq[own] ** 2).sum(-1)).sum() / vol}
    pts = {'(0,0,0.5)': (0, 0, 0.5), '(0,b,0.5)': (0, b, 0.5), '(a,b,0.5)': (a, b, 0.5)}
    for k, pnt in pts.items():
        i = _node_at(m, pnt, owned=True)
        vals['w' + k] = 0.0 if i is None else u[i, 2]
        vals['T' + k] = 0.0 if i is None else T[i]
    # Q = -dT/dz at the top surface, from the cell below each corner (Q2 derivative at the node)
    for k, (x, y) in {'Q(0,0)': (0, 0), 'Q(a,0)': (a, 0), 'Q(0,b)': (0, b), 'Q(a,b)': (a, b)}.items():
        g = _dTdz_top(m, T, x, y)
        vals[k] = 0.0 if g is None else -g
    keys = list(vals)
    tot = allreduce_sum([vals[k] for k in keys], m.layout.comm)        # one process contributes each point
    out = {k: float(v) for k, v in zip(keys, tot)}
    out['Vrms'] = float(np.sqrt(out.pop('Vrms2')))
    return {k: out[k] for k in ['Nu', 'Vrms'] + [k for k in keys if k not in ('Nu', 'Vrms2')]}


def _dTdz_top(m, T, x, y):
    i = _node_at(m, (x, y, 1.0), owned=True)
    if i is None:
        return None
    e = np.nonzero((m.cells == i).any(1))[0][0]
    a = int(np.nonzero(m.cells[e] == i)[0][0])
    xi = [(-1.0, 0.0, 1.0)[(a // 3 ** d) % 3] for d in range(3)]
    N, dN = zip(*(hx._l2(np.array([s])) for s in xi))
    g = 0.0
    for k in range(3):
        for j in range(3):
            for ii in range(3):
                g += dN[2][0, k] * N[1][0, j] * N[0][0, ii] * T[m.cells[e, ii + 3 * j + 9 * k]]
    return g * 2.0 / m.h[e, 2]


def run_busse(case='1a', n=(16, 8, 16), verbose=False, **kw):
    c = BUSSE[case]
    m, u, p, T, info, heat = steady_convection(n, c['Ra'], c['a'], c['b'], busse_viscosity(c['r_eta']),
                                               verbose=verbose, **kw)
    d = diagnostics(m, u, T, heat, c['a'], c['b'])
    d = {k: v for k, v in d.items() if k in c['ref']}
    return d, info, (m, u, p, T)
