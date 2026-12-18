"""Blankenbach et al. (1989) steady thermal-convection benchmark, solved by
time stepping to steady state (deepearth.transient).

Box 0 <= x <= L, 0 <= z <= 1, free slip on every side, T = 1 at the bottom,
T = 0 at the top, insulated sides, Boussinesq buoyancy Ra T (z up),
viscosity eta = exp(-b T + c (1 - z)):

    case  Ra    b            c          L
    1a    1e4   0            0          1
    1b    1e5   0            0          1
    1c    1e6   0            0          1
    2a    1e4   ln 1000      0          1
    2b    1e4   ln 16384     ln 64      2.5

Reference values: Table 9 of Blankenbach et al. (1989), as distributed with
ASPECT (benchmarks/blankenbach/reference_statistics.txt).

The Nusselt number is the consistent boundary flux (the residual of the
energy equation at the top boundary nodes), which converges at a higher rate
than the gradient of the discrete temperature.
"""
import time

import numpy as np

from ..fem import P2Mesh

CASES = {
    '1a': dict(Ra=1e4, b=0.0, c=0.0, L=1.0),
    '1b': dict(Ra=1e5, b=0.0, c=0.0, L=1.0),
    '1c': dict(Ra=1e6, b=0.0, c=0.0, L=1.0),
    '2a': dict(Ra=1e4, b=np.log(1000.0), c=0.0, L=1.0),
    '2b': dict(Ra=1e4, b=np.log(16384.0), c=np.log(64.0), L=2.5),
}
REFERENCE = {         # Nu, Vrms (Blankenbach et al. 1989, Table 9)
    '1a': dict(Nu=4.884409, Vrms=42.864947),
    '1b': dict(Nu=10.534095, Vrms=193.21454),
    '1c': dict(Nu=21.972465, Vrms=833.98977),
    '2a': dict(Nu=10.066, Vrms=480.4334),
    '2b': dict(Nu=6.9299, Vrms=171.755),
}


def box_mesh(nx, nz, L=1.0, element='p2p1', grading=0.0):
    """L x 1 box with nx x nz cells (P2 triangles, two per rectangle, or Q2
    quads).  grading > 0 clusters the rows towards the top and bottom
    boundary layers: z = s - grading sin(2 pi s) / (2 pi), s uniform
    (grading < 1 keeps the map monotonic)."""
    s = np.linspace(0.0, 1.0, nz + 1)
    gz = s - grading * np.sin(2 * np.pi * s) / (2 * np.pi)
    gx = np.linspace(0.0, L, nx + 1)
    X, Z = np.meshgrid(gx, gz, indexing='ij')
    vx = np.column_stack([X.ravel(), Z.ravel()])
    idx = np.arange((nx + 1) * (nz + 1)).reshape(nx + 1, nz + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    if element == 'q2q1':
        from ..quad import Q2Mesh
        return Q2Mesh(vx, np.column_stack([a, b, c, d]))
    return P2Mesh(vx, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])]))


def initial_temperature(x, z, kind='boundary_layers', L=1.0, amplitude=None):
    """kind 'boundary_layers': T = 0.5 in the interior with linear boundary
    layers 0.1 thick, + A cos(pi x / L) sin(pi z) (A = 0.1; upwelling at
    x = 0).  kind 'conductive': T = 1 - z + A cos(pi x / L) sin(pi z)
    (A = 0.01), the function in ASPECT's case 2b input.

    The Blankenbach templates all start from boundary layers.  Case 2b has
    several steady states: from the conductive start DeepEarth (32 cells deep)
    stays time-dependent up to t = 1, and continuation in the
    viscosity contrast ends in another steady state (Nu 8.18); the
    boundary-layer start reaches the benchmark one."""
    if kind == 'conductive':
        A = 0.01 if amplitude is None else amplitude
        return (1.0 - z) + A * np.cos(np.pi * x / L) * np.sin(np.pi * z)
    A = 0.1 if amplitude is None else amplitude
    z1, z2 = 0.1, 0.9
    base = np.where(z < z1, 0.5 + 0.5 * (z1 - z) / z1, np.where(z > z2, 0.5 * (1 - z) / (1 - z2), 0.5))
    return base + A * np.cos(np.pi * x / L) * np.sin(np.pi * z)


def tagged_box_mesh(nx, nz, L=1.0, element='p2p1', grading=0.0):
    """box_mesh as a TaggedMesh with boundaries left/right/bottom/top."""
    from ..meshing import TaggedMesh
    m = box_mesh(nx, nz, L, element, grading)
    x, e, tol = m.x[:m.nv], m.edges, 1e-9

    def on(sel):
        return e[sel(x[e[:, 0]]) & sel(x[e[:, 1]])]
    return TaggedMesh(m, {'box': 0}, {'left': on(lambda p: p[:, 0] < tol), 'right': on(lambda p: p[:, 0] > L - tol),
                                      'bottom': on(lambda p: p[:, 1] < tol),
                                      'top': on(lambda p: p[:, 1] > 1 - tol)})


class ConvectionBox:
    """Boussinesq convection in an L x 1 box (free slip, T = 1 below, T = 0
    above, insulated sides), time-dependent.  ``viscosity(T_q, edot_q,
    depth_q)`` -> (eta, dln eta/dln edot, dln eta/dT); default isoviscous.

    n: cells in z (nx = round(L n)); or ``mesh`` (a mesh of the box), ``dist``
    (a DistributedMesh of it) or ``hierarchy`` (nested meshes, finest last,
    for multigrid).
    ``initial`` is 'boundary_layers' (Blankenbach cases 1, 2a) or
    'conductive', with a cos(pi x / L) sin(pi z) perturbation of
    the given amplitude.  ``run()`` time-steps (to steady state by default)."""

    def __init__(self, Ra=1e4, L=1.0, viscosity=None, n=32, element='p2p1', grading=0.0, dist=None,
                 device=None, hierarchy=None, initial='boundary_layers', amplitude=None, mesh=None):
        if initial not in ('boundary_layers', 'conductive'):
            raise ValueError(f"initial must be 'boundary_layers' or 'conductive', got {initial!r}")
        self.par = dict(Ra=Ra, L=L)
        self.initial, self.amplitude = initial, amplitude
        self._setup(viscosity, n, element, grading, dist, device, hierarchy, mesh)

    def _setup(self, visc, n, element, grading, dist, device, hierarchy, mesh=None):
        from ..transient import TransientCoupledProblem
        L = self.par['L']
        self.dist = dist
        if dist is not None:
            m = dist.mesh
        elif hierarchy:
            m = hierarchy[-1]
        elif mesh is not None:
            m = mesh
        else:
            m = box_mesh(int(round(L * n)), n, L, element, grading)
        m.parent_cells = np.arange(m.ne)
        self.mesh = m
        nq = m.xq.shape[1]
        one = np.ones((m.ne, nq))
        depth_q = 1.0 - m.xq[..., 1]
        if visc is None:
            def visc(T_q, edot, depth):
                return np.ones_like(T_q), np.zeros_like(T_q), np.zeros_like(T_q)

        def viscosity(T_q, edot):
            return visc(T_q, edot, depth_q)
        self.viscosity = viscosity
        cp = TransientCoupledProblem(m, m, np.arange(m.nn), viscosity, one, one, 0 * one,
                                     np.zeros((m.ne, m.cells.shape[1], 2)),
                                     buoyancy=(self.par['Ra'], (0.0, 1.0)), dist=dist, device=device,
                                     hierarchy=hierarchy)
        x, z = m.x[:, 0], m.x[:, 1]
        tol = 1e-9
        ix = np.nonzero((x < tol) | (x > L - tol))[0]
        iz = np.nonzero((z < tol) | (z > 1 - tol))[0]
        cp._add_bc(2 * ix, np.zeros(len(ix)))
        cp._add_bc(2 * iz + 1, np.zeros(len(iz)))
        cp.pin_pressure(point=(0.0, 0.0))
        self.top = np.nonzero(z > 1 - tol)[0]
        self.bottom = np.nonzero(z < tol)[0]
        cp.set_temperature_bc(self.top, 0.0)
        cp.set_temperature_bc(self.bottom, 1.0)
        self.cp = cp
        self._area = self._integrate(np.ones_like(m.wdet))

    def _integrate(self, f_q):
        if self.dist is not None:
            return self.dist.integrate(f_q)
        return self.mesh.integrate(f_q)

    def initial_state(self, amplitude=None):
        m, cp = self.mesh, self.cp
        x0 = np.zeros(cp.n)
        A = self.amplitude if amplitude is None else amplitude
        x0[cp.offT:] = initial_temperature(m.x[:, 0], m.x[:, 1], self.initial, self.par['L'], A)
        return x0

    def diagnostics(self, xs, t=None):
        """Nu (consistent boundary flux through the top) and Nu_bottom (through
        the bottom), Nu from the temperature gradient, Vrms, mean temperature,
        <W> = mean of T u_z, <Phi>/Ra (mean viscous dissipation over Ra), the
        relative energy-balance error |W - Phi/Ra| / max, the viscosity range
        at the quadrature points; in serial runs also the surface RMS and
        maximum horizontal speed and the corner gradients q1 (x=0, top), q2
        (x=L, top), q3 (x=L, bottom), q4 (x=0, bottom), each q = -dT/dz."""
        cp, m = self.cp, self.mesh
        u, p, T = cp.split(xs)
        vq = m.at_quad(u)
        L = self.par['L']
        vrms = np.sqrt(self._integrate((vq ** 2).sum(-1)) / self._area)
        Tmean = self._integrate(m.at_quad(T)) / self._area
        # consistent boundary flux: the steady energy residual at the top
        # nodes (Dirichlet rows left out) is the heat flux through the top
        bcd, bcv = cp._bcd, cp._bcv
        tc = getattr(cp, '_tc', None)
        cp._bcd, cp._bcv, cp._tc = np.zeros(0, np.int64), np.zeros(0), None
        try:
            R = cp.residual_array(xs)
        finally:
            cp._bcd, cp._bcv, cp._tc = bcd, bcv, tc
        own = self.dist.owned_node if self.dist is not None else np.ones(m.nn, bool)
        top = self.top[own[self.top]]
        bot = self.bottom[own[self.bottom]]
        flux = [float(np.sum(R[cp.offT + top])), float(np.sum(R[cp.offT + bot]))]
        if self.dist is not None:
            from ..distributed import allreduce_sum
            flux = [float(f) for f in allreduce_sum(flux, self.dist.comm)]
        Nu = -flux[0] / L
        # gradient-based Nu: -int_top dT/dz dx / L, by the cells touching the top
        Nu_g = self._top_gradient_integral(T) / L
        # energy balance (King et al. 2010; Tosi et al. 2015): in a steady
        # state the work against gravity <W> = int T u_z equals the viscous
        # dissipation <Phi>/Ra, <Phi> = int sigma:eps = int 4 eta edot^2
        st = cp._state(xs)
        eta = np.broadcast_to(st['eta'], st['edot'].shape)
        W = self._integrate(m.at_quad(T) * vq[..., 1]) / self._area
        Phi = self._integrate(4.0 * eta * st['edot'] ** 2) / self._area
        Ra = self.par['Ra']
        out = dict(Nu=Nu, Nu_gradient=Nu_g, Nu_bottom=flux[1] / L, Vrms=vrms, Tmean=Tmean, W=W,
                   Phi_over_Ra=Phi / Ra,
                   energy_balance_error=abs(W - Phi / Ra) / max(abs(W), abs(Phi / Ra), 1e-300))
        emin, emax = float(eta.min()) if eta.size else np.inf, float(eta.max()) if eta.size else -np.inf
        if self.dist is not None:
            from ..distributed import allreduce_max
            mx = allreduce_max([-emin, emax], self.dist.comm)
            emin, emax = -float(mx[0]), float(mx[1])
        out.update(eta_min=emin, eta_max=emax)
        if self.dist is None:
            for k, (xc, zc) in enumerate([(0.0, 1.0), (L, 1.0), (L, 0.0), (0.0, 0.0)], start=1):
                out[f'q{k}'] = -self._grad_at(T, xc, zc)[1]
            ux = u[:, 0]
            out['Vsurf_rms'] = float(np.sqrt(self._top_line_integral(ux ** 2) / L))
            out['Vsurf_max'] = float(np.abs(ux[self.top]).max())
        return out

    def _top_line_integral(self, F):
        """int_top f dx of the interpolant of a nodal field F (Gauss on each
        top edge; serial)."""
        m = self.mesh
        npl = getattr(m, 'npl', 3)
        V = m.x[m.cells[:, :npl]]
        cells = np.nonzero(np.sum(V[..., 1] > 1 - 1e-9, axis=1) >= 2)[0]
        g, w = np.polynomial.legendre.leggauss(5)
        total = 0.0
        for e in cells:
            xs = np.sort(V[e][V[e][:, 1] > 1 - 1e-9][:, 0])
            a, b = xs[0], xs[-1]
            for xq, wq in zip(0.5 * (a + b) + 0.5 * (b - a) * g, w):
                total += 0.5 * (b - a) * wq * self._value_in_cell(F, e, xq, 1.0)
        return total

    def _value_in_cell(self, F, e, x, z):
        m = self.mesh
        pt = np.array([x, z], float)
        if getattr(m, 'npl', 3) == 4:
            from ..quad import q2_basis
            st = m._inverse_map(np.array([e]), pt[None, :])[0]
            N, _ = q2_basis(st[:1], st[1:])
        else:
            from ..fem import p2_basis
            X = m.x[m.cells[e, :3]]
            xi = np.linalg.solve(np.column_stack([X[1] - X[0], X[2] - X[0]]), pt - X[0])
            N, _ = p2_basis(xi[:1], xi[1:])
        return float(N[0] @ F[m.cells[e]])

    def _top_gradient_integral(self, T):
        """-int_top dT/dz dx with the cells' own gradients (Gauss on each
        top edge)."""
        m = self.mesh
        npl = getattr(m, 'npl', 3)
        V = m.x[m.cells[:, :npl]]
        on_top = np.sum(V[..., 1] > 1 - 1e-9, axis=1) >= 2
        own = self.dist.owned_cell if self.dist is not None else np.ones(m.ne, bool)
        cells = np.nonzero(on_top & own)[0]
        g, w = np.polynomial.legendre.leggauss(4)
        total = 0.0
        for e in cells:
            xs = np.sort(V[e][V[e][:, 1] > 1 - 1e-9][:, 0])
            a, b_ = xs[0], xs[-1]
            px = 0.5 * (a + b_) + 0.5 * (b_ - a) * g
            for xq, wq in zip(px, w):
                total += -0.5 * (b_ - a) * wq * self._grad_in_cell(T, e, xq, 1.0)[1]
        if self.dist is not None:
            from ..distributed import allreduce_sum
            total = float(allreduce_sum([total], self.dist.comm)[0])
        return total

    def _grad_in_cell(self, T, e, x, z):
        """grad T at a point of (or on the boundary of) local cell e."""
        m = self.mesh
        pt = np.array([x, z], float)
        if getattr(m, 'npl', 3) == 4:
            from ..quad import q1_basis, q2_basis
            st = m._inverse_map(np.array([e]), pt[None, :])[0]
            _, dN = q2_basis(st[:1], st[1:])
            _, d1 = q1_basis(st[:1], st[1:])
            J = np.einsum('ak,ai->ik', d1[0], m.x[m.cells[e, :4]])      # dx_i/ds_k
        else:
            from ..fem import p2_basis
            X = m.x[m.cells[e, :3]]
            J = np.column_stack([X[1] - X[0], X[2] - X[0]])
            xi = np.linalg.solve(J, pt - X[0])
            _, dN = p2_basis(xi[:1], xi[1:])
        G = dN[0] @ np.linalg.inv(J)                                     # (nb,2) d/dx
        return T[m.cells[e]] @ G

    def _grad_at(self, T, x, z):
        m = self.mesh
        npl = getattr(m, 'npl', 3)
        V = m.x[m.cells[:, :npl]]
        e = int(np.argmin(np.min(np.hypot(V[..., 0] - x, V[..., 1] - z), axis=1)))
        return self._grad_in_cell(T, e, x, z)

    def run(self, scheme='bdf2', cfl=np.inf, error_tol=1e-3, steady_tol=1e-6, max_steps=20000, monitor=False, x0=None,
            checkpointer=None, checkpoint_every=0, solve_kw=None, **kw):
        from ..transient import TimeStepper
        t0 = time.perf_counter()
        x0 = self.initial_state() if x0 is None else x0
        ts = TimeStepper(self.cp, x0, scheme=scheme, cfl=cfl, dt_initial=kw.pop('dt_initial', 1e-5),
                         max_steps=max_steps, steady_tol=steady_tol, monitor=monitor, error_tol=error_tol,
                         checkpointer=checkpointer, checkpoint_every=checkpoint_every,
                         solve_kw=solve_kw, **kw)
        self.x = ts.run()
        self.stepper = ts
        d = self.diagnostics(self.x)
        d.update(steps=ts.n, time=ts.t, reason=ts.reason, runtime_s=time.perf_counter() - t0)
        return d


class Blankenbach(ConvectionBox):
    """One case of Blankenbach et al. (1989) (see CASES)."""

    def __init__(self, case='1a', n=32, element='p2p1', grading=0.0, dist=None, device=None, hierarchy=None):
        if case not in CASES:
            raise ValueError(f'unknown Blankenbach case {case!r}; choose one of {sorted(CASES)}')
        self.case = case
        par = CASES[case]
        b, c = par['b'], par['c']

        def visc(T_q, edot, depth):
            eta = np.exp(np.clip(-b * T_q + c * depth, -690, 690))
            return eta, np.zeros_like(eta), np.full_like(eta, -b)
        super().__init__(par['Ra'], par['L'], visc, n, element, grading, dist, device, hierarchy,
                         initial='boundary_layers')
