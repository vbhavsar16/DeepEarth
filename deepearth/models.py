"""Run a model from a validated input-file configuration (deepearth.params).

``run(cfg)`` returns a ``Result``: the meshes with their fields (for output)
and a dict of scalar diagnostics.  Units of the output fields follow the
model's input units (kinematic_slab: km, mm/yr, deg C, MPa, Pa s; box,
solcx, solkz and convection: scaled).
"""
import csv
import time
from dataclasses import dataclass, field

import numpy as np

from . import params
from . import rheology


@dataclass
class Grid:
    """One mesh and the fields on it.

    - point_data: values at every mesh node, shape (nn,) or (nn, 2).
    - cell_data: one value per cell, shape (ne,).
    - depth_down: the second coordinate is depth (positive down).
    - owned_cells: for a distributed mesh, the cells of ``mesh`` (this
      process's local part) that this process writes; None when every
      process holds the same, whole mesh."""
    name: str
    mesh: object
    point_data: dict = field(default_factory=dict)
    cell_data: dict = field(default_factory=dict)
    depth_down: bool = False
    owned_cells: object = None


@dataclass
class Result:
    grids: list
    diagnostics: dict
    runtime: float = 0.0


def solver_kw(c):
    """Keyword options for the Stokes solvers from the solver section ('auto' = library default)."""
    s = c['solver']
    kw = {'krylov': s['krylov']}
    if s['velocity_preconditioner'] != 'auto':
        kw['velocity_pc'] = s['velocity_preconditioner']
    if s['schur_preconditioner'] != 'auto':
        kw['schur_pc'] = s['schur_preconditioner']
    if s['linear_rtol'] != 'auto':
        kw['rtol'] = s['linear_rtol']
    return kw


def pressure_on_nodes(mesh, p):
    """Linear (P1/Q1) pressure on vertices -> value at every P2/Q2 node (exact)."""
    out = np.empty(mesh.nn)
    out[:mesh.nv] = p[:mesh.nv]
    c = mesh.cells
    if c.shape[1] == 6:
        for k, (a, b) in enumerate([(0, 1), (1, 2), (2, 0)]):
            out[c[:, 3 + k]] = 0.5 * (p[c[:, a]] + p[c[:, b]])
    else:
        for k, (a, b) in enumerate([(0, 1), (1, 2), (2, 3), (3, 0)]):
            out[c[:, 4 + k]] = 0.5 * (p[c[:, a]] + p[c[:, b]])
        out[c[:, 8]] = p[c[:, :4]].mean(axis=1)
    return out


def _cell_mean(mesh, f_q):
    return (mesh.wdet * f_q).sum(axis=1) / mesh.wdet.sum(axis=1)


def _size():
    from petsc4py import PETSc
    return PETSc.COMM_WORLD.getSize()


def distributed(c):
    """Whether this run uses a distributed mesh (mesh.partitioning)."""
    part = c['mesh']['partitioning']
    if part != 'auto':
        return part == 'distributed'
    return _size() > 1


class _Reduce:
    """Global integrals and node sums, serial or over a distributed mesh."""

    def __init__(self, dist=None):
        self.dist = dist

    def integrate(self, m, f_q, mask=None):
        return self.dist.integrate(f_q, mask) if self.dist is not None else m.integrate(f_q, mask)

    def node_sum(self, values):
        v = np.asarray(values)
        return self.dist.sum_owned_nodes(v) if self.dist is not None else v.sum(axis=0)


# ---------------------------------------------------------------------------
def run_kinematic_slab(c, verbose=True):
    from .benchmarks import wvk2023 as W
    dist = distributed(c)
    if _size() > 1 and not dist:
        dist = 'replicated'        # every process builds the mesh, then keeps its part
    g, th = c['geometry'], c['thermal']
    p = dict(W.PARAMS)
    p.update(z1=g['upper_crust_base'], z2=g['plate_thickness'], dc=g['decoupling_depth'],
             ramp=g['coupling_ramp'], Vs_mmyr=c['kinematics']['slab_speed'],
             Ts=th['surface_temperature'], Tm=th['mantle_temperature'], age_myr=th['slab_age'],
             kc=th['crust_conductivity'] / W.K0, km=th['mantle_conductivity'] / W.K0,
             rhoc=th['crust_density'] / 3300.0, rhom=th['mantle_density'] / 3300.0,
             H1=th['upper_crust_heat_production'] * W.H0 ** 2 / W.K0,
             H2=th['lower_crust_heat_production'] * W.H0 ** 2 / W.K0,
             qs=th['surface_heat_flow'] * W.H0 / W.K0)
    law = rheology.from_config(c['rheology'])
    newtonian = isinstance(law, rheology.Constant)
    zio = g['inflow_outflow_depth']
    zio = (W.ZIO[1] if newtonian else W.ZIO[2]) if zio == 'auto' else zio
    s = c['solver']
    kw = _slab_solve_kw(c)
    model = W.KinematicSlabModel(case=1 if newtonian else 2, fm=c['mesh']['element_size'], p=p,
                                 verbose=verbose, nref=c['mesh']['refinements'], law=law, zio=zio,
                                 stokes_solver=s['stokes'], stokes_kw=solver_kw(c), distributed=dist,
                                 element=c['mesh']['element'], device=s['device'])
    d = dict(model.run(**kw))
    d['T_ndof'] = int(d['T_ndof'])
    if model.nonlinear:
        d['nonlinear'] = {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                          for k, v in model.nl_stats.items()}
    d['runtime_s'] = model.runtime
    return Result(_slab_grids(model, dist), d, model.runtime)


def _slab_grids(model, dist):
    """Output fields of a kinematic-slab model, in input units (km, mm/yr,
    deg C, MPa, Pa s, 1/s)."""
    m = model.mesh
    vel = model.V0_MMYR
    p_scale = model.ETA0 * model.KAPPA0 / model.H0 ** 2 / 1e6               # MPa
    region = np.zeros(m.ne, np.int64)
    for name, tag in model.tm.regions.items():
        region[model.tm.region_mask(name)] = tag
    own = model.dist.owned_cell if dist else None
    full = Grid('domain', m, {'temperature': model.T,
                              'velocity': _p2_velocity_on_full_mesh(model) * vel},
                {'region': region}, depth_down=True, owned_cells=own)
    w = model.wedge
    Tq = m.at_quad(model.T)[w.parent_cells]
    from .stokes import strain_rate_invariant
    edot = strain_rate_invariant(w, model.u_wedge)
    eta = model.wedge_rheology(Tq, edot)[0] * model.ETA0
    wedge = Grid('wedge', w, {'velocity': model.u_wedge * vel,
                              'pressure': pressure_on_nodes(w, model.p_wedge) * p_scale,
                              'temperature': model.T[model.wmap]},
                 {'viscosity': _cell_mean(w, eta),
                  'strain_rate': _cell_mean(w, edot) * model.KAPPA0 / model.H0 ** 2}, depth_down=True,
                 owned_cells=None if own is None else own[w.parent_cells])
    sl = model.slab
    slab = Grid('slab', sl, {'velocity': model.u_slab * vel, 'temperature': model.T[model.smap]},
                depth_down=True, owned_cells=None if own is None else own[sl.parent_cells])
    return [full, wedge, slab]


def _slab_solve_kw(c):
    s = c['solver']
    if s['velocity_preconditioner'] == 'gmg' and c['mesh']['refinements'] == 0:
        raise params.InputError(['solver.velocity_preconditioner: gmg needs mesh.refinements > 0'], 'run')
    if s['picard_relaxation'] > 1.0:
        raise params.InputError(['solver.picard_relaxation must be in (0, 1]'], 'run')
    if s['nonlinear'] == 'picard-split':
        kw = dict(picard_relax=s['picard_relaxation'])
    else:
        kw = dict(linear_solver=s['coupled'], switch_rtol=s['switch_rtol'],
                  velocity_pc=s['velocity_preconditioner'])
    return dict(kw, nonlinear_solver=s['nonlinear'], rtol=s['nonlinear_rtol'], max_it=s['nonlinear_max_it'])


def run_vk2008(c, verbose=True):
    """The van Keken et al. (2008) subduction benchmark (deepearth.benchmarks.vk2008)."""
    from .benchmarks import vk2008 as V
    dist = distributed(c)
    if _size() > 1 and not dist:
        dist = 'replicated'
    s, case = c['solver'], c['vk2008']['case']
    kw = _slab_solve_kw(c)
    model = V.VanKeken2008(case, fm=c['mesh']['element_size'], verbose=verbose, nref=c['mesh']['refinements'],
                           stokes_solver=s['stokes'], stokes_kw=solver_kw(c), distributed=dist,
                           element=c['mesh']['element'], device=s['device'])
    d = dict(model.run(**kw))
    d['T_ndof'] = int(d['T_ndof'])
    if model.nonlinear:
        d['nonlinear'] = {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                          for k, v in model.nl_stats.items()}
    d['runtime_s'] = model.runtime
    d['published'] = {code: dict(zip(('T_11_11', 'T_slab', 'T_wedge'), v))
                      for code, v in V.PUBLISHED[case].items()}
    return Result(_slab_grids(model, dist), d, model.runtime)


def _p2_velocity_on_full_mesh(model):
    """Nodal velocity on the full mesh (wedge and slab; zero in the plate).
    Nodes on the decoupled slab-wedge interface take the slab value."""
    u = np.zeros((model.mesh.nn, 2))
    u[model.wmap] = model.u_wedge
    u[model.smap] = model.u_slab
    return u


# ---------------------------------------------------------------------------
def _box_mesh(c, gmg):
    from .benchmarks.freeslip_box import structured_mesh
    from .quad import structured_quad_mesh
    from .gmg import structured_hierarchy
    n = c['mesh']['cells']
    mk = structured_quad_mesh if c['mesh']['element'] == 'q2q1' else structured_mesh
    if gmg:
        H = structured_hierarchy(n, mk)
        if len(H) < 2:
            raise params.InputError([f'solver.velocity_preconditioner: gmg needs mesh.cells divisible by 2 '
                                     f'with at least 4 cells on the coarsest level; got {n}'], 'run')
        return H[-1], H
    return mk(n), None


def _box_distributed(c):
    """Distributed unit-box mesh: the coarsest useful structured mesh on
    process 0 (at least ~4 cells per process), refined in parallel up to
    mesh.cells (uniform refinement reproduces the structured mesh exactly)."""
    from .benchmarks.freeslip_box import tagged_box
    from .distributed import DistributedMesh
    from petsc4py import PETSc
    comm = PETSc.COMM_WORLD
    n, k = c['mesh']['cells'], 0
    while n % 2 == 0 and n // 2 >= 2 and 2 * (n // 2) ** 2 >= 4 * comm.getSize():
        n, k = n // 2, k + 1
    return DistributedMesh.from_tagged(tagged_box(n, c['mesh']['element']) if comm.getRank() == 0 else None,
                                       k, comm)


def _free_slip(st, m):
    x, z = m.x[:, 0], m.x[:, 1]
    tol = 1e-12
    st.set_velocity_component_bc(np.nonzero((x < tol) | (x > 1 - tol))[0], 0, 0.0)
    st.set_velocity_component_bc(np.nonzero((z < tol) | (z > 1 - tol))[0], 1, 0.0)
    st.pin_pressure((0.0, 0.0), 0.0)


def _parallel_stokes(c, eta_fn, f_fn, dist=None):
    """Linear Stokes on the unit box with the MPI-parallel solver."""
    from .parallel import ParallelStokesProblem
    s = c['solver']
    gmg = s['velocity_preconditioner'] == 'gmg'
    # auto: the box meshes are nested, so give the solver the hierarchy whenever there is one
    # (it then picks GMG over MUMPS from 30k unknowns, see solvers.choose)
    auto = s['velocity_preconditioner'] == 'auto'
    dev = None if s['device'] == 'cpu' else s['device']
    if dist is not None:
        if gmg and not dist.levels:
            raise params.InputError(['solver.velocity_preconditioner: gmg needs mesh.cells divisible by 2 '
                                     'with at least 2 cells per side on the coarsest level'], 'run')
        m = dist.mesh
        st = ParallelStokesProblem(dist, hierarchy=dist.levels if (gmg or auto) and dist.levels else None,
                                   device=dev, assembly=s['assembly'])
    else:
        n = c['mesh']['cells']
        m, H = _box_mesh(c, gmg or (auto and n % 2 == 0 and n // 2 >= 4))
        st = ParallelStokesProblem(m, hierarchy=H, device=dev, assembly=s['assembly'])
    _free_slip(st, m)
    X, Z = m.xq[..., 0], m.xq[..., 1]
    eta = eta_fn(m, X, Z)
    f = np.stack([np.zeros_like(X), f_fn(X, Z)], -1)
    t0 = time.perf_counter()
    u, p = st.solve(eta, f, solver=s['stokes'], **solver_kw(c))
    t = time.perf_counter() - t0
    info = dict(ndof=int(st.ndof), solver=st.last_solver, its=int(st.last_its), processes=st.size,
                solve_s=t)
    return m, u, p, eta, info


def _rel_err(m, u, ue, we, red=None):
    red = red or _Reduce()
    num, den = red.node_sum(np.column_stack([(u[:, 0] - ue) ** 2 + (u[:, 1] - we) ** 2, ue ** 2 + we ** 2]))
    return float(np.sqrt(num / den))


def run_box(c, verbose=True):
    from .benchmarks import freeslip_box as fb
    b, s = c['box'], c['solver']
    Ra, A, k = b['rayleigh_number'], b['amplitude'], b['wavenumber']
    law = rheology.from_config(c['rheology'])
    t0 = time.perf_counter()

    def temperature(X, Z):
        return 1.0 - Z + A * np.sin(np.pi * Z) * np.cos(k * np.pi * X)

    dist = _box_distributed(c) if distributed(c) else None
    if params.strain_rate_dependent(c['rheology']):
        gmg = s['velocity_preconditioner'] == 'gmg'
        H = None
        if _size() > 1 and dist is None:      # replicated: every process has the mesh, keeps its part
            from .benchmarks.freeslip_box import tagged_box
            from .distributed import DistributedMesh
            n = c['mesh']['cells']
            sizes = [n]
            if gmg:
                while sizes[-1] % 2 == 0 and sizes[-1] // 2 >= 4:
                    sizes.append(sizes[-1] // 2)
            dist = DistributedMesh.from_replicated([tagged_box(k_, c['mesh']['element'])
                                                    for k_ in reversed(sizes)])
        if gmg:
            if dist is not None:
                if not dist.levels:
                    raise params.InputError(['solver.velocity_preconditioner: gmg needs mesh.cells divisible '
                                             'by 2 with a coarser level'], 'run')
                H = dist.levels
            else:
                H = _box_mesh(c, True)[1]
        vpc = s['velocity_preconditioner']
        r = fb.run_nonlinear(c['mesh']['cells'], lambda T, e: law(T, e), Ra, A, k, method=s['nonlinear'],
                             rtol=s['nonlinear_rtol'], linear_solver=s['coupled'], switch_rtol=s['switch_rtol'],
                             max_it=s['nonlinear_max_it'], monitor=verbose, dist=dist,
                             element=c['mesh']['element'], hierarchy=H,
                             velocity_pc=vpc, device=s['device'])
        m, u, p = r['mesh'], r['u'], r['p']
        from .stokes import strain_rate_invariant
        edot = strain_rate_invariant(m, u)
        eta = law(m.at_quad(r['T']), edot)[0]
        info = dict(ndof=int(r['ndof']), nonlinear={k_: (float(v) if isinstance(v, float) else v)
                                                     for k_, v in r['stats'].items()})
    else:
        m, u, p, eta, info = _parallel_stokes(
            c, lambda m_, X, Z: law(temperature(X, Z), np.ones_like(X))[0],
            lambda X, Z: Ra * A * np.sin(np.pi * Z) * np.cos(k * np.pi * X), dist)
    runtime = time.perf_counter() - t0
    vq = m.at_quad(u)
    red = _Reduce(dist)
    area = red.integrate(m, np.ones_like(m.wdet))
    d = dict(info, vrms=float(np.sqrt(red.integrate(m, (vq ** 2).sum(-1)) / area)), runtime_s=runtime,
             partitioning='distributed' if distributed(c) else 'replicated')
    if isinstance(law, rheology.Constant):
        ue, we = fb.exact(m.x[:, 0], m.x[:, 1], Ra, A, k)
        d['velocity_error'] = _rel_err(m, u, ue / law.eta, we / law.eta, red)
    T = temperature(m.x[:, 0], m.x[:, 1])
    g = Grid('box', m, {'velocity': u, 'pressure': pressure_on_nodes(m, p), 'temperature': T},
             {'viscosity': _cell_mean(m, eta)}, owned_cells=None if dist is None else dist.owned_cell)
    return Result([g], d, runtime)


def run_solcx(c, verbose=True):
    from .benchmarks import solcx as S
    sc = c['solcx']
    etaB, xc = sc['viscosity_contrast'], sc['jump_position']
    t0 = time.perf_counter()

    def eta_fn(m, X, Z):          # one value per cell (centroid), so the jump is sharp
        return np.where(X.mean(axis=1, keepdims=True) < xc, 1.0, etaB) * np.ones_like(X)

    dist = _box_distributed(c) if distributed(c) else None
    m, u, p, eta, info = _parallel_stokes(c, eta_fn, lambda X, Z: np.sin(np.pi * Z) * np.cos(np.pi * X),
                                          dist)
    runtime = time.perf_counter() - t0
    d = dict(info, runtime_s=runtime, partitioning='distributed' if distributed(c) else 'replicated')
    try:
        S._solcx()
        have_exact = True
    except OSError:
        have_exact = False
        d['velocity_error'] = None
        d['note'] = 'analytic solution library not found (set DEEPEARTH_SOLCX_LIB); errors not computed'
    if have_exact:
        ue, we, _ = S.exact(m.x[:, 0], m.x[:, 1], etaB, xc)
        d['velocity_error'] = _rel_err(m, u, ue, we, _Reduce(dist))
    g = Grid('solcx', m, {'velocity': u, 'pressure': pressure_on_nodes(m, p)},
             {'viscosity': _cell_mean(m, eta)}, owned_cells=None if dist is None else dist.owned_cell)
    return Result([g], d, runtime)


def run_solkz(c, verbose=True):
    from .benchmarks import solkz as K
    B = 0.5 * np.log(c['solkz']['viscosity_contrast'])
    t0 = time.perf_counter()
    dist = _box_distributed(c) if distributed(c) else None
    m, u, p, eta, info = _parallel_stokes(c, lambda m, X, Z: K.viscosity(X, Z, B),
                                          lambda X, Z: K.body_force(X, Z)[..., 1], dist)
    runtime = time.perf_counter() - t0
    d = dict(info, runtime_s=runtime, partitioning='distributed' if distributed(c) else 'replicated')
    if K.available():
        ue, we, _ = K.exact(m.x[:, 0], m.x[:, 1], B)
        d['velocity_error'] = _rel_err(m, u, ue, we, _Reduce(dist))
    else:
        d['velocity_error'] = None
        d['note'] = 'analytic solution library not found (set DEEPEARTH_SOLKZ_LIB); errors not computed'
    g = Grid('solkz', m, {'velocity': u, 'pressure': pressure_on_nodes(m, p)},
             {'viscosity': _cell_mean(m, eta)}, owned_cells=None if dist is None else dist.owned_cell)
    return Result([g], d, runtime)


def _convection_mesh(c):
    """(dist, hierarchy, serial mesh levels) for the convection box.  With
    refinements r the coarsest mesh has cells / 2^r cells in depth and is
    refined uniformly r times (in parallel for a distributed mesh)."""
    from .benchmarks.blankenbach import tagged_box_mesh
    mc, cv = c['mesh'], c['convection']
    L, n, el, g = cv['width'], mc['cells'], mc['element'], mc['grading']
    size = _size()
    gmg = c['solver']['velocity_preconditioner'] == 'gmg'
    dist_mode = distributed(c)
    r = mc['refinements']
    if r == 'auto':
        r = 0
        if gmg:
            while n % 2 ** (r + 1) == 0 and n // 2 ** (r + 1) >= 4:
                r += 1
        elif dist_mode:
            while (n % 2 ** (r + 1) == 0 and n // 2 ** (r + 1) >= 2
                   and 2 * max(1, round(L * n / 2 ** (r + 1))) * (n // 2 ** (r + 1)) >= 4 * size):
                r += 1
    if gmg and r == 0:
        raise params.InputError([f'solver.velocity_preconditioner: gmg needs mesh.refinements > 0 (mesh.cells '
                                 f'divisible by 2 with at least 4 cells on the coarsest level); got cells = {n}'],
                                'run')
    n0 = n // 2 ** r
    nx0 = max(1, int(round(L * n0)))
    if dist_mode:
        from petsc4py import PETSc
        from .distributed import DistributedMesh
        comm = PETSc.COMM_WORLD
        tm = tagged_box_mesh(nx0, n0, L, el, g) if comm.getRank() == 0 else None
        dist = DistributedMesh.from_tagged(tm, r, comm)
        return dist, (dist.levels if gmg else None), r
    if r == 0 and size == 1:
        return None, None, 0
    from .refine import refine_hierarchy
    tm = tagged_box_mesh(nx0, n0, L, el, g)
    levels = refine_hierarchy(tm, r) if r > 0 else [tm]
    if size > 1:                                # replicated: every process has the mesh, keeps its part
        from .distributed import DistributedMesh
        dist = DistributedMesh.from_replicated(levels if gmg else levels[-1:])
        return dist, (dist.levels if gmg else None), r
    return None, [t.mesh for t in levels], r          # serial: the finest is levels[-1]


def run_convection(c, verbose=True, argv=None):
    """Time-dependent convection (deepearth.benchmarks.blankenbach.ConvectionBox)."""
    import os
    from .benchmarks.blankenbach import ConvectionBox, REFERENCE
    from .transient import Checkpointer
    from . import output
    cv, tm, ck, s, mc = c['convection'], c['time'], c['checkpoint'], c['solver'], c['mesh']
    law = rheology.from_config(c['rheology'])

    def visc(T_q, edot, depth):
        return law(T_q, edot, depth=depth)
    t0 = time.perf_counter()
    dist, hierarchy, nref = _convection_mesh(c)
    gmg = s['velocity_preconditioner'] == 'gmg'
    amp = None if cv['perturbation_amplitude'] == 'auto' else cv['perturbation_amplitude']
    mesh = hierarchy[-1] if (hierarchy and not gmg and dist is None) else None
    box = ConvectionBox(cv['rayleigh_number'], cv['width'], visc, mc['cells'], mc['element'], mc['grading'],
                        dist, s['device'], hierarchy if gmg else None, cv['initial_temperature'], amp, mesh=mesh)
    cp = box.cp
    rank0 = cp.rank == 0
    name = c['name'] or c['model']
    d = c['output']['directory']
    prefix = os.path.join(d, 'checkpoints', name)
    ckpt = Checkpointer(cp, prefix, keep=ck['keep'], meta={'model': 'convection', 'name': name})
    restart = ck['restart']
    path = None
    if restart == 'latest':
        path = Checkpointer.latest(prefix)
    elif restart != 'none':
        path = restart
        if not os.path.exists(path):
            raise params.InputError([f'checkpoint.restart: no checkpoint index {path!r}'], 'run')

    def num(v, none):
        return none if v == 'none' else v
    solve_kw = dict(method=s['nonlinear'], rtol=s['nonlinear_rtol'], max_it=s['nonlinear_max_it'],
                    switch_rtol=s['switch_rtol'], linear_solver=s['coupled'], velocity_pc=s['velocity_preconditioner'])
    kw = dict(cfl=num(tm['cfl'], np.inf), dt_initial=tm['initial_step'], dt_max=num(tm['max_step'], np.inf),
              growth=tm['growth'], end_time=num(tm['end_time'], np.inf), max_steps=tm['max_steps'],
              steady_tol=tm['steady_tolerance'], error_tol=tm['error_tolerance'], diagnostics=box.diagnostics,
              checkpoint_every=ck['every'], monitor=verbose, solve_kw=solve_kw)
    if path is not None:
        ts = ckpt.resume(path, scheme=tm['scheme'], **kw)
        start = ts.n
        if verbose and rank0:
            print(f'restart from {path}: step {ts.n}, t = {ts.t:.6g}', flush=True)
    else:
        from .transient import TimeStepper
        ts = TimeStepper(cp, box.initial_state(), scheme=tm['scheme'], checkpointer=ckpt, **kw)
        start = None
    series = output.SeriesWriter(c, argv, start_step=start if start is not None else -1)
    if rank0:
        os.makedirs(d, exist_ok=True)
    csv_path = os.path.join(d, name + '_timeseries.csv')
    cols = ['step', 'time', 'dt', 'Nu', 'Nu_gradient', 'Nu_bottom', 'Vrms', 'Tmean', 'Phi_over_Ra', 'W',
            'dT_dt', 'newton_its', 'lin_its']
    if rank0:
        old = []
        if start is not None and os.path.exists(csv_path):
            with open(csv_path) as f:
                old = [row for row in csv.DictReader(f) if int(row['step']) <= start]
        fh = open(csv_path, 'w', newline='')
        wr = csv.DictWriter(fh, cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(old)
        fh.flush()
    every = c['output']['snapshot_every']
    wall = ck['wall_minutes'] * 60.0
    last_ck = [time.perf_counter()]

    def grids(x):
        return _convection_grids(box, x, law, dist)

    def on_step(st):
        if rank0:
            wr.writerow(st.history[-1])
            fh.flush()
        if every and st.n % every == 0:
            series.write(grids(st.x), st.n, st.t)
        if wall > 0:
            elapsed = time.perf_counter() - last_ck[0]
            if cp.size > 1:                   # every process must agree to write
                from .distributed import allreduce_max
                elapsed = float(np.max(allreduce_max(elapsed, cp.comm)))
            if elapsed >= wall:
                ckpt.save(st)
                last_ck[0] = time.perf_counter()
    ts.on_step = on_step
    if every and start is None:
        series.write(grids(ts.x), ts.n, ts.t)
    try:
        x = ts.run()
    finally:
        if rank0:
            fh.close()
    g = grids(x)
    if every and ts.n % every:
        series.write(g, ts.n, ts.t)
    runtime = time.perf_counter() - t0
    diag = box.diagnostics(x, ts.t)
    diag = {k: float(v) for k, v in diag.items()}
    its = [h['newton_its'] for h in ts.history]
    diag.update(steps=int(ts.n), time=float(ts.t), stop_reason=ts.reason, runtime_s=runtime,
                time_steps_this_run=len(ts.history), rejected_steps=int(getattr(ts, 'rejected', 0)),
                mean_newton_its=float(np.mean(its)) if its else 0.0, ndof=int(cp.N), mesh_refinements=nref,
                partitioning='serial' if dist is None else ('distributed' if distributed(c) else 'replicated'),
                checkpoint=Checkpointer.latest(prefix), timeseries=csv_path)
    ref = cv['reference']
    if ref == 'tosi2015_5a':
        diag['reference'] = ref
        if rank0:
            diag.update(_tosi_periodic(csv_path))
    elif ref.startswith('tosi2015_'):
        from .benchmarks.tosi2015 import DIAGNOSTIC, published_summary
        diag['reference'] = ref
        for k, v in published_summary(ref.split('_')[1]).items():
            if k in DIAGNOSTIC and DIAGNOSTIC[k] in diag:
                d = DIAGNOSTIC[k]
                diag[f'{d}_published_mean'] = v['mean']
                diag[f'{d}_difference_from_mean'] = diag[d] / v['mean'] - 1
                diag[f'{d}_within_published_range'] = bool(v['min'] <= diag[d] <= v['max'])
    elif ref != 'none':
        r = REFERENCE[ref.split('_')[1]]
        diag['reference'] = ref
        diag['Nu_reference'], diag['Vrms_reference'] = r['Nu'], r['Vrms']
        diag['Nu_relative_error'] = abs(diag['Nu'] / r['Nu'] - 1)
        diag['Vrms_relative_error'] = abs(diag['Vrms'] / r['Vrms'] - 1)
    return Result(g, diag, runtime)


def _tosi_periodic(csv_path):
    """Case 5a: period and cycle extremes from the time series (the whole
    run, restarts included), against the published codes."""
    from .benchmarks.tosi2015 import periodic_summary, compare_periodic, PERIODIC
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    cols = ['time'] + list(PERIODIC.values())
    data = {k: [float(r[k]) for r in rows if all(r.get(c) not in (None, '') for c in cols)] for k in cols}
    s = periodic_summary(data['time'], data) if len(data['time']) > 2 else None
    if s is None:
        return {'periodic_note': 'fewer than 4 complete cycles in the time series: run longer (time.end_time)'}
    out = dict(s)
    for k, (v, mean, lo, hi, ok) in compare_periodic(s).items():
        out[f'{k}_published_mean'] = mean
        out[f'{k}_within_published_range'] = ok
    return out


def _convection_grids(box, x, law, dist):
    m, cp = box.mesh, box.cp
    u, p, T = cp.split(x)
    from .stokes import strain_rate_invariant
    eta = law(m.at_quad(T), strain_rate_invariant(m, u), depth=1.0 - m.xq[..., 1])[0]
    return [Grid('box', m, {'velocity': u, 'pressure': pressure_on_nodes(m, p), 'temperature': T},
                 {'viscosity': _cell_mean(m, eta)}, owned_cells=None if dist is None else dist.owned_cell)]


def run_subduction_ic(c, verbose=True):
    """Build (and plot) the initial state of a dynamic subduction model; no flow solve."""
    import os
    from . import initial_condition as ic
    from petsc4py import PETSc
    mesh, gx, gz, f, surface = ic.build(c)
    A = f['weak_zone']
    hx, hz = np.diff(gx), np.diff(gz)
    diag = {'cells_x': len(hx), 'cells_depth': len(hz), 'nodes': int(mesh.nn),
            'min_cell_size_km': float(min(hx.min(), hz.min())), 'max_cell_size_km': float(max(hx.max(), hz.max())),
            'temperature_min': float(f['temperature'].min()), 'temperature_max': float(f['temperature'].max()),
            'slab_tip_x_km': float(surface.tip[0]), 'slab_tip_depth_km': float(surface.tip[1]),
            'weak_zone_area_km2': float(mesh.integrate(mesh.at_quad(A)))}
    if verbose:
        print(f"subduction_ic: {len(hx)} x {len(hz)} cells ({mesh.nn} nodes), cell size "
              f"{diag['min_cell_size_km']:.3g}-{diag['max_cell_size_km']:.3g} km; slab tip at "
              f"{surface.tip[1]:.1f} km depth")
    if c['output']['plot'] and PETSc.COMM_WORLD.getRank() == 0:
        d = c['output']['directory']
        os.makedirs(d, exist_ok=True)
        diag['plot'] = ic.plot(os.path.join(d, f"{c['name'] or c['model']}_initial_condition.png"),
                               c, mesh, gx, gz, f, surface)
    g = Grid('domain', mesh, f, depth_down=True)
    return Result([g], diag)


def run_convection3d(c, verbose=True):
    """Steady 3D convection in a box (Q2-Q1 hexahedra); Busse et al. (1994) diagnostics."""
    from . import convection3d as c3
    p, mc = c['convection3d'], c['mesh']
    a, b = p['length_x'], p['length_y']
    nz = mc['cells']
    nx = max(1, round(a * nz)) if mc['cells_x'] == 'auto' else mc['cells_x']
    ny = max(1, round(b * nz)) if mc['cells_y'] == 'auto' else mc['cells_y']
    kw = solver_kw(c)
    rtol = kw.pop('rtol', 1e-9)
    if kw.get('velocity_pc') == 'auto':
        kw.pop('velocity_pc')
    m, u, pr, T, info, heat = c3.steady_convection(
        (nx, ny, nz), p['rayleigh_number'], a, b, c3.busse_viscosity(p['viscosity_contrast']),
        rigid=p['top_bottom'] == 'rigid', amplitude=p['perturbation_amplitude'], relax=p['relaxation'],
        tol=p['tolerance'], max_it=p['max_iterations'], solver=c['solver']['stokes'], verbose=verbose,
        depth=p['anderson_depth'], rtol=rtol, stokes_kw=kw, perturbation=p['perturbation'],
        y_weight=p['perturbation_y_weight'])
    diag = {'cells': [nx, ny, nz], **info}
    diag.update(c3.diagnostics(m, u, T, heat, a, b))
    ref = p['reference']
    if ref != 'none':
        r = c3.REFERENCES[ref]
        diag['reference'] = {k: {'value': diag[k], 'published': v, 'uncertainty': e,
                                 'relative_difference': abs(diag[k] - v) / abs(v)}
                             for k, (v, e) in r['ref'].items()}
        for key, want in (('rayleigh_number', r['Ra']), ('length_x', r['a']), ('length_y', r['b']),
                          ('viscosity_contrast', r['r_eta'])):
            if want is not None and abs(p[key] - want) > 1e-9 * abs(want):
                diag['reference_warning'] = (f'convection3d.{key} = {p[key]:g} differs from the {ref} '
                                             f'setup ({want:g})')
        if (p['top_bottom'] == 'rigid') != r['rigid']:
            diag['reference_warning'] = f"{ref} has {'rigid' if r['rigid'] else 'free-slip'} top and bottom"
    if verbose:
        print(f"convection3d: {nx} x {ny} x {nz} cells, {info['unknowns_stokes']} Stokes unknowns, "
              f"{info['picard_iterations']} Picard iterations, Nu {diag['Nu']:.5f}, Vrms {diag['Vrms']:.4f}")
        for k, d in diag.get('reference', {}).items():
            print(f"  {k:>11s} {d['value']:11.5f}  published {d['published']:10.5f} +- {d['uncertainty']:<7g}"
                  f" rel. difference {d['relative_difference']:.2e}")
        if 'reference_warning' in diag:
            print('  warning:', diag['reference_warning'])
    vis = m.vis_mesh()
    fields = {'velocity': u, 'temperature': T, 'pressure': m.vertex_to_nodes(pr)}
    owned = None if m.layout.size == 1 else np.repeat(m.own_cell, 8)      # distributed: each process its block
    return Result([Grid('box', vis, fields, owned_cells=owned)], diag)


RUNNERS = {'kinematic_slab': run_kinematic_slab, 'box': run_box, 'solcx': run_solcx, 'solkz': run_solkz,
           'convection': run_convection, 'vk2008': run_vk2008, 'subduction_ic': run_subduction_ic,
           'convection3d': run_convection3d}


def run(cfg, verbose=True, argv=None):
    """Run the model a validated configuration describes."""
    from petsc4py import PETSc
    opts = PETSc.Options()
    for k, v in cfg['solver']['petsc_options'].items():
        k = str(k).lstrip('-')
        if not opts.hasName(k):               # the command line takes precedence
            opts.setValue(k, '' if v is True or v is None else str(v))
    t0 = time.perf_counter()
    kw = {'argv': argv} if cfg['model'] == 'convection' else {}
    res = RUNNERS[cfg['model']](cfg, verbose=verbose, **kw)
    res.runtime = time.perf_counter() - t0          # everything: mesh, assembly, solves
    res.diagnostics['wall_time_s'] = res.runtime
    return res
