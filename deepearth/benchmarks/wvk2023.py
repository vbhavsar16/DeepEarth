"""Kinematic-slab subduction benchmark of Wilson & van Keken (2023) /
van Keken & Wilson (2023), "An introductory review of the thermal
structure of subduction zones: II", PEPS, doi:10.1186/s40645-023-00588-6.

Geometry (km, z = depth positive down):  400 x 200 box, straight slab
z = x/2 (dip atan(1/2)) from the trench at (0,0) to (400,200), rigid
overriding plate down to z2 = 40 km with a two-layer crust (z1 = 15 km),
mantle wedge below.  The slab velocity Vs = 100 mm/yr is imposed on the slab
top; the wedge is decoupled from the slab down to dc = 80 km and fully
coupled below dc + 2.5 km with a linear ramp in between.

Case 1: isoviscous wedge.  Case 2: dry-olivine dislocation creep wedge.
Diagnostics: T(200,-100), slab-top average T_s (70-120 km), wedge average
T_w and wedge Vrms over x in [140,240], z from 40 km to the slab.

Non-dimensionalisation follows the paper: h0 = 1 km, kappa0 = 0.7515e-6
m^2/s, v0 = kappa0/h0, k0 = 3.1 W/m/K, T in deg C (T0 = 1 K),
eta0 = 1e21 Pa s.
"""
import time
import numpy as np
from scipy.special import erf

from ..meshing import from_gmsh
from ..stokes import StokesProblem, strain_rate_invariant
from ..heat import HeatProblem
from ..fem import NQ
from .. import rheology
from ..coupled import SteadyCoupledProblem

YR = 365.25 * 24 * 3600.0
KAPPA0 = 0.7515e-6
H0 = 1e3
V0_MMYR = KAPPA0 / H0 * YR * 1e3           # 23.7155 mm/yr
K0 = 3.1
ETA0 = 1e21

PARAMS = dict(
    L=400.0, D=200.0, z1=15.0, z2=40.0, dc=80.0, ramp=2.5,
    Vs_mmyr=100.0, Ts=0.0, Tm=1350.0, age_myr=100.0,
    kc=2.5 / K0, km=1.0, rhoc=2750.0 / 3300.0, rhom=1.0,
    H1=1.3e-6 * H0 ** 2 / K0, H2=0.27e-6 * H0 ** 2 / K0,
    qs=0.065 * H0 / K0,
    # dry olivine dislocation creep (Karato & Wu 1993 as used in the paper)
    A_disl=28968.6, E_disl=540e3, n_disl=3.5, eta_max=1e25, T_kelvin_offset=273.0,
)

REFERENCE = {   # TerraFERMA, finest mesh (fm = 0.5), Wilson & van Keken 2023
    1: dict(T200_100=516.86, Ts=451.63, Tw=926.15, Vrms=34.64),
    2: dict(T200_100=682.80, Ts=572.05, Tw=937.37, Vrms=40.77),
}
ZIO = {1: 139.0, 2: 154.0}

# Wilson & van Keken (2023, PEPS 10:68), Tables 4 (case 1) and 5 (case 2):
# (code, fm, T ndof, T(200,-100), Ts, Tw, Vrms), checked against the PDF.
PUBLISHED = {
    1: [('TerraFERMA TH P2P1P2', 2.0, 21403, 517.17, 451.83, 926.62, 34.64),
        ('TerraFERMA TH P2P1P2', 1.0, 83935, 516.95, 451.71, 926.33, 34.64),
        ('TerraFERMA TH P2P1P2', 0.5, 332307, 516.86, 451.63, 926.15, 34.64),
        ('Sepran TH P2P1P2', 2.0, 17585, 514.83, 450.74, 925.47, 34.29),
        ('Sepran TH P2P1P2', 1.5, 30851, 515.37, 451.07, 925.71, 34.36),
        ('Sepran TH P2P1P2', 1.0, 68633, 516.08, 451.31, 926.34, 34.45),
        ('Sepran TH P2P1P2', 0.75, 121366, 516.24, 451.31, 926.30, 34.50),
        ('Sepran TH P2P1P2', 0.5, 270348, 516.47, 451.40, 926.30, 34.54),
        ('Sepran PF P2P2', 2.0, 17585, 515.07, 450.92, 926.03, 34.28),
        ('Sepran PF P2P2', 1.5, 30851, 515.54, 451.20, 926.11, 34.35),
        ('Sepran PF P2P2', 1.0, 68633, 516.17, 451.37, 926.56, 34.45),
        ('Sepran PF P2P2', 0.75, 121366, 516.29, 451.34, 926.44, 34.50),
        ('Sepran PF P2P2', 0.5, 270348, 516.48, 451.40, 926.37, 34.54)],
    2: [('TerraFERMA TH P2P1P2', 2.0, 21403, 683.05, 571.58, 936.65, 40.89),
        ('TerraFERMA TH P2P1P2', 1.0, 83935, 682.87, 572.23, 936.11, 40.78),
        ('TerraFERMA TH P2P1P2', 0.5, 332307, 682.80, 572.05, 937.37, 40.77),
        ('Sepran TH P2P1P2', 2.0, 17581, 681.28, 570.26, 935.47, 41.05),
        ('Sepran TH P2P1P2', 1.5, 30947, 682.48, 570.73, 937.11, 40.91),
        ('Sepran TH P2P1P2', 1.0, 68713, 683.07, 571.23, 940.47, 40.92),
        ('Sepran TH P2P1P2', 0.75, 121574, 682.97, 571.62, 941.23, 41.00),
        ('Sepran TH P2P1P2', 0.5, 270668, 682.92, 572.04, 941.28, 41.06),
        ('Sepran PF P2P2', 2.0, 17585, 682.38, 567.96, 936.52, 40.67),
        ('Sepran PF P2P2', 1.5, 30851, 683.67, 569.60, 942.73, 40.63),
        ('Sepran PF P2P2', 1.0, 68633, 683.61, 571.86, 941.18, 40.87),
        ('Sepran PF P2P2', 0.75, 121366, 683.03, 571.77, 940.32, 40.98),
        ('Sepran PF P2P2', 0.5, 270348, 682.38, 571.44, 939.73, 41.06)],
}

REG = dict(upper_crust=1, lower_crust=2, wedge_a=3, wedge_diag=4, wedge_b=5, slab=6)


def build_mesh(fm=1.0, zio=139.0, p=PARAMS, element='p2p1'):
    """Build the benchmark geometry with gmsh; fm = element size (km) at the coupling point."""
    import gmsh
    L, D, z1, z2, dc, ramp = p['L'], p['D'], p['z1'], p['z2'], p['dc'], p['ramp']
    if element == 'q2q1':
        fm = 2 * fm                      # subdivided once below
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.add('wvk2023')
    g = gmsh.model.geo
    P = {}

    def pt(name, x, z):
        P[name] = g.addPoint(x, z, 0.0)

    pt('O', 0, 0); pt('TR', L, 0); pt('BL', 0, D)
    for z in [z1, z2, 70.0, dc, dc + ramp, 100.0, 120.0, D]:
        pt(f's{z:g}', 2 * z, z)                      # slab surface points z = x/2
    pt('R1', L, z1); pt('R2', L, z2); pt('Rio', L, zio)
    pt('W140', 140.0, z2); pt('W240', 240.0, z2)

    def ln(a, b):
        return g.addLine(P[a], P[b])

    sl = {}
    seq = ['O', f's{z1:g}', f's{z2:g}', 's70', f's{dc:g}', f's{dc + ramp:g}', 's100', 's120', f's{D:g}']
    for a, b in zip(seq[:-1], seq[1:]):
        sl[(a, b)] = ln(a, b)
    slab_lines = list(sl.values())
    top = ln('O', 'TR')
    r_a, r_b, r_c, r_d = ln('TR', 'R1'), ln('R1', 'R2'), ln('R2', 'Rio'), ln('Rio', f's{D:g}')
    bottom = ln(f's{D:g}', 'BL')
    left = ln('BL', 'O')
    z1line = ln(f's{z1:g}', 'R1')
    pb1, pb2, pb3 = ln(f's{z2:g}', 'W140'), ln('W140', 'W240'), ln('W240', 'R2')
    d140, d240 = ln('W140', 's70'), ln('W240', 's120')

    S = {}
    S['upper_crust'] = g.addPlaneSurface([g.addCurveLoop([top, r_a, -z1line, -slab_lines[0]])])
    S['lower_crust'] = g.addPlaneSurface([g.addCurveLoop([z1line, r_b, -pb3, -pb2, -pb1, -slab_lines[1]])])
    S['wedge_a'] = g.addPlaneSurface([g.addCurveLoop([pb1, d140, -slab_lines[2]])])
    S['wedge_diag'] = g.addPlaneSurface([g.addCurveLoop([pb2, d240, -slab_lines[6], -slab_lines[5],
                                                         -slab_lines[4], -slab_lines[3], -d140])])
    S['wedge_b'] = g.addPlaneSurface([g.addCurveLoop([pb3, r_c, r_d, -slab_lines[7], -d240])])
    S['slab'] = g.addPlaneSurface([g.addCurveLoop(slab_lines + [bottom, left])])
    g.synchronize()

    for name, s in S.items():
        gmsh.model.addPhysicalGroup(2, [s], REG[name])
    B = dict(top=[top], left=[left], bottom=[bottom], right_crust=[r_a, r_b],
             right_wedge_in=[r_c], right_wedge_out=[r_d],
             slab_crust=slab_lines[:2], slab_wedge=slab_lines[2:],
             slab_ts=slab_lines[3:7], plate_base=[pb1, pb2, pb3])
    btag = {}
    for i, (name, lines) in enumerate(B.items()):
        gmsh.model.addPhysicalGroup(1, lines, 100 + i)
        btag[name] = 100 + i

    # ---- mesh size fields ---------------------------------------------------
    f = gmsh.model.mesh.field
    f.add('Distance', 1)
    f.setNumbers(1, 'PointsList', [P[f's{dc:g}'], P[f's{dc + ramp:g}']])
    f.add('Threshold', 2)
    f.setNumber(2, 'InField', 1)
    f.setNumber(2, 'SizeMin', fm); f.setNumber(2, 'SizeMax', 6 * fm)
    f.setNumber(2, 'DistMin', 5.0); f.setNumber(2, 'DistMax', 100.0)
    f.add('Distance', 3)
    f.setNumbers(3, 'CurvesList', slab_lines + [pb1, pb2, pb3])
    f.setNumber(3, 'Sampling', 400)
    f.add('Threshold', 4)
    f.setNumber(4, 'InField', 3)
    f.setNumber(4, 'SizeMin', 2 * fm); f.setNumber(4, 'SizeMax', 6 * fm)
    f.setNumber(4, 'DistMin', 5.0); f.setNumber(4, 'DistMax', 80.0)
    f.add('Min', 5)
    f.setNumbers(5, 'FieldsList', [2, 4])
    f.setAsBackgroundMesh(5)
    gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
    gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 0)
    if element == 'q2q1':
        # all-quadrilateral mesh: frontal-Delaunay for quads at twice the
        # size, Blossom recombination, then every element is split into
        # quadrilaterals (a quad into 4, a leftover triangle into 3), which
        # halves the size back to fm and leaves no triangle at any resolution
        # (gmsh's full-quad recombination fails on curves with one segment)
        gmsh.option.setNumber('Mesh.Algorithm', 8)
        gmsh.option.setNumber('Mesh.RecombineAll', 1)
        gmsh.option.setNumber('Mesh.RecombinationAlgorithm', 1)
        gmsh.option.setNumber('Mesh.SubdivisionAlgorithm', 1)
    else:
        gmsh.option.setNumber('Mesh.Algorithm', 6)
    gmsh.model.mesh.generate(2)
    tm = from_gmsh(gmsh, REG, btag)
    gmsh.finalize()
    return tm


# ---------------------------------------------------------------------------
def backarc_geotherm(z, zio, p=PARAMS):
    """Continental geotherm on the wedge-side boundary (eq. 108 of part II)."""
    Ts, Tm, z1, z2 = p['Ts'], p['Tm'], p['z1'], p['z2']
    kc, km, H1, H2, qs = p['kc'], p['km'], p['H1'], p['H2'], p['qs']
    q1 = qs - H1 * z1
    q2 = q1 - H2 * (z2 - z1)
    T1 = Ts - H1 * z1 ** 2 / (2 * kc) + qs / kc * z1
    T2 = T1 - H2 * (z2 - z1) ** 2 / (2 * kc) + q1 / kc * (z2 - z1)
    return np.where(z <= z1, Ts - H1 * z ** 2 / (2 * kc) + qs / kc * z,
                    np.where(z <= z2, T1 - H2 * (z - z1) ** 2 / (2 * kc) + q1 / kc * (z - z1),
                             np.minimum(Tm, T2 + q2 / km * (z - z2))))


def trench_geotherm(z, p=PARAMS):
    zd = 2 * np.sqrt(KAPPA0 * p['age_myr'] * 1e6 * YR) / H0
    return p['Ts'] + (p['Tm'] - p['Ts']) * erf(z / zd)


class KinematicSlabModel:
    """Steady-state kinematic-slab model: wedge Stokes + slab Stokes + heat.

    The geometry, scales and boundary conditions here are those of Wilson &
    van Keken (2023); a subclass changes them through the class attributes
    below and the methods make_mesh, slab_direction, _setup_heat, flow_law
    and diagnostics (see deepearth.benchmarks.vk2008)."""
    KAPPA0, H0, ETA0, V0_MMYR = KAPPA0, H0, ETA0, V0_MMYR
    WEDGE_REGIONS = ('wedge_a', 'wedge_diag', 'wedge_b')
    SLAB_TOP = ('slab_crust', 'slab_wedge')

    def __init__(self, case=1, fm=1.0, p=PARAMS, stokes_options=None, verbose=True, nref=0,
                 law=None, zio=None, stokes_solver='auto', stokes_kw=None, distributed=False,
                 element='p2p1', device='cpu'):
        """case selects the benchmark defaults (1: isoviscous wedge, 2: dry-olivine
        dislocation creep); ``law`` (any deepearth.rheology.FlowLaw, dimensional) and
        ``zio`` (depth of the inflow/outflow switch on the wedge-side boundary,
        km) override them.  ``stokes_solver``/``stokes_kw`` choose the linear
        solver of the Stokes solves (deepearth.solvers).

        nref > 0: mesh at element size fm * 2**nref with gmsh, then refine it
        uniformly nref times with DMPlex (same final size fm, same grading);
        the nested levels are kept for geometric multigrid (wedge_hierarchy).

        distributed=True: run on all MPI processes with a distributed mesh
        (deepearth.distributed): the coarse mesh is built on process 0, partitioned
        and refined nref times in parallel, and the wedge Stokes + heat
        problem is solved by the coupled SNES on the distributed mesh (from
        an isoviscous coupled solve as initial guess).  Diagnostics are
        global; fields (self.T, ...) are local to each process.
        distributed='replicated': every process builds the whole mesh and
        keeps its part (DistributedMesh.from_replicated); same solvers.

        element: 'p2p1' (Taylor-Hood triangles, default) or 'q2q1' (Taylor-Hood
        quadrilaterals: gmsh recombines the triangulation into quads; the
        temperature is Q2 on the same nodes).
        device: 'cpu', 'cuda', 'hip' or 'kokkos' for the coupled solver
        (deepearth.coupled.SteadyCoupledProblem)."""
        self.case, self.p, self.verbose = case, p, verbose
        self.element, self.device = element, device
        self.zio = ZIO[case] if zio is None else zio
        self.stokes_solver, self.stokes_kw = stokes_solver, dict(stokes_kw or {})
        self._law_override = law
        t0 = time.time()
        self.dist = None
        if distributed:
            from petsc4py import PETSc
            from ..distributed import DistributedMesh
            comm = PETSc.COMM_WORLD
            self._rank = comm.getRank()
            if distributed == 'replicated':
                from ..refine import refine_hierarchy
                coarse = self.make_mesh(fm * 2 ** nref, element)
                levels = refine_hierarchy(coarse, nref) if nref > 0 else [coarse]
                self.dist = DistributedMesh.from_replicated(levels, comm)
            else:
                coarse = self.make_mesh(fm * 2 ** nref, element) if self._rank == 0 else None
                self.dist = DistributedMesh.from_tagged(coarse, nref, comm)
            self.levels = None
            self.tm = self.dist.tm
        elif nref > 0:
            from ..refine import refine_hierarchy
            self.levels = refine_hierarchy(self.make_mesh(fm * 2 ** nref, element), nref)
            self.tm = self.levels[-1]
        else:
            self.levels = None
            self.tm = self.make_mesh(fm, element)
        self.mesh = self.tm.mesh
        m = self.mesh
        self._NQ = getattr(m, 'Nv', NQ)
        self.Vs = p['Vs_mmyr'] / self.V0_MMYR
        self.tdir = self.slab_direction()
        self.stokes_options = stokes_options
        self._law = self.flow_law()
        # a Newtonian wedge needs one Stokes solve; anything else is nonlinear
        self.nonlinear = not isinstance(self._law, rheology.Constant)
        # submeshes for the two velocity problems (velocity is discontinuous
        # across the decoupled part of the slab-wedge interface)
        wmask = self.tm.region_mask(*self.WEDGE_REGIONS)
        if self.dist is not None:          # the wedge with its own global numbering
            self.wedge_dist, self.wmap = self.dist.submesh(wmask)
            self.wedge = self.wedge_dist.mesh
        else:
            self.wedge, self.wmap = m.submesh(wmask)
        self.slab, self.smap = m.submesh(self.tm.region_mask('slab'))
        self._setup_heat()
        if self.dist is None:
            self._log(f'mesh: {m.nv} vertices, {m.ne} cells, T dofs {m.nn}, '
                      f'wedge Stokes dofs {2 * self.wedge.nn + self.wedge.nv} ({time.time() - t0:.1f}s)')
        else:
            d = self.dist
            self._log(f'distributed mesh on {d.size} processes: T dofs {d.nn_global} '
                      f'({time.time() - t0:.1f}s)')

    def make_mesh(self, fm, element):
        """TaggedMesh of the geometry at element size fm (km) near the corner."""
        return build_mesh(fm, self.zio, self.p, element)

    def slab_direction(self):
        """Unit vector along the slab top, pointing down-dip."""
        return np.array([2.0, 1.0]) / np.sqrt(5.0)

    def _log(self, s):
        if self.verbose and getattr(self, '_rank', 0) == 0:
            print(s, flush=True)

    @staticmethod
    def _to_sub(parent_nodes, node_map, nparent):
        inv = -np.ones(nparent, np.int64)
        inv[node_map] = np.arange(len(node_map))
        s = inv[parent_nodes]
        return s[s >= 0]

    # ---- velocity -----------------------------------------------------------
    def solve_slab(self):
        if self.dist is not None:
            # Isoviscous slab with the velocity prescribed on its top: the
            # exact Stokes solution is the rigid translation (zero stress, so
            # the open ends are traction free too).  The serial solve below
            # returns it to round-off.
            self.u_slab = np.tile(self.Vs * self.tdir, (self.slab.nn, 1))
            self.p_slab = np.zeros(self.slab.nv)
            return
        st = StokesProblem(self.slab, prefix='slab_')
        nodes = self._to_sub(self.tm.boundary_nodes(*self.SLAB_TOP), self.smap, self.mesh.nn)
        st.set_velocity_bc(nodes, self.Vs * self.tdir[0], self.Vs * self.tdir[1])
        # isoviscous: the solution is a rigid translation, so any viscosity law gives the same field
        kw = dict(self.stokes_kw)
        if kw.get('velocity_pc') == 'gmg':      # no hierarchy for the slab (a rigid translation)
            kw.pop('velocity_pc')
        self.u_slab, self.p_slab = st.solve(np.ones(self.slab.wdet.shape), options=self.stokes_options,
                                            solver=self.stokes_solver, **kw)

    def _has_levels(self):
        return bool(self.dist.levels if self.dist is not None else self.levels)

    def wedge_hierarchy(self):
        """Nested wedge meshes [coarsest, ..., self.wedge] (needs nref > 0);
        distributed: the wedge views of the distributed levels."""
        W = self.WEDGE_REGIONS
        if self.dist is not None:
            if not self.dist.levels:
                raise ValueError('build the model with nref > 0 for a mesh hierarchy')
            return ([lv.submesh(lv.tm.region_mask(*W))[0] for lv in self.dist.levels[:-1]]
                    + [self.wedge_dist])
        if not self.levels:
            raise ValueError('build the model with nref > 0 for a mesh hierarchy')
        return [l.mesh.submesh(l.region_mask(*W))[0] for l in self.levels[:-1]] + [self.wedge]

    def _wedge_problem(self, parallel=False, hierarchy=None):
        if parallel:
            from ..parallel import ParallelStokesProblem
            st = ParallelStokesProblem(self.wedge_dist if self.dist is not None else self.wedge,
                                       prefix='stokes_', hierarchy=hierarchy, device=self.device)
        else:
            st = StokesProblem(self.wedge, prefix='stokes_')
        p = self.p
        n_s = self._to_sub(self.tm.boundary_nodes('slab_wedge'), self.wmap, self.mesh.nn)
        z = self.wedge.x[n_s, 1]
        ramp = np.clip((z - p['dc']) / p['ramp'], 0.0, 1.0)
        st.set_velocity_bc(n_s, self.Vs * ramp * self.tdir[0], self.Vs * ramp * self.tdir[1])
        n_p = self._to_sub(self.tm.boundary_nodes('plate_base'), self.wmap, self.mesh.nn)
        st.set_velocity_bc(n_p, 0.0, 0.0)
        return st

    def flow_law(self):
        """Wedge rheology (dimensional): any deepearth.rheology.FlowLaw can go here."""
        if self._law_override is not None:
            return self._law_override
        p = self.p
        if self.case == 1:
            return rheology.Constant(self.ETA0)
        return rheology.Composite(rheology.Dislocation(p['A_disl'], p['E_disl'], p['n_disl']),
                                  rheology.Constant(p['eta_max']))

    def wedge_rheology(self, T_q, edot_q):
        """(eta, dln eta/dln edot, dln eta/dT) at wedge quadrature points.

        T_q in model units (deg C), edot_q nondimensional; eta returned
        nondimensional."""
        eta, s_e, s_T = self._law(T_q + self.p['T_kelvin_offset'], edot_q * self.KAPPA0 / self.H0 ** 2)
        return eta / self.ETA0, s_e, s_T

    def wedge_viscosity(self, u_w, T):
        """Nondimensional viscosity at wedge quadrature points."""
        Tq = self.mesh.at_quad(T)[self.wedge.parent_cells]
        return self.wedge_rheology(Tq, strain_rate_invariant(self.wedge, u_w))[0]

    # ---- temperature --------------------------------------------------------
    def _setup_heat(self):
        m, p, tm = self.mesh, self.p, self.tm
        hp = HeatProblem(m, dist=self.dist)
        n = tm.boundary_nodes('top')
        hp.set_bc(n, p['Ts'])
        n = tm.boundary_nodes('left')
        hp.set_bc(n, trench_geotherm(m.x[n, 1], p))
        n = tm.boundary_nodes('right_crust', 'right_wedge_in')
        hp.set_bc(n, backarc_geotherm(m.x[n, 1], self.zio, p))
        self.heat = hp
        crust = tm.region_mask('upper_crust', 'lower_crust')
        nq = m.wdet.shape[1]
        self.k_q = np.where(crust, p['kc'], p['km'])[:, None] * np.ones(nq)
        self.rhocp_q = np.where(crust, p['rhoc'], p['rhom'])[:, None] * np.ones(nq)
        H = np.zeros(m.ne)
        H[tm.region_mask('upper_crust')] = p['H1']
        H[tm.region_mask('lower_crust')] = p['H2']
        self.H_q = H[:, None] * np.ones(nq)

    def velocity_on_cells(self, u_w):
        """Cell-wise P2 velocity (ne,6,2) on the full mesh (zero in the plate)."""
        ve = np.zeros((self.mesh.ne, self.mesh.cells.shape[1], 2))
        ve[self.wedge.parent_cells] = u_w[self.wedge.cells]
        ve[self.slab.parent_cells] = self.u_slab[self.slab.cells]
        return ve

    def solve_heat(self, u_w):
        v_q = np.einsum('qa,ead->eqd', self._NQ, self.velocity_on_cells(u_w))
        return self.heat.solve(self.k_q, self.rhocp_q, v_q, self.H_q)

    # ---- driver -------------------------------------------------------------
    def coupled_problem(self, viscosity=None):
        """Wedge Stokes + full-mesh heat as one SNES problem (``viscosity``:
        default the wedge rheology)."""
        p, tm = self.p, self.tm
        cp = SteadyCoupledProblem(self.mesh, self.wedge, self.wmap, viscosity or self.wedge_rheology,
                                  self.k_q, self.rhocp_q, self.H_q,
                                  self.velocity_on_cells(np.zeros((self.wedge.nn, 2))), dist=self.dist,
                                  hierarchy=self.wedge_hierarchy() if self._has_levels() else None,
                                  device=self.device)
        st = self._wedge_problem()
        cp._add_bc(st.bc_dofs, st.bc_vals)        # same dof numbering for u
        hp = self.heat
        cp.set_temperature_bc(hp.bc_nodes, hp.bc_vals)
        return cp

    def run(self, nonlinear_solver='auto', rtol=None, max_it=100, monitor=None,
            snes_options=None, **kw):
        """Solve the steady problem.

        nonlinear_solver:
          'auto' (default): SNES Newton from the isoviscous guess, falling
              back to 'picard-newton' from the same guess if it fails; if
              that fails too (coarse meshes, where the coupled Picard step
              can overshoot), segregated Picard steps ('picard-split') until
              the relative change is below 1e-3, then coupled Newton (to the
              residual the first attempt aimed at); if Newton still fails,
              more segregated steps (to 1e-5, then 1e-7) before each retry;
              if Newton cannot improve on the converged segregated solution
              (round-off on very coarse meshes), that solution is returned
              (nl_stats['fallback'] says which path was taken).
              The segregated steps are under-relaxed (picard_relax=0.5).
          'picard-newton': SNES, Picard steps then Newton.
          'newton': SNES Newton from the isoviscous initial guess.
          'picard': SNES with the Picard (no viscosity derivative) Jacobian.
          'picard-split': the original segregated Picard loop (Stokes solve,
              then heat solve, repeat), kept for reference.  ``picard_relax``
              (keyword, in (0, 1], default 1) under-relaxes it: the viscosity
              used is eta_new^a eta_prev^(1-a).
        For a Newtonian (case 1) wedge all choices give the same answer.
        """
        if not (self.nonlinear and nonlinear_solver == 'auto'):
            return self._run(nonlinear_solver, rtol, max_it, monitor, snes_options, **kw)
        try:
            return self._run(nonlinear_solver, rtol, max_it, monitor, snes_options, **kw)
        except RuntimeError as e:
            first = dict(getattr(self, '_last_cp_stats', {}))
            self._log(f'  auto: coupled solve failed ({e}); segregated Picard to 1e-3, then coupled SNES')
        t0 = time.time()
        target = (1e-8 if rtol is None else rtol) * first.get('F0', 0.0)
        state, its = None, 0
        for tol in (1e-3, 1e-5, 1e-7):
            self._run('picard-split', tol, max(max_it, 300), monitor, snes_options, picard_relax=0.5,
                      start=state)
            its += self.nl_stats.get('its', 0)
            state = (self.u_wedge, self.p_wedge, self.T)
            x0 = np.concatenate([np.asarray(self.u_wedge).ravel(), self.p_wedge, self.T])
            try:
                return self._run_coupled_from(x0, 'newton', target, max_it, monitor, snes_options, t0,
                                              dict(split_its=its, fallback='picard-split'), **kw)
            except RuntimeError as e:
                err = e
                self._log(f'  auto: Newton after segregated Picard to {tol:.0e} failed; continuing Picard')
        if not self.nl_stats.get('converged'):
            raise RuntimeError(f'{err} Every fallback failed too (segregated Picard, under-relaxed, '
                               f'relative change {self.nl_stats.get("rel_change", float("nan")):.1e} after '
                               f'{self.nl_stats.get("its")} steps): the mesh is probably too coarse to '
                               f'resolve the wedge corner; refine it, or run picard-split with a smaller '
                               f'picard_relax.')
        # Newton cannot polish further (residual at round-off for this mesh):
        # the segregated Picard solution, converged to 1e-7, is the answer
        self._run('picard-split', 1e-7, max(max_it, 300), monitor, snes_options, picard_relax=0.5,
                  start=state)
        self.nl_stats.update(split_its=its + self.nl_stats.get('its', 0), fallback='picard-split-only')
        self.runtime = time.time() - t0
        return self.diagnostics()

    def _run_coupled_from(self, x0, method, atol, max_it, monitor, snes_options, t0, extra, **kw):
        kw.pop('picard_relax', None)
        kw.pop('start', None)
        cp = self.coupled_problem()
        x = cp.solve(x0, method=method, rtol=1e-8 if atol <= 0 else 0.0, atol=max(atol, 1e-12),
                     max_it=max_it, monitor=self.verbose if monitor is None else monitor,
                     options=snes_options, **kw)
        u, p_c, T = cp.split(x)
        self.u_wedge, self.p_wedge, self.T = u.copy(), p_c.copy(), T.copy()
        self.nl_stats = dict(cp.stats, **extra)
        self.runtime = time.time() - t0
        self._log(f'solve time {self.runtime:.1f}s')
        return self.diagnostics()

    def _run(self, nonlinear_solver, rtol, max_it, monitor, snes_options, **kw):
        relax = float(kw.pop('picard_relax', 1.0))
        start = kw.pop('start', None)          # (u_wedge, p_wedge, T) to continue from
        t0 = time.time()
        monitor = self.verbose if monitor is None else monitor
        if self.dist is not None and nonlinear_solver != 'picard-split':
            return self._run_distributed(nonlinear_solver, rtol, max_it, monitor, snes_options, t0, **kw)
        self.solve_slab()
        # with a refinement hierarchy the wedge Stokes solve can use geometric multigrid
        levels = self.dist.levels if self.dist is not None else self.levels
        st = self._wedge_problem(parallel=bool(levels) or self.dist is not None,
                                 hierarchy=self.wedge_hierarchy() if levels else None)
        # Newtonian wedge: its viscosity; otherwise an isoviscous first guess
        if start is not None:
            u_w, p_w, T = start
        else:
            eta0 = np.full(self.wedge.wdet.shape, self._law.eta / self.ETA0 if not self.nonlinear else 1.0)
            u_w, p_w = st.solve(eta0, options=self.stokes_options, solver=self.stokes_solver,
                                **self.stokes_kw)
            T = self.solve_heat(u_w)
        self.nl_stats = {}
        if self.nonlinear and nonlinear_solver == 'picard-split':
            rtol = 1e-6 if rtol is None else rtol
            if not 0.0 < relax <= 1.0:
                raise ValueError('picard_relax must be in (0, 1]')
            eta_prev = None
            for it in range(1, max_it + 1):
                eta = self.wedge_viscosity(u_w, T)
                if eta_prev is not None and relax < 1.0:
                    # under-relaxation in log viscosity (geometric mean of the
                    # new and previous viscosity): damps the oscillation of
                    # plain Picard on coarse meshes
                    eta = np.exp(relax * np.log(eta) + (1.0 - relax) * np.log(eta_prev))
                eta_prev = eta
                u_new, p_w = st.solve(eta, options=self.stokes_options, solver=self.stokes_solver,
                                      **self.stokes_kw)
                T_new = self.solve_heat(u_new)
                du = self._rel_change(u_new, u_w, wedge=True)
                dT = self._rel_change(T_new, T)
                u_w, T = u_new, T_new
                self._log(f'  Picard {it:3d}: |du|/|u| = {du:.2e}  |dT|/|T| = {dT:.2e}')
                if max(du, dT) < rtol:
                    break
            self.nl_stats = dict(its=it, converged=bool(max(du, dT) < rtol), rel_change=float(max(du, dT)))
        elif self.nonlinear:
            cp = self.coupled_problem()
            x0 = np.concatenate([u_w.ravel(), p_w, T])
            self._last_cp_stats = cp.stats = {}
            try:
                x = cp.solve(x0, method=nonlinear_solver, rtol=1e-8 if rtol is None else rtol,
                             max_it=max_it, monitor=monitor, options=snes_options, **kw)
            finally:
                self._last_cp_stats = cp.stats
            u, p_c, T = cp.split(x)
            u_w, p_w = u.copy(), p_c.copy()
            T = T.copy()
            self.nl_stats = cp.stats
            self._log('  ' + ', '.join(f'{k}={v:.2f}' if isinstance(v, float) else f'{k}={v}'
                                       for k, v in cp.stats.items()))
        self.u_wedge, self.p_wedge, self.T = u_w, p_w, T
        self.runtime = time.time() - t0
        self._log(f'solve time {self.runtime:.1f}s')
        return self.diagnostics()

    def _rel_change(self, new, old, wedge=False):
        """|new - old| / |new| over all nodes (global with a distributed mesh)."""
        if self.dist is None:
            return np.linalg.norm(new - old) / np.linalg.norm(new)
        d = self.wedge_dist if wedge else self.dist
        a = (np.asarray(new - old) ** 2).reshape(len(new), -1).sum(1)
        b = (np.asarray(new) ** 2).reshape(len(new), -1).sum(1)
        num, den = d.sum_owned_nodes(np.column_stack([a, b]))
        return float(np.sqrt(num / den))

    def _run_distributed(self, nonlinear_solver, rtol, max_it, monitor, snes_options, t0, **kw):
        self.solve_slab()
        eta0 = self._law.eta / self.ETA0 if not self.nonlinear else 1.0

        def iso(T_q, e):
            return np.full_like(T_q, eta0), np.zeros_like(T_q), np.zeros_like(T_q)

        # Newtonian wedge (or the isoviscous first guess): Stokes does not
        # depend on T, so Newton converges in about three steps
        cp = self.coupled_problem(iso)
        x0 = np.zeros(cp.n)
        x0[cp.offT:] = self.p['Tm']
        lin = dict(kw)
        x = cp.solve(x0, method='newton', rtol=1e-10, max_it=20, monitor=monitor, options=snes_options,
                     **{k: v for k, v in lin.items() if k in ('linear_solver', 'velocity_pc')})
        self.nl_stats = {}
        if self.nonlinear:
            cp = self.coupled_problem()
            try:
                x = cp.solve(x, method=nonlinear_solver, rtol=1e-8 if rtol is None else rtol,
                             max_it=max_it, monitor=monitor, options=snes_options, **kw)
            finally:
                self._last_cp_stats = cp.stats
            self.nl_stats = cp.stats
            self._log('  ' + ', '.join(f'{k}={v:.2f}' if isinstance(v, float) else f'{k}={v}'
                                       for k, v in cp.stats.items()))
        u, p_c, T = cp.split(x)
        self.u_wedge, self.p_wedge, self.T = u.copy(), p_c.copy(), T.copy()
        self.runtime = time.time() - t0
        self._log(f'solve time {self.runtime:.1f}s')
        return self.diagnostics()

    def diagnostics(self):
        if self.dist is not None:
            return self._diagnostics_distributed()
        m, T = self.mesh, self.T
        out = {}
        out['T200_100'] = float(m.evaluate(T, [[200.0, 100.0]])[0])
        # slab-top average between 70 and 120 km depth: exact Simpson on P2 edges
        e = self.tm.boundaries['slab_ts']
        Ls = np.linalg.norm(m.x[e[:, 1]] - m.x[e[:, 0]], axis=1)
        mid = np.array([m.midnode(a, b) for a, b in e])
        out['Ts'] = float(np.sum(Ls * (T[e[:, 0]] + 4 * T[mid] + T[e[:, 1]]) / 6) / Ls.sum())
        # wedge-corner averages over the cells of region 'wedge_diag'
        mask = self.tm.region_mask('wedge_diag')
        area = m.integrate(np.ones(m.wdet.shape), mask)
        out['Tw'] = m.integrate(m.at_quad(T), mask) / area
        vq = np.einsum('qa,ead->eqd', self._NQ, self.velocity_on_cells(self.u_wedge))
        out['Vrms'] = float(np.sqrt(m.integrate(np.sum(vq ** 2, axis=-1), mask) / area) * self.V0_MMYR)
        out['T_ndof'] = m.nn
        return out

    def _diagnostics_distributed(self):
        from ..distributed import allreduce_sum
        d, m, T = self.dist, self.mesh, self.T
        out = {'T200_100': float(d.evaluate(T, [[200.0, 100.0]])[0])}
        e = self.tm.boundaries['slab_ts']
        mid = np.array([m.midnode(a, b) for a, b in e], np.int64)
        own = d.owned_node[mid] if len(mid) else np.zeros(0, bool)  # each edge counted once
        e, mid = e[own], mid[own]
        Ls = np.linalg.norm(m.x[e[:, 1]] - m.x[e[:, 0]], axis=1)
        num, den = allreduce_sum([np.sum(Ls * (T[e[:, 0]] + 4 * T[mid] + T[e[:, 1]]) / 6), Ls.sum()], d.comm)
        out['Ts'] = float(num / den)
        mask = self.tm.region_mask('wedge_diag')
        area = d.integrate(np.ones(m.wdet.shape), mask)
        out['Tw'] = d.integrate(m.at_quad(T), mask) / area
        vq = np.einsum('qa,ead->eqd', self._NQ, self.velocity_on_cells(self.u_wedge))
        out['Vrms'] = float(np.sqrt(d.integrate(np.sum(vq ** 2, axis=-1), mask) / area) * self.V0_MMYR)
        out['T_ndof'] = d.nn_global
        return out
