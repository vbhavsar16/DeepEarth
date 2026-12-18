"""Subduction-zone benchmark of van Keken et al. (2008), "A community
benchmark for subduction zone modeling", PEPI 171, 187-197,
doi:10.1016/j.pepi.2008.04.015.

Geometry (km, z = depth positive down): 660 x 600 box, straight slab top
z = x (45 degrees) from the trench at (0, 0), rigid overriding plate down to
50 km, mantle wedge below; the slab moves at 5 cm/yr.  The slab and the
plate are decoupled down to the corner (50, 50); below it the wedge is
coupled to the slab, with a short linear velocity ramp (``ramp_km`` along the
slab, 2 km by default as in the paper's UM runs).

Cases:
  1a  isoviscous, analytic Batchelor corner flow in the wedge (heat only)
  1b  isoviscous Stokes, Batchelor velocity on the wedge's outer boundaries
  1c  isoviscous Stokes, stress-free outer boundaries
  2a  as 1c, diffusion creep:   eta = A exp(E / R T)
  2b  as 1c, dislocation creep: eta = A exp(E / n R T) edot^((1-n)/n)
with eta_eff = (1/eta + 1/eta_max)^-1, eta_max = 1e26 Pa s.

Temperature: 0 C at the top, 1300 C on the wedge's right side, a linear
geotherm (0 to 1300 C over 0-50 km) on the plate's right side, a 50 Myr
half-space profile on the slab inflow (x = 0); outflow is stress- and
flux-free.  k = 3 W/m/K, rho = 3300 kg/m^3, cp = 1250 J/kg/K.

Diagnostics (deg C) on the paper's 6 km grid, T_ij = T(6(i-1), 6(j-1)):
  T_11_11 = T(60, 60) on the slab top,
  T_slab  = sqrt(sum_{i=1..36} T_ii^2 / 36)      (slab top, 0-210 km),
  T_wedge = sqrt(sum_{i=10..21} sum_{j=10..i} T_ij^2 / 78)  (wedge corner).
"""
import numpy as np
from scipy.special import erf

from .. import rheology
from ..analytic import cornerflow
from ..meshing import from_gmsh
from .wvk2023 import KinematicSlabModel, YR

KAPPA = 3.0 / (3300.0 * 1250.0)            # 0.72727e-6 m^2/s
PARAMS = dict(
    L=660.0, D=600.0, z2=50.0, ramp_km=2.0,
    Vs_mmyr=50.0, Ts=0.0, Tm=1300.0, age_myr=50.0,
    A_diff=1.32043e9, E_diff=335e3, A_disl=28968.6, E_disl=540e3, n_disl=3.5,
    eta_max=1e26, T_kelvin_offset=273.0,
)
CASES = ('1a', '1b', '1c', '2a', '2b')

# Highest-resolution results of the three codes that agree best (PGC, UM,
# WHOI), van Keken et al. (2008), Tables 2 and 3 (deg C)
# Tables 2 and 3 of the paper, finest resolution of each code (deg C):
# (T_11_11, T_slab, T_wedge).  UM's case 1a T_wedge is printed as 825.89,
# 28 deg C off PGC, WHOI and UM's own case 1b, while the text says these
# codes agree within 0.1 deg C: most likely a typo in the table.
PUBLISHED = {
    '1a': dict(PGC=(388.21, 503.69, 854.34), UM=(388.24, 503.77, 825.89), WHOI=(388.26, 503.75, 854.37)),
    '1b': dict(PGC=(388.21, 503.69, 854.34), UM=(388.22, 503.65, 854.12), WHOI=(389.08, 504.50, 856.08)),
    '1c': dict(PGC=(387.78, 503.10, 852.97), UM=(387.84, 503.13, 852.92), WHOI=(388.73, 504.03, 854.99)),
    '2a': dict(PGC=(580.52, 606.94, 1002.85), UM=(580.66, 607.11, 1003.20), WHOI=(581.30, 607.26, 1003.35)),
    '2b': dict(PGC=(582.65, 604.51, 998.71), UM=(583.36, 605.11, 1000.01), WHOI=(583.11, 604.96, 1000.05)),
}
REG = dict(plate=1, wedge=2, slab=3)


def build_mesh(fm=1.0, p=PARAMS, element='p2p1'):
    """gmsh mesh: element size fm (km) at the corner, coarsening away from
    the slab top and the plate base."""
    import gmsh
    L, D, z2 = p['L'], p['D'], p['z2']
    rz = p['ramp_km'] / np.sqrt(2.0)                  # ramp end, as depth below the corner
    if element == 'q2q1':
        fm = 2 * fm                                    # subdivided once below
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.add('vk2008')
    g = gmsh.model.geo
    P = {}

    def pt(name, x, z):
        P[name] = g.addPoint(x, z, 0.0)

    pt('O', 0, 0); pt('TR', L, 0); pt('BL', 0, D); pt('BR', L, D)
    pt('C', z2, z2); pt('Cr', z2 + rz, z2 + rz); pt('S210', 210.0, 210.0); pt('SD', D, D)
    pt('R2', L, z2)

    def ln(a, b):
        return g.addLine(P[a], P[b])

    s0, s1, s2, s3 = ln('O', 'C'), ln('C', 'Cr'), ln('Cr', 'S210'), ln('S210', 'SD')
    top, r_p, r_w = ln('O', 'TR'), ln('TR', 'R2'), ln('R2', 'BR')
    b_w, b_s, left = ln('BR', 'SD'), ln('SD', 'BL'), ln('BL', 'O')
    pb = ln('C', 'R2')
    S = {}
    S['plate'] = g.addPlaneSurface([g.addCurveLoop([top, r_p, -pb, -s0])])
    S['wedge'] = g.addPlaneSurface([g.addCurveLoop([pb, r_w, b_w, -s3, -s2, -s1])])
    S['slab'] = g.addPlaneSurface([g.addCurveLoop([s0, s1, s2, s3, b_s, left])])
    g.synchronize()
    for name, s in S.items():
        gmsh.model.addPhysicalGroup(2, [s], REG[name])
    B = dict(top=[top], left=[left], bottom_slab=[b_s], bottom_wedge=[b_w], right_plate=[r_p],
             right_wedge=[r_w], slab_plate=[s0], slab_wedge=[s1, s2, s3], plate_base=[pb])
    btag = {}
    for i, (name, lines) in enumerate(B.items()):
        gmsh.model.addPhysicalGroup(1, lines, 100 + i)
        btag[name] = 100 + i
    f = gmsh.model.mesh.field
    f.add('Distance', 1)
    f.setNumbers(1, 'PointsList', [P['C'], P['Cr']])
    f.add('Threshold', 2)
    f.setNumber(2, 'InField', 1)
    f.setNumber(2, 'SizeMin', fm); f.setNumber(2, 'SizeMax', 12 * fm)
    f.setNumber(2, 'DistMin', 5.0); f.setNumber(2, 'DistMax', 250.0)
    f.add('Distance', 3)
    f.setNumbers(3, 'CurvesList', [s0, s1, s2, s3, pb])
    f.setNumber(3, 'Sampling', 600)
    f.add('Threshold', 4)
    f.setNumber(4, 'InField', 3)
    f.setNumber(4, 'SizeMin', 2 * fm); f.setNumber(4, 'SizeMax', 12 * fm)
    f.setNumber(4, 'DistMin', 5.0); f.setNumber(4, 'DistMax', 150.0)
    f.add('Min', 5)
    f.setNumbers(5, 'FieldsList', [2, 4])
    f.setAsBackgroundMesh(5)
    gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
    gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 0)
    if element == 'q2q1':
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


def slab_geotherm(z, p=PARAMS):
    """Half-space cooling profile of the incoming plate (deg C)."""
    zd = 2 * np.sqrt(KAPPA * p['age_myr'] * 1e6 * YR) / 1e3
    return p['Ts'] + (p['Tm'] - p['Ts']) * erf(z / zd)


def grid_points():
    """The paper's evaluation points: (T_11_11 point, slab-top points, wedge points)."""
    slab = np.array([(6.0 * i, 6.0 * i) for i in range(36)])
    wedge = np.array([(6.0 * (i - 1), 6.0 * (j - 1)) for i in range(10, 22) for j in range(10, i + 1)])
    return np.array([[60.0, 60.0]]), slab, wedge


class VanKeken2008(KinematicSlabModel):
    """The van Keken et al. (2008) benchmark (``case`` one of CASES); the other
    arguments are those of deepearth.benchmarks.wvk2023.KinematicSlabModel."""
    KAPPA0 = KAPPA
    H0 = 1e3
    ETA0 = 1e21
    V0_MMYR = KAPPA / 1e3 * YR * 1e3
    WEDGE_REGIONS = ('wedge',)
    SLAB_TOP = ('slab_plate', 'slab_wedge')

    def __init__(self, case='1c', fm=2.0, p=None, **kw):
        if case not in CASES:
            raise ValueError(f'unknown van Keken (2008) case {case!r}; choose one of {CASES}')
        self.vk_case = case
        p = dict(PARAMS, **(p or {}))
        p.setdefault('dc', p['z2'])
        p.setdefault('ramp', p['ramp_km'] / np.sqrt(2.0))
        super().__init__(case=1 if case.startswith('1') else 2, fm=fm, p=p, zio=0.0, **kw)

    def make_mesh(self, fm, element):
        return build_mesh(fm, self.p, element)

    def slab_direction(self):
        return np.array([1.0, 1.0]) / np.sqrt(2.0)

    def flow_law(self):
        if self._law_override is not None:
            return self._law_override
        p = self.p
        if self.vk_case.startswith('1'):
            return rheology.Constant(self.ETA0)
        if self.vk_case == '2a':
            law = rheology.Diffusion(p['A_diff'], p['E_diff'])
        else:
            law = rheology.Dislocation(p['A_disl'], p['E_disl'], p['n_disl'])
        return rheology.Composite(law, rheology.Constant(p['eta_max']))

    def batchelor(self, x):
        """Analytic corner-flow velocity (model units) at points x (n,2)."""
        c = self.p['z2']
        with np.errstate(divide='ignore', invalid='ignore'):        # pressure is singular at the corner
            ux, uz, _ = cornerflow.solution(x[:, 0] - c, x[:, 1] - c, np.pi / 4, U=self.Vs)
        return np.column_stack([ux, uz])

    def _wedge_problem(self, parallel=False, hierarchy=None):
        st = super()._wedge_problem(parallel, hierarchy)
        if self.vk_case in ('1a', '1b'):
            n = self._to_sub(self.tm.boundary_nodes('right_wedge', 'bottom_wedge'), self.wmap, self.mesh.nn)
            u = self.batchelor(self.wedge.x[n])
            st.set_velocity_bc(n, u[:, 0], u[:, 1])
        return st

    def _setup_heat(self):
        from ..heat import HeatProblem
        m, p, tm = self.mesh, self.p, self.tm
        hp = HeatProblem(m, dist=self.dist)
        hp.set_bc(tm.boundary_nodes('top'), p['Ts'])
        n = tm.boundary_nodes('left')
        hp.set_bc(n, slab_geotherm(m.x[n, 1], p))
        n = tm.boundary_nodes('right_plate')
        hp.set_bc(n, p['Ts'] + (p['Tm'] - p['Ts']) * m.x[n, 1] / p['z2'])
        hp.set_bc(tm.boundary_nodes('right_wedge'), p['Tm'])
        self.heat = hp
        nq = m.wdet.shape[1]
        self.k_q = np.ones((m.ne, nq))
        self.rhocp_q = np.ones((m.ne, nq))
        self.H_q = np.zeros((m.ne, nq))

    def run(self, nonlinear_solver='auto', **kw):
        if self.vk_case != '1a':
            return super().run(nonlinear_solver, **kw)
        import time
        t0 = time.time()
        self.solve_slab()
        u_w = self.batchelor(self.wedge.x)
        n = self._to_sub(self.tm.boundary_nodes('slab_wedge'), self.wmap, self.mesh.nn)
        z = self.wedge.x[n, 1]
        ramp = np.clip((z - self.p['dc']) / self.p['ramp'], 0.0, 1.0)
        u_w[n] = self.Vs * ramp[:, None] * self.tdir            # the same ramp as the other cases
        n = self._to_sub(self.tm.boundary_nodes('plate_base'), self.wmap, self.mesh.nn)
        u_w[n] = 0.0
        self.u_wedge, self.p_wedge = u_w, np.zeros(self.wedge.nv)
        self.T = self.solve_heat(u_w)
        self.nl_stats = {}
        self.runtime = time.time() - t0
        return self.diagnostics()

    def diagnostics(self):
        c, slab, wedge = grid_points()
        pts = np.vstack([c, slab, wedge])
        if self.dist is not None:
            T = np.asarray(self.dist.evaluate(self.T, pts))
            nn = self.dist.nn_global
        else:
            T = self.mesh.evaluate(self.T, pts)
            nn = self.mesh.nn
        Ts, Tw = T[1:1 + len(slab)], T[1 + len(slab):]
        return dict(T_11_11=float(T[0]), T_slab=float(np.sqrt(np.mean(Ts ** 2))),
                    T_wedge=float(np.sqrt(np.mean(Tw ** 2))), T_ndof=nn)
