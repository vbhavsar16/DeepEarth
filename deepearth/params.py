"""Input files: the parameter schema, validation and the parameter reference.

A DeepEarth input file is YAML.  Its top level names the model and holds one
section per topic::

    model: kinematic_slab
    mesh:
      element_size: 1.0
    rheology:
      law: dislocation
      ...

``validate`` checks a loaded file against the schema below and returns the
complete configuration with every default filled in.  All problems are
reported together, each with its dotted key and what to change.
``reference_markdown`` renders the schema as the parameter reference
(docs/parameters.md is generated from it, and a test keeps the two in step).

The schema is the single place where a parameter, its default, its units and
its documentation are defined.
"""
import difflib
import math

MODELS = {
    'kinematic_slab': 'Steady 2D subduction zone with a kinematically prescribed slab and a '
                      'dynamic mantle wedge (geometry of Wilson & van Keken 2023). '
                      'Dimensional inputs (km, mm/yr, degrees C, SI material constants).',
    'box': 'Free-slip unit box with a prescribed temperature T = 1 - z + A sin(pi z) cos(k pi x) '
           '(z = height), buoyancy Ra T. Nondimensional. With a constant viscosity the exact solution is '
           'known and the velocity error is reported. For laws without strain-rate dependence the '
           'hydrostatic part Ra (1 - z) is left out of the force (it only shifts the pressure); '
           'strain-rate dependent laws use the coupled solver with the full Ra T.',
    'solcx': 'SolCx: unit box with a sharp viscosity jump (Zhong 1996; Duretz et al. 2011). '
             'Nondimensional. Errors are reported when the analytic solution library is available '
             '(DEEPEARTH_SOLCX_LIB).',
    'solkz': 'SolKz: unit box with a viscosity that grows smoothly, exp(2 B z), by viscosity_contrast from '
             'bottom to top (Revenaugh & Parsons 1987; Duretz et al. 2011), forced by '
             'f_z = sin(2 z) cos(3 pi x) as in ASPECT. Nondimensional. Errors are reported when the analytic '
             'solution library is available (DEEPEARTH_SOLKZ_LIB).',
    'convection': 'Time-dependent Boussinesq convection in a width x 1 box: free slip on every side, '
                  'T = 1 at the bottom, T = 0 at the top, insulated sides, buoyancy Ra T. Nondimensional. '
                  'Time stepping (BDF2, BDF1 or Crank-Nicolson, adaptive step) to an end time or to a '
                  'steady state, with checkpoints and restarts. The Blankenbach et al. (1989) benchmark '
                  'cases are templates (deepearth template blankenbach_1a, ...).',
    'vk2008': 'The van Keken et al. (2008) subduction benchmark (cases 1a-2b): 45 degree slab at 5 cm/yr, '
              '50 km rigid plate, 660 x 600 km. Dimensional. Reports T_11_11, T_slab and T_wedge with '
              'the published values.',
    'subduction_ic': 'Initial state of a dynamic subduction model on a 2D Cartesian section (x by depth, km): '
                     'temperature from plate-cooling or half-space profiles bent into the slab, weak zones '
                     '(plate interface, trailing edge) and mantle layers, on a mesh refined near the trench '
                     'and in the upper mantle. Builds and writes the fields and a check plot; it solves no '
                     'flow equations (the dynamic model will start from the same sections).',
    'convection3d': 'Steady 3D Boussinesq convection in a length_x x length_y x 1 box (Q2-Q1 hexahedra, '
                    'geometric multigrid): T = 1 at the bottom, T = 0 at the top, insulated sides, rigid or '
                    'free-slip top and bottom, free-slip (mirror-symmetric) sides, buoyancy Ra T. '
                    'Nondimensional. Picard iteration with Anderson acceleration to the steady state. The '
                    'Busse et al. (1994) benchmark cases 1a and 2 are templates (deepearth template busse_1a, '
                    'busse_2).',
}
ALL = tuple(MODELS)
SLAB, BOXES, CONV, VK = ('kinematic_slab',), ('box', 'solcx', 'solkz'), ('convection',), ('vk2008',)
SUBIC = ('subduction_ic',)
C3 = ('convection3d',)
NONLIN = ('kinematic_slab', 'box', 'convection', 'vk2008')


class InputError(ValueError):
    """One or more problems in an input file; ``errors`` lists them all."""

    def __init__(self, errors, source='input'):
        self.errors = list(errors)
        self.source = source
        super().__init__(f'{source}: {len(self.errors)} problem(s)\n  ' + '\n  '.join(self.errors))


class P:
    """One parameter: type, default, documentation.

    type: 'float', 'int', 'str', 'bool', 'dict' (free mapping), 'law'
    (a rheology mapping), 'laws' (a list of them).  ``default`` may be a dict
    keyed by model name.  ``allow`` lists extra accepted string values (e.g.
    'auto') for numeric types."""

    def __init__(self, type, default, doc, units=None, choices=None, models=ALL, allow=(),
                 minimum=None, positive=False, optional=False):
        self.type, self.default, self.doc, self.units = type, default, doc, units
        self.choices, self.models, self.allow = choices, models, tuple(allow)
        self.minimum, self.positive, self.optional = minimum, positive, optional

    def default_for(self, model):
        d = self.default
        if isinstance(d, dict) and self.type not in ('dict', 'law'):
            return d.get(model)
        if isinstance(d, dict) and self.type == 'law' and set(d) <= set(ALL):
            return d.get(model)
        return d


# ---------------------------------------------------------------------------
# Rheology: one mapping per flow law.  Material constants are dimensional
# (SI) for kinematic_slab and nondimensional for box/solcx.

LAW_KEYS = {
    'constant': {
        'viscosity': P('float', None, 'Viscosity.', 'Pa s (kinematic_slab), scaled (box)', positive=True),
    },
    'exponential': {
        'viscosity': P('float', 1.0, 'Viscosity eta0 at the reference temperature.',
                       'Pa s (kinematic_slab), scaled (box)', positive=True),
        'gamma': P('float', None, 'Temperature sensitivity: eta = eta0 exp(-gamma (T - T0) + c depth). '
                   'gamma = ln(1e4) with T0 = 1 gives a 1e4 contrast across a box from T = 0 to 1.',
                   '1/K (kinematic_slab), scaled (box)'),
        'reference_temperature': P('float', 0.0, 'T0.', 'K (kinematic_slab), scaled (box)'),
        'depth_coefficient': P('float', 0.0, 'c: depth dependence, depth = 1 - z (model convection only; '
                               'must be 0 elsewhere).', 'scaled'),
    },
    'dislocation': {
        'prefactor': P('float', None, 'A in eta = A exp((E + P V)/(n R T)) edot^((1-n)/n).',
                       'Pa s^(1/n)', positive=True),
        'activation_energy': P('float', None, 'E.', 'J/mol', minimum=0.0),
        'stress_exponent': P('float', None, 'n.', None, positive=True),
        'activation_volume': P('float', 0.0, 'V.', 'm^3/mol', minimum=0.0),
    },
    'diffusion': {
        'prefactor': P('float', None, 'A in eta = A d^m exp((E + P V)/(R T)).', 'Pa s m^-m', positive=True),
        'activation_energy': P('float', None, 'E.', 'J/mol', minimum=0.0),
        'activation_volume': P('float', 0.0, 'V.', 'm^3/mol', minimum=0.0),
        'grain_size_exponent': P('float', 0.0, 'm (used once a grain-size field exists).'),
    },
    'composite': {
        'components': P('laws', None, 'Flow laws acting in parallel: 1/eta = sum 1/eta_i '
                        '(e.g. diffusion + dislocation).'),
    },
    'viscoplastic': {
        'base': P('law', None, 'Viscous law eta_v, limited by the yield stress.'),
        'yield_stress': P('float', None, 'sigma_y. Plastic viscosity eta_p = min_viscosity + sigma_y / (k edot), '
                          'edot the second invariant of the strain rate.', 'Pa (kinematic_slab), scaled (box)',
                          positive=True),
        'min_viscosity': P('float', 0.0, 'eta_min (eta* in Tosi et al. 2015): the plastic viscosity at very '
                           'high strain rates.', 'Pa s (kinematic_slab), scaled (box)', minimum=0.0),
        'combination': P('str', 'harmonic_mean', 'harmonic_mean: eta = 2/(1/eta_v + 1/eta_p) (Tosi et al. '
                         '2015); harmonic: 1/(1/eta_v + 1/eta_p); minimum: min(eta_v, eta_p).',
                         choices=('harmonic_mean', 'harmonic', 'minimum')),
        'strain_rate': P('str', 'second_invariant', 'k in eta_p: second_invariant: k = 2 (yield when the '
                         'second stress invariant reaches sigma_y); norm: k = sqrt(2), i.e. sigma_y / '
                         'sqrt(e_ij e_ij) (Tosi et al. 2015).', choices=('second_invariant', 'norm')),
    },
    'citcom_sdepv': {
        'base': P('law', None, 'Temperature-dependent law eta_T.'),
        'transition_stress': P('float', None, 'sigma_t in CitcomCU\'s stress-dependent viscosity '
                               'eta = 2 eta_T / (1 + (4 eta_T edot / sigma_t)^(1 - 1/n)).',
                               'scaled', positive=True),
        'stress_exponent': P('float', None, 'n.', None, positive=True),
    },
}
LAW_COMMON = {
    'law': P('str', None, 'Flow law.', choices=tuple(LAW_KEYS)),
    'max_viscosity': P('float', None, 'Optional cap, added harmonically: 1/eta = 1/eta_law + 1/max_viscosity '
                       '(as in Wilson & van Keken 2023). Ignored for law: constant.',
                       'Pa s (kinematic_slab), scaled (box)', positive=True, optional=True),
}
STRAIN_RATE_DEPENDENT = ('dislocation', 'citcom_sdepv', 'viscoplastic')


# ---------------------------------------------------------------------------
SCHEMA = {
    'mesh': {
        'element_size': P('float', 1.0, 'Element size at the slab-wedge coupling point; the mesh grades to '
                          '6x coarser away from the slab.', 'km', models=SLAB + VK, positive=True),
        'refinements': P('int', {'kinematic_slab': 0, 'vk2008': 0, 'convection': 'auto'},
                         'Build a coarser mesh (kinematic_slab: at element_size * 2^refinements with gmsh; '
                         'convection: cells / 2^refinements cells), then refine it uniformly this many times '
                         'with DMPlex. Same final mesh size; the nested levels allow geometric multigrid '
                         '(solver.velocity_preconditioner: gmg). convection auto: as many levels as gmg can use '
                         '(coarsest at least 4 cells deep) with gmg, enough for at least 4 coarse cells per '
                         'process on a distributed mesh, else 0.',
                         models=SLAB + VK + CONV, minimum=0, allow=('auto',)),
        'cells': P('int', {'box': 32, 'solcx': 32, 'solkz': 32, 'convection': 32, 'convection3d': 16},
                   'Cells along each side of the unit box (convection, convection3d: across the layer depth; '
                   'round(width * cells) along it).', models=BOXES + CONV + C3, minimum=1),
        'cells_x': P('int', 'auto', 'Cells along x. auto: round(length_x * cells). Multigrid needs cell counts '
                     'that can be halved together (e.g. 16 x 8 x 16).', models=C3, minimum=1, allow=('auto',)),
        'cells_y': P('int', 'auto', 'Cells along y. auto: round(length_y * cells).', models=C3, minimum=1,
                     allow=('auto',)),
        'grading': P('float', 0.0, 'Clusters the rows of cells towards the top and bottom boundary layers: '
                     'z = s - g sin(2 pi s) / (2 pi) for uniform s (0 <= g < 1; 0.5 halves the cell height at '
                     'the boundaries). With refinements > 0 it applies to the coarsest mesh.',
                     models=CONV, minimum=0.0),
        'element': P('str', 'p2p1', 'p2p1: Taylor-Hood triangles (box models: two per square); q2q1: '
                     'Taylor-Hood quadrilaterals (kinematic_slab: gmsh recombines the triangulation into '
                     'an all-quadrilateral mesh).',
                     choices=('p2p1', 'q2q1'), models=BOXES + SLAB + CONV + VK),
        'fine_size': P('float', 5.0, 'Cell size in the refined region (around the trench, above fine_depth).',
                       'km', models=SUBIC, positive=True),
        'coarse_size': P('float', 25.0, 'Largest cell size, far from the refined region.', 'km', models=SUBIC,
                         positive=True),
        'fine_x_min': P('float', 'auto', 'Left end of the refined band in x. auto: 200 km left of the trench.',
                        'km', models=SUBIC, allow=('auto',)),
        'fine_x_max': P('float', 'auto', 'Right end of the refined band in x. auto: 800 km right of the trench.',
                        'km', models=SUBIC, allow=('auto',)),
        'fine_depth': P('float', 400.0, 'Cells are fine_size thick above this depth.', 'km', models=SUBIC,
                        minimum=0.0),
        'trailing_edge_size': P('float', 'auto', 'Cell size across the weak layer at the trailing edge of the '
                                'subducting plate. auto: a fifth of its width.', 'km', models=SUBIC, allow=('auto',),
                                positive=True),
        'grading_rate': P('float', 0.1, 'Outside the refined region the cell size grows by this many km per km '
                          'of distance (up to coarse_size).', models=SUBIC, minimum=0.0),
        'partitioning': P('str', 'auto', 'How the mesh is shared by MPI processes. distributed: a coarse mesh '
                          'is built on process 0, partitioned by DMPlex and refined in parallel, so each '
                          'process stores only its part. replicated: every process stores the '
                          'whole mesh; assembly and solves are still parallel. auto: distributed on more '
                          'than one process, replicated on one.',
                          choices=('auto', 'distributed', 'replicated')),
    },
    'geometry': {
        'upper_crust_base': P('float', 15.0, 'Depth of the upper/lower crust boundary.', 'km', models=SLAB),
        'plate_thickness': P('float', 40.0, 'Thickness of the rigid overriding plate.', 'km', models=SLAB),
        'decoupling_depth': P('float', 80.0, 'The slab and wedge are decoupled above this depth.', 'km',
                              models=SLAB),
        'coupling_ramp': P('float', 2.5, 'Width (in depth) of the linear ramp from decoupled to fully coupled.',
                           'km', models=SLAB, positive=True),
        'inflow_outflow_depth': P('float', 'auto', 'Depth on the wedge-side boundary where inflow turns to '
                                  'outflow (a temperature condition is applied above it). auto: 139 km for a '
                                  'constant-viscosity wedge, 154 km otherwise (the benchmark values).',
                                  'km', models=SLAB, allow=('auto',)),
    },
    'domain': {
        'width': P('float', 5000.0, 'Width of the section (x from 0 to width).', 'km', models=SUBIC, positive=True),
        'depth': P('float', 2500.0, 'Depth of the section.', 'km', models=SUBIC, positive=True),
        'lower_mantle_depth': P('float', 660.0, 'Top of the lower mantle (layer 1 below it, 0 above).', 'km',
                                models=SUBIC, positive=True),
    },
    'slab': {
        'trench_position': P('float', 2000.0, 'x of the trench. The subducting plate lies left of it and '
                             'the slab dips to the right, under the overriding plate.', 'km', models=SUBIC,
                             positive=True),
        'shape': P('str', 'analytic', 'analytic: a circular bend of bending_radius from horizontal to dip, '
                   'then straight, length km along the slab. points: the slab top through the given points.',
                   choices=('analytic', 'points'), models=SUBIC),
        'dip': P('float', 45.0, 'Dip of the straight part of the slab (shape analytic).', 'degrees',
                 models=SUBIC, positive=True),
        'bending_radius': P('float', 250.0, 'Radius of the bend at the trench (0: a kink) (shape analytic).', 'km',
                            models=SUBIC, minimum=0.0),
        'length': P('float', 500.0, 'Length of the slab top, along the slab, from the trench (shape analytic).',
                    'km', models=SUBIC, positive=True),
        'points': P('points', None, 'Slab top for shape points: a list of [distance right of the trench, depth] '
                    'pairs in km, starting with [0, 0], e.g. [[0, 0], [100, 30], [300, 200]]. Straight '
                    'segments join them.', models=SUBIC, optional=True),
        'top_warming': P('float', 0.0, 'Temperature of the slab top rises by this much per km of depth (up to '
                         'the mantle temperature), and the slab profile spans from it to the mantle '
                         'temperature. 0: the slab top stays at the surface temperature.', 'K/km',
                         models=SUBIC, minimum=0.0),
    },
    'plates': {
        'subducting_age': P('float', 55.0, 'Age of the subducting plate at the trench (and of the slab).', 'Myr',
                            models=SUBIC, minimum=0.0),
        'subducting_age_at_left': P('float', 'none', 'Age of the subducting plate at x = 0, varying linearly to '
                                    'subducting_age at the trench. none: the same age everywhere.', 'Myr',
                                    models=SUBIC, minimum=0.0, allow=('none',)),
        'overriding_age': P('float', 30.0, 'Age of the overriding plate.', 'Myr', models=SUBIC, minimum=0.0),
    },
    'weak_zone': {
        'interface': P('bool', True, 'A weak zone along the plate interface, from the surface down to depth.',
                       models=SUBIC),
        'placement': P('str', 'centered', 'centered: the middle line of the interface zone is the slab top. above: the '
                       'zone lies on the slab top, in the overriding plate.', choices=('centered', 'above'),
                       models=SUBIC),
        'thickness': P('float', 25.0, 'Full thickness of the interface weak zone.', 'km', models=SUBIC, positive=True),
        'depth': P('float', 105.0, 'Depth to which the middle line of the interface zone runs. The end is rounded.',
                   'km', models=SUBIC, positive=True),
        'profile': P('str', 'sigma', 'Weak-zone fraction A against the distance r from the middle line of a zone of '
                     'half-width a (at the left wall: its full width). sigma: 1 - x^2 (3 - 2x), x = r / a, 0 beyond '
                     '(Jadamec et al. 2012). gaussian: 1 up to a, then exp(-(r - a)^2 / (2 a^2)) (Alisic et al. 2012). '
                     'plateau: 1 up to a, with an edge smoothed over transition.',
                     choices=('sigma', 'gaussian', 'plateau'), models=SUBIC),
        'transition': P('float', 2.5, 'Width of the smooth (tanh) edge for profile plateau; 0: sharp.', 'km',
                        models=SUBIC, minimum=0.0),
        'trailing_edge': P('bool', True, 'A vertical weak layer through the subducting plate at its trailing '
                           'edge, which frees the plate from the left side of the domain.', models=SUBIC),
        'trailing_edge_position': P('float', 0.0, 'x of the left side of the trailing-edge weak layer. 0: the '
                                    'layer lies against the left wall.', 'km', models=SUBIC, minimum=0.0),
        'trailing_edge_width': P('float', 25.0, 'Width of the trailing-edge weak layer.', 'km', models=SUBIC,
                                 positive=True),
        'trailing_edge_depth': P('float', 'auto', 'Depth of the trailing-edge weak layer. auto: '
                                 'thermal.plate_thickness.', 'km', models=SUBIC, positive=True, allow=('auto',)),
    },
    'kinematics': {
        'slab_speed': P('float', 100.0, 'Convergence speed imposed on the slab.', 'mm/yr', models=SLAB,
                        positive=True),
    },
    'thermal': {
        'surface_temperature': P('float', 0.0, 'Surface temperature.', 'deg C', models=SLAB + SUBIC),
        'mantle_temperature': P('float', {'kinematic_slab': 1350.0, 'subduction_ic': 1400.0},
                                'Mantle temperature (subduction_ic: at the surface, before the adiabat).', 'deg C',
                                models=SLAB + SUBIC),
        'cooling_model': P('str', 'plate', 'Thermal profile of both plates: plate (plate model, base held at the '
                           'mantle temperature at plate_thickness) or half_space.',
                           choices=('plate', 'half_space'), models=SUBIC),
        'plate_thickness': P('float', 125.0, 'Thickness of the plate model.', 'km', models=SUBIC, positive=True),
        'adiabat': P('float', 0.0, 'Adiabatic gradient added to the temperature field. 0 (the default) for '
                     'Boussinesq models, whose temperature is the nonadiabatic one, at most the mantle '
                     'temperature; there the adiabat belongs in the flow law instead, as T + T_ad (Jadamec '
                     '2015 uses 0.3 K/km). A nonzero value is for models that carry the full temperature.',
                     'K/km', models=SUBIC, minimum=0.0),
        'diffusivity': P('float', 1e-6, 'Thermal diffusivity of the cooling profiles.', 'm^2/s', models=SUBIC,
                         positive=True),
        'smoothing': P('float', 0.0, 'Width (standard deviation) of a Gaussian smoothing of the plate and slab '
                       'temperatures (the adiabat is kept exact). 0: none.', 'km', models=SUBIC, minimum=0.0),
        'slab_age': P('float', 100.0, 'Age of the incoming plate (half-space cooling profile at the trench).',
                      'Myr', models=SLAB, positive=True),
        'surface_heat_flow': P('float', 0.065, 'Surface heat flow of the overriding plate (back-arc geotherm).',
                               'W/m^2', models=SLAB),
        'crust_conductivity': P('float', 2.5, 'Thermal conductivity of the crust.', 'W/m/K', models=SLAB,
                                positive=True),
        'mantle_conductivity': P('float', 3.1, 'Thermal conductivity of the mantle and slab.', 'W/m/K',
                                 models=SLAB, positive=True),
        'crust_density': P('float', 2750.0, 'Density of the crust (heat capacity 1250 J/kg/K).', 'kg/m^3',
                           models=SLAB, positive=True),
        'mantle_density': P('float', 3300.0, 'Density of the mantle and slab.', 'kg/m^3', models=SLAB,
                            positive=True),
        'upper_crust_heat_production': P('float', 1.3e-6, 'Radiogenic heat production, upper crust.', 'W/m^3',
                                         models=SLAB, minimum=0.0),
        'lower_crust_heat_production': P('float', 0.27e-6, 'Radiogenic heat production, lower crust.', 'W/m^3',
                                         models=SLAB, minimum=0.0),
    },
    'rheology': {
        '_law': P('law', {'kinematic_slab': {'law': 'constant', 'viscosity': 1e21},
                          'box': {'law': 'constant', 'viscosity': 1.0},
                          'convection': {'law': 'constant', 'viscosity': 1.0}},
                  'Viscosity law of the mantle wedge (kinematic_slab) or of the whole box. Dimensional '
                  'for kinematic_slab (temperature in kelvin), scaled for box and convection (T from 0 '
                  'to 1).', models=NONLIN),
    },
    'box': {
        'rayleigh_number': P('float', 1e4, 'Ra.', models=('box',)),
        'amplitude': P('float', 1.0, 'A, amplitude of the temperature perturbation.', models=('box',)),
        'wavenumber': P('float', 1.0, 'k, horizontal wavenumber of the perturbation.', models=('box',),
                        positive=True),
    },
    'solcx': {
        'viscosity_contrast': P('float', 1e6, 'Viscosity for x > jump_position (1 for x below it).',
                                models=('solcx',), positive=True),
        'jump_position': P('float', 0.5, 'x of the viscosity jump.', models=('solcx',)),
    },
    'solkz': {
        'viscosity_contrast': P('float', 1e6, 'Viscosity at the top over viscosity at the bottom '
                                '(eta = exp(2 B z), B = ln(viscosity_contrast) / 2).',
                                models=('solkz',), positive=True),
    },
    'vk2008': {
        'case': P('str', '1c', '1a: analytic corner flow in the wedge (heat only); 1b: isoviscous Stokes with '
                  'corner-flow velocity on the wedge inflow; 1c: isoviscous, stress-free inflow; 2a: diffusion '
                  'creep; 2b: dislocation creep.', choices=('1a', '1b', '1c', '2a', '2b'), models=VK),
    },
    'convection': {
        'rayleigh_number': P('float', 1e4, 'Ra.', models=CONV, positive=True),
        'width': P('float', 1.0, 'Box width (the depth is 1).', models=CONV, positive=True),
        'initial_temperature': P('str', 'boundary_layers', 'boundary_layers: T = 1 - 5z below z = 0.1, '
                                 '0.5 in between, 5(1 - z) above z = 0.9 (the Blankenbach templates); '
                                 'conductive: T = 1 - z. Plus the perturbation '
                                 'A cos(pi x / width) sin(pi z) (upwelling at x = 0).',
                                 choices=('boundary_layers', 'conductive'), models=CONV),
        'perturbation_amplitude': P('float', 'auto', 'A. auto: 0.1 for boundary_layers, 0.01 for conductive.',
                                    models=CONV, allow=('auto',)),
        'reference': P('str', 'none', 'Compare with published results: blankenbach_1a ... '
                       'blankenbach_2b (relative errors of Nu and Vrms against Blankenbach et al. 1989, '
                       'Table 9); tosi2015_1 ... tosi2015_4 (each diagnostic against the mean, minimum and '
                       'maximum of the ten codes in Tosi et al. 2015, Table 2); tosi2015_5a (the period and '
                       'the extremes of Nu, Vrms, <T> and Phi/Ra over the last 4 cycles of the time series).',
                       choices=('none', 'blankenbach_1a', 'blankenbach_1b', 'blankenbach_1c', 'blankenbach_2a',
                                'blankenbach_2b', 'tosi2015_1', 'tosi2015_2', 'tosi2015_3', 'tosi2015_4',
                                'tosi2015_5a'),
                       models=CONV),
    },
    'convection3d': {
        'rayleigh_number': P('float', 3e4, 'Ra.', models=C3, positive=True),
        'length_x': P('float', 1.0, 'Box length along x (the depth is 1).', models=C3, positive=True),
        'length_y': P('float', 1.0, 'Box length along y.', models=C3, positive=True),
        'viscosity_contrast': P('float', 1.0, 'r = eta(T=0) / eta(T=1) for the temperature-dependent law of '
                                'Busse et al. (1994) case 2, eta = exp[Q/(T + G) - Q/(0.5 + G)], '
                                'Q = 225/ln r - 0.25 ln r, G = 15/ln r - 0.5 (eta = 1 at T = 0.5). '
                                '1: constant viscosity.', models=C3, positive=True),
        'top_bottom': P('str', 'rigid', 'Velocity condition at the top and bottom: rigid (no slip, as in Busse '
                        'et al. 1994) or free_slip. The sides are always free slip.',
                        choices=('rigid', 'free_slip'), models=C3),
        'perturbation_amplitude': P('float', 0.05, 'A in the initial T = 1 - z + A (cos(pi x / length_x) + '
                                    'cos(pi y / length_y)) sin(pi z): an upwelling at (0, 0).', models=C3),
        'perturbation': P('str', 'xy', 'xy: the perturbation above (Busse et al. 1994); x: only the cos(pi x / '
                          'length_x) term, which grows into rolls along y (two-dimensional convection in a 3D '
                          'box, as in the 3D Blankenbach case of the GAUZZ paper).', choices=('xy', 'x'),
                          models=C3),
        'perturbation_y_weight': P('float', 1.0, 'Factor on the cos(pi y / length_y) term of the xy '
                                   'perturbation. Busse case 1a has a second steady state, with a downwelling '
                                   'at (0, length_y), which 2 reaches; 1 gives the standard one.', models=C3),
        'tolerance': P('float', 1e-6, 'Stop when the largest change of T in a Picard iteration is below this.',
                       models=C3, positive=True),
        'max_iterations': P('int', 200, 'Most Picard iterations.', models=C3, minimum=1),
        'anderson_depth': P('int', 5, 'Previous iterates used by Anderson acceleration (0: plain Picard with '
                            'relaxation).', models=C3, minimum=0),
        'relaxation': P('float', 0.6, 'Mixing (damping) factor of the Anderson / Picard update.', models=C3,
                        positive=True),
        'reference': P('str', 'none', 'Compare with published results: busse_1a, busse_2 (Busse et al. 1994 '
                       'standard values of Nu, Vrms, w, T and the surface heat flux Q at the corners, with '
                       'their uncertainties, as tabulated by Kameyama et al. 2005); blankenbach_1a (Nu and '
                       'Vrms of Blankenbach et al. 1989 case 1a, for rolls in a box with free slip everywhere).',
                       choices=('none', 'busse_1a', 'busse_2', 'blankenbach_1a'), models=C3),
    },
    'time': {
        'scheme': P('str', 'bdf2', 'Time discretisation of the energy equation: bdf2 (second order, '
                    'variable step), bdf1 (backward Euler) or cn (Crank-Nicolson). The flow is solved '
                    'together with the temperature (fully implicit).', choices=('bdf2', 'bdf1', 'cn'),
                    models=CONV),
        'end_time': P('float', 'none', 'Stop at this time. none: no limit.', models=CONV, allow=('none',),
                      positive=True),
        'max_steps': P('int', 100000, 'Stop after this many steps.', models=CONV, minimum=1),
        'steady_tolerance': P('float', 1e-6, 'Stop when max |dT/dt| < steady_tolerance (a steady state). '
                              '0: never.', models=CONV, minimum=0.0),
        'error_tolerance': P('float', 1e-3, 'Adaptive step: the local error of T (the change from its '
                             'linear extrapolation in time, max norm) is kept near this value; steps with '
                             'twice the error are repeated. 0: no error control (cfl, growth and max_step '
                             'only).', models=CONV, minimum=0.0),
        'cfl': P('float', 'none', 'Courant number: dt <= cfl min(h / |u|). none: no CFL limit (implicit '
                 'schemes are stable; the error control sets the step).', models=CONV, allow=('none',),
                 positive=True),
        'initial_step': P('float', 1e-5, 'First time step.', models=CONV, positive=True),
        'max_step': P('float', 'none', 'Largest time step. none: no limit.', models=CONV, allow=('none',),
                      positive=True),
        'growth': P('float', 2.0, 'Largest growth of the step from one step to the next.', models=CONV,
                    minimum=1.0),
    },
    'checkpoint': {
        'every': P('int', 0, 'Write a checkpoint every this many steps (0: only at the end and on '
                   'wall_minutes).', models=CONV, minimum=0),
        'wall_minutes': P('float', 0.0, 'Also write a checkpoint when this much wall-clock time has passed '
                          'since the last one (for queue limits). 0: off.', models=CONV, minimum=0.0),
        'keep': P('int', 2, 'Checkpoints kept (older ones are deleted). 0: keep all.', models=CONV, minimum=0),
        'restart': P('str', 'none', 'none: start from the initial temperature; latest: continue from the '
                     'newest checkpoint of this run (output.directory/checkpoints/<name>), or start '
                     'fresh if there is none; or the path of a checkpoint index (.json). A restart may '
                     'use any number of processes.', models=CONV),
    },
    'solver': {
        'stokes': P('str', 'auto', 'Linear solver for Stokes solves. auto: direct (MUMPS) up to 200k unknowns '
                    'per process (30k with a multigrid hierarchy on a regular mesh), '
                    'iterative above, falling back to direct.',
                    choices=('auto', 'direct', 'iterative')),
        'coupled': P('str', 'auto', 'Linear solver inside the coupled nonlinear (velocity, pressure, '
                     'temperature) solve. auto: block-direct below 200k Stokes unknowns, else block-iterative.',
                     choices=('auto', 'direct', 'block-direct', 'block-iterative', 'iterative'),
                     models=NONLIN),
        'krylov': P('str', 'fgmres', 'Outer Krylov method of the iterative Stokes solver (any PETSc KSP type).'),
        'velocity_preconditioner': P('str', 'auto', 'Velocity block: hypre (BoomerAMG), gmg (geometric '
                                     'multigrid), gamg, lu or any PETSc PC type. auto: gmg when a mesh '
                                     'hierarchy exists, else hypre (gamg on GPUs).'),
        'schur_preconditioner': P('str', 'auto', 'Schur complement (viscosity-scaled pressure mass matrix): '
                                  'hypre, jacobi, lu or any PC type. auto: hypre (jacobi on GPUs).'),
        'linear_rtol': P('float', 'auto', 'Relative tolerance of the iterative Stokes solver. auto: 1e-8.',
                         allow=('auto',), positive=True),
        'nonlinear': P('str', 'auto', 'Nonlinear method. auto: Newton, falling back to Picard-then-Newton if '
                       'Newton stalls (kinematic_slab, vk2008: then to under-relaxed segregated Picard followed by '
                       'Newton). picard-split: the segregated Stokes/heat Picard loop (kinematic_slab, vk2008).',
                       choices=('auto', 'newton', 'picard-newton', 'picard', 'picard-split'),
                       models=NONLIN),
        'picard_relaxation': P('float', 1.0, 'picard-split: under-relaxation a of the viscosity, '
                               'eta = eta_new^a eta_previous^(1-a); 1 = none. Smaller values damp the '
                               'oscillation of Picard on coarse meshes.', models=SLAB + VK, positive=True),
        'nonlinear_rtol': P('float', {'kinematic_slab': 1e-8, 'vk2008': 1e-8, 'box': 1e-8, 'convection': 1e-6},
                            'Relative residual reduction that ends the nonlinear solve (convection: of each '
                            'time step, relative to the residual of the previous state in the new step).',
                            models=NONLIN, positive=True),
        'nonlinear_max_it': P('int', 100, 'Maximum nonlinear iterations (per time step).', models=NONLIN,
                              minimum=1),
        'switch_rtol': P('float', 1e-3, 'picard-newton: switch from Picard to Newton once |F| < switch_rtol '
                         '|F0|.', models=NONLIN, positive=True),
        'device': P('str', 'cpu', 'Where the linear algebra runs. cuda/hip/kokkos need a PETSc built for that '
                    'device (e.g. conda-forge petsc=*=cuda*). Used by the Stokes and the coupled nonlinear solvers.',
                    choices=('cpu', 'cuda', 'hip', 'kokkos'), models=BOXES + SLAB + CONV + VK),
        'assembly': P('str', 'auto', 'Where the element matrices are formed. auto: on the GPU for the linear '
                      'Stokes boxes when device is cuda or hip and the GPU kernels compile (nvcc/hipcc), else '
                      'on the CPU; host: always on the CPU; device: on the GPU or stop with an error. The '
                      'coupled nonlinear solver assembles on the CPU.', choices=('auto', 'host', 'device'),
                      models=BOXES + SLAB + CONV + VK),
        'petsc_options': P('dict', {}, 'Extra PETSc options, as a mapping without the leading dash '
                           '(e.g. {stokes_ksp_monitor: true}). Command-line PETSc options also work and '
                           'take precedence.'),
    },
    'output': {
        'directory': P('str', 'output', 'Directory for all output files (created if missing).'),
        'format': P('str', 'xdmf', 'Field output: xdmf (XDMF + HDF5, needs h5py), vtu (VTK XML, no extra '
                    'dependency) or none. Diagnostics (JSON) and the resolved input are always written.',
                    choices=('xdmf', 'vtu', 'none')),
        'snapshot_every': P('int', 0, 'Also write the fields every this many time steps, with a time-series '
                            'index (<name>_series.xdmf, or .pvd for vtu) that ParaView opens as one '
                            'animation. 0: final state only.', models=CONV, minimum=0),
        'plot': P('bool', True, 'Also write a check plot, <name>_initial_condition.png.', models=SUBIC),
    },
}
SECTION_DOC = {
    'mesh': 'Mesh resolution and element type.',
    'geometry': 'Subduction-zone geometry. The slab is straight with dip atan(1/2) in a 400 km x 200 km '
                'domain (Wilson & van Keken 2023); general slab geometries come with the '
                'initial-condition builder.',
    'domain': 'Size of the section and the mantle layers (model subduction_ic).',
    'slab': 'Trench position and slab shape (model subduction_ic). The top surface of the subducting plate is '
            'one curve, flat up to the trench and then the slab top; the subducting plate\'s thermal profile '
            'follows it.',
    'plates': 'Plate ages (model subduction_ic).',
    'weak_zone': 'Weak zones, written as a fraction A from 1 inside to 0 outside (model subduction_ic). A '
                 'dynamic model turns A into a viscosity, e.g. eta = eta0 10^((1 - A) log10(eta_eff / eta0)).',
    'kinematics': 'Prescribed plate motion.',
    'thermal': 'Thermal boundary conditions and material properties.',
    'rheology': 'Viscosity law: a mapping with key law and that law\'s parameters (see Rheology laws).',
    'box': 'Free-slip box problem.',
    'solcx': 'SolCx problem.',
    'solkz': 'SolKz problem.',
    'vk2008': 'van Keken et al. (2008) benchmark case (model vk2008).',
    'convection': 'Thermal convection problem (model convection).',
    'convection3d': 'Steady 3D convection problem (model convection3d).',
    'time': 'Time stepping (model convection).',
    'checkpoint': 'Checkpoints and restarts (model convection). Files go to output.directory/checkpoints: '
                  'one .npz per process and a .json index written last, so an index always names a '
                  'complete checkpoint.',
    'solver': 'Linear and nonlinear solvers. Every choice can be overridden by PETSc options '
              '(prefixes stokes_, coupled_, slab_).',
    'output': 'Output files.',
}
TOP = {
    'model': P('str', None, 'Which model to run.', choices=tuple(MODELS)),
    'name': P('str', None, 'Run name, used for output file names. Default: the input file name, or the model.',
              optional=True),
}


# ---------------------------------------------------------------------------
def _suggest(key, options):
    m = difflib.get_close_matches(key, list(options), n=1, cutoff=0.6)
    return f"; did you mean '{m[0]}'?" if m else ''


def _coerce(p, v, where, errs, model):
    """Check and convert one value; append messages to errs."""
    if v is None and p.optional:
        return None
    if isinstance(v, str) and v in p.allow:
        return v
    t = p.type
    try:
        if t == 'float':
            if isinstance(v, bool):
                raise TypeError
            if isinstance(v, str):
                v = float(v)          # YAML 1.1 reads 1e21 as a string
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                raise TypeError
            v = float(v)
        elif t == 'int':
            if isinstance(v, bool) or not (isinstance(v, int) or (isinstance(v, float) and v.is_integer())):
                raise TypeError
            v = int(v)
        elif t == 'bool':
            if not isinstance(v, bool):
                raise TypeError
        elif t == 'str':
            if not isinstance(v, str):
                raise TypeError
        elif t == 'dict':
            if not isinstance(v, dict):
                raise TypeError
        elif t == 'points':
            if (not isinstance(v, list) or len(v) < 2
                    or not all(isinstance(q, list) and len(q) == 2 for q in v)):
                errs.append(f'{where}: expected a list of at least two [a, b] pairs')
                return None
            v = [[float(a), float(b)] for a, b in v]
        elif t == 'law':
            return _law(v, where, errs, model)
        elif t == 'laws':
            if not isinstance(v, list) or not v:
                errs.append(f'{where}: expected a non-empty list of flow laws')
                return None
            return [_law(x, f'{where}[{i}]', errs, model) for i, x in enumerate(v)]
    except (TypeError, ValueError):
        kind = {'float': 'a number', 'int': 'an integer', 'bool': 'true or false', 'str': 'a string',
                'dict': 'a mapping', 'points': 'a list of [a, b] number pairs'}[t]
        extra = f" or {', '.join(repr(a) for a in p.allow)}" if p.allow else ''
        errs.append(f'{where}: expected {kind}{extra}, got {v!r}')
        return None
    if p.choices is not None and v not in p.choices:
        errs.append(f"{where}: {v!r} is not one of {', '.join(p.choices)}{_suggest(str(v), p.choices)}")
    if t in ('float', 'int'):
        if p.positive and v <= 0:
            errs.append(f'{where}: must be > 0, got {v}')
        if p.minimum is not None and v < p.minimum:
            errs.append(f'{where}: must be >= {p.minimum}, got {v}')
    return v


def _law(v, where, errs, model):
    if not isinstance(v, dict):
        errs.append(f'{where}: expected a mapping with key law (one of {", ".join(LAW_KEYS)})')
        return None
    law = v.get('law')
    if law is None:
        errs.append(f'{where}.law: missing (one of {", ".join(LAW_KEYS)})')
        return None
    if law not in LAW_KEYS:
        errs.append(f"{where}.law: {law!r} is not one of {', '.join(LAW_KEYS)}{_suggest(str(law), LAW_KEYS)}")
        return None
    keys = dict(LAW_COMMON, **LAW_KEYS[law])
    out, suggested = {}, set()
    for k in v:
        if k not in keys:
            errs.append(f"{where}.{k}: not a parameter of law {law}{_suggest(k, keys)}")
            suggested.update(difflib.get_close_matches(k, list(keys), n=1, cutoff=0.6))
    for k, p in keys.items():
        if k in v:
            out[k] = _coerce(p, v[k], f'{where}.{k}', errs, model)
        elif p.default is None and not p.optional:
            if k not in suggested:            # a misspelling of it is already reported
                errs.append(f'{where}.{k}: required for law {law} ({p.doc})')
        else:
            out[k] = p.default
    return out


def validate(cfg, source='input'):
    """Check a loaded input file; return the full configuration (defaults
    filled in) or raise InputError listing every problem."""
    errs = []
    if not isinstance(cfg, dict):
        raise InputError(['the file must be a YAML mapping (key: value lines)'], source)
    model = cfg.get('model')
    if model is None:
        raise InputError([f"model: missing; choose one of {', '.join(MODELS)}"], source)
    if model not in MODELS:
        raise InputError([f"model: {model!r} is not one of {', '.join(MODELS)}{_suggest(str(model), MODELS)}"],
                         source)
    out = {'model': model, 'name': cfg.get('name')}
    if out['name'] is not None and not isinstance(out['name'], str):
        errs.append(f"name: expected a string, got {out['name']!r}")
    for sec in cfg:
        if sec in TOP:
            continue
        if sec not in SCHEMA:
            errs.append(f"{sec}: unknown section{_suggest(sec, list(SCHEMA) + list(TOP))}")
            continue
        used = any(model in p.models for p in SCHEMA[sec].values())
        if not used:
            errs.append(f"{sec}: section not used by model {model}")
    for sec, params in SCHEMA.items():
        if not any(model in p.models for p in params.values()):
            continue
        given = cfg.get(sec)
        if sec == 'rheology':
            p = params['_law']
            out[sec] = _coerce(p, given, sec, errs, model) if given is not None else p.default_for(model)
            continue
        if given is None:
            given = {}
        if not isinstance(given, dict):
            errs.append(f'{sec}: expected a mapping of parameters')
            continue
        out[sec] = {}
        for k, v in given.items():
            if k not in params:
                errs.append(f"{sec}.{k}: unknown parameter{_suggest(k, params)}")
            elif model not in params[k].models:
                errs.append(f"{sec}.{k}: not used by model {model} (only {', '.join(params[k].models)})")
            else:
                out[sec][k] = _coerce(params[k], v, f'{sec}.{k}', errs, model)
        for k, p in params.items():
            if model in p.models and k not in out[sec]:
                out[sec][k] = p.default_for(model)
    if not errs:
        _check_model(out, errs)
    if errs:
        raise InputError(errs, source)
    return out


def _check_model(c, errs):
    """Cross-parameter checks."""
    m = c['model']
    if m == 'kinematic_slab':
        g = c['geometry']
        z1, z2, dc, r = g['upper_crust_base'], g['plate_thickness'], g['decoupling_depth'], g['coupling_ramp']
        if not 0 < z1 < z2 < 70.0 < dc < dc + r < 100.0:
            errs.append('geometry: need 0 < upper_crust_base < plate_thickness < 70 km < decoupling_depth '
                        '< decoupling_depth + coupling_ramp < 100 km (fixed internal mesh points at 70, 100 '
                        f'and 120 km); got {z1}, {z2}, {dc}, {dc + r}')
        zio = g['inflow_outflow_depth']
        if zio != 'auto' and not z2 < zio < 200.0:
            errs.append(f'geometry.inflow_outflow_depth: must lie between plate_thickness and 200 km, got {zio}')
    if m == 'subduction_ic':
        _check_subduction_ic(c, errs)
    if m == 'convection3d':
        vp = c['solver']['velocity_preconditioner']
        if c['solver']['stokes'] != 'direct' and vp not in ('auto', 'gmg', 'hypre', 'gamg', 'lu', 'ilu', 'jacobi'):
            errs.append(f'solver.velocity_preconditioner: {vp!r} is not available for convection3d '
                        '(auto/gmg, hypre, gamg, lu, ilu, jacobi)')
    if m in ('box', 'convection') and c['solver']['nonlinear'] == 'picard-split':
        errs.append('solver.nonlinear: picard-split is only available for kinematic_slab')
    if m != 'convection' and c.get('rheology') and _uses_depth(c['rheology']):
        errs.append('rheology: depth_coefficient is only available for model convection')
    if m == 'convection':
        if c['mesh']['grading'] >= 1.0:
            errs.append(f"mesh.grading: must be < 1 (the map z(s) must increase), got {c['mesh']['grading']}")
        r = c['mesh']['refinements']
        if r != 'auto' and r > 0 and c['mesh']['cells'] % 2 ** r:
            errs.append(f"mesh.refinements: mesh.cells ({c['mesh']['cells']}) must be divisible by "
                        f"2^refinements ({2 ** r})")


def _check_subduction_ic(c, errs):
    dom, sl, m, wz = c['domain'], c['slab'], c['mesh'], c['weak_zone']
    W, D = dom['width'], dom['depth']
    if not 0 < sl['trench_position'] < W:
        errs.append(f"slab.trench_position: must lie inside the domain (0 < x < {W:g} km), got "
                    f"{sl['trench_position']:g}")
    if sl['shape'] == 'points':
        pts = sl['points']
        if pts is None:
            errs.append('slab.points: required for slab.shape points')
        else:
            if pts[0] != [0.0, 0.0]:
                errs.append(f'slab.points: must start at the trench, [0, 0]; got {pts[0]}')
            if any(b[1] < a[1] for a, b in zip(pts, pts[1:])):
                errs.append('slab.points: the depth must not decrease along the slab')
    elif sl['dip'] >= 90:
        errs.append(f"slab.dip: must be < 90 degrees, got {sl['dip']:g}")
    if m['fine_size'] > m['coarse_size']:
        errs.append(f"mesh.fine_size ({m['fine_size']:g}) must not exceed mesh.coarse_size ({m['coarse_size']:g})")
    if min(W, D) / m['fine_size'] > 20000:
        errs.append('mesh.fine_size: too small for the domain (more than 20000 cells along a side)')
    if wz['trailing_edge'] and wz['trailing_edge_position'] + wz['trailing_edge_width'] >= sl['trench_position']:
        errs.append('weak_zone.trailing_edge_position: the trailing-edge weak layer must lie left of the trench')


def _uses_depth(law):
    if law is None:
        return False
    if law.get('depth_coefficient'):
        return True
    return any(_uses_depth(x) for x in law.get('components') or []) or _uses_depth(law.get('base'))


def strain_rate_dependent(law):
    """True if the viscosity depends on the strain rate (a nonlinear Stokes problem)."""
    if law['law'] in STRAIN_RATE_DEPENDENT:
        return True
    if law['law'] == 'composite':
        return any(strain_rate_dependent(x) for x in law['components'])
    return False


def apply_overrides(cfg, overrides):
    """Apply ``section.key=value`` strings (values parsed as YAML) to a raw config."""
    import yaml
    for s in overrides:
        if '=' not in s:
            raise InputError([f'override {s!r}: expected section.key=value'], 'command line')
        key, val = s.split('=', 1)
        parts = key.strip().split('.')
        d = cfg
        for p in parts[:-1]:
            if not isinstance(d.get(p), dict):
                d[p] = {}
            d = d[p]
        d[parts[-1]] = yaml.safe_load(val)
    return cfg


def load(path, overrides=()):
    """Read and validate an input file."""
    import yaml
    with open(path) as f:
        try:
            raw = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise InputError([f'not valid YAML: {e}'], path)
    raw = {} if raw is None else raw
    apply_overrides(raw, overrides)
    cfg = validate(raw, path)
    if cfg['name'] is None:
        import os
        cfg['name'] = os.path.splitext(os.path.basename(path))[0]
    return cfg


# ---------------------------------------------------------------------------
def _fmt_default(p):
    d = p.default
    if isinstance(d, dict) and set(d) <= set(ALL) and d:
        return '; '.join(f'{m}: {_fmt_value(v)}' for m, v in d.items())
    if d is None:
        return '(none)' if p.optional else 'required'
    return _fmt_value(d)


def _fmt_value(v):
    if isinstance(v, dict):
        return '{' + ', '.join(f'{k}: {_fmt_value(x)}' for k, x in v.items()) + '}'
    if isinstance(v, float):
        return f'{v:g}'
    return str(v)


def _table(params, models_column=True):
    head = ['Parameter', 'Default', 'Units'] + (['Models'] if models_column else []) + ['Description']
    rows = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for k, p in params.items():
        doc = p.doc + (f" Choices: {', '.join(p.choices)}." if p.choices else '')
        cells = [f'`{k}`', _fmt_default(p), p.units or '']
        if models_column:
            cells.append('all' if tuple(p.models) == ALL else ', '.join(p.models))
        rows.append('| ' + ' | '.join(cells + [doc]) + ' |')
    return '\n'.join(rows)


def reference_markdown():
    """The parameter reference (docs/parameters.md)."""
    out = ['# DeepEarth input-file parameters', '',
           '<!-- Generated by `deepearth params --markdown` from deepearth/params.py. Do not edit by hand. -->', '',
           'An input file is YAML. `model` picks the model; every other top-level key is a section. '
           'Unknown keys, wrong types and values out of range are errors, all reported at once. '
           'Any parameter can be changed from the command line with `-s section.key=value`.', '',
           '## Models', '']
    for m, d in MODELS.items():
        out.append(f'- `{m}`: {d}')
    out += ['', '## Top level', '', _table(TOP), '']
    for sec, params in SCHEMA.items():
        out += [f'## `{sec}`', '', SECTION_DOC[sec], '']
        if sec == 'rheology':
            p = params['_law']
            out += [p.doc, '', 'Defaults: ' + _fmt_default(p) + '.', '']
            continue
        out += [_table(params), '']
    out += ['## Rheology laws', '',
            'Every law also takes the keys below; then its own parameters follow. '
            'Laws nest: `composite` holds a list of laws, `citcom_sdepv` and `viscoplastic` wrap a `base` law.', '',
            _table(LAW_COMMON, False), '']
    for law, keys in LAW_KEYS.items():
        out += [f'### `law: {law}`', '', _table(keys, False), '']
    return '\n'.join(out) + '\n'
