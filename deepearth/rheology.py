"""Viscosity laws.  All functions return dimensional viscosity in Pa s.

Composite (diffusion + dislocation + cap) rheologies are combined
harmonically, the usual way of putting deformation mechanisms in parallel::

    1/eta = 1/eta_diff + 1/eta_disl + 1/eta_max

Grain-size dependence enters diffusion creep through d^m (to be used once a
grain-size evolution equation is added).
"""
import numpy as np

R_GAS = 8.3145  # J/(mol K)


def dislocation(T_K, edot, A, E, n, V=0.0, P=0.0):
    """eta = A exp((E + P V)/(n R T)) edot^((1-n)/n),  A in Pa s^(1/n)."""
    edot = np.maximum(edot, 1e-40)
    T_K = np.maximum(T_K, 1.0)
    # evaluated in log space and clipped so that cold or unconverged
    # iterates give a huge (later capped) viscosity instead of inf/nan
    lg = np.log(A) + (E + P * V) / (n * R_GAS * T_K) + (1.0 - n) / n * np.log(edot)
    return np.exp(np.minimum(lg, 690.0))


def diffusion(T_K, A, E, V=0.0, P=0.0, d=None, m=0.0):
    """eta = A d^m exp((E + P V)/(R T)),  A in Pa s m^-m (strain-rate independent)."""
    g = 1.0 if d is None else d ** m
    T_K = np.maximum(T_K, 1.0)
    return A * g * np.exp(np.minimum((E + P * V) / (R_GAS * T_K), 690.0))


def harmonic(*etas):
    return 1.0 / sum(1.0 / e for e in etas)


# ---------------------------------------------------------------------------
# Flow laws as objects that also return the logarithmic derivatives needed
# by Newton's method.  Every law returns
#     eta,  s_e = d ln(eta) / d ln(edot),  s_T = d ln(eta) / dT  [1/K]
# Logarithmic derivatives are dimensionless in edot, so the same numbers work
# with dimensional or scaled strain rates.  Newtonian (linear) laws have
# s_e = 0 and are handled by exactly the same code path.

class FlowLaw:
    def __call__(self, T_K, edot, P=0.0, d=None, depth=0.0):
        raise NotImplementedError


class Constant(FlowLaw):
    """Constant viscosity (also used as an upper cap inside a Composite)."""

    def __init__(self, eta):
        self.eta = eta

    def __call__(self, T_K, edot, P=0.0, d=None, depth=0.0):
        e = np.full(np.shape(T_K), self.eta, float)
        z = np.zeros_like(e)
        return e, z, z


class Dislocation(FlowLaw):
    """Power-law creep: eta = A exp((E + P V)/(n R T)) edot^((1-n)/n)."""

    def __init__(self, A, E, n, V=0.0):
        self.A, self.E, self.n, self.V = A, E, n, V

    def __call__(self, T_K, edot, P=0.0, d=None, depth=0.0):
        n = self.n
        eta = dislocation(T_K, edot, self.A, self.E, n, self.V, P)
        s_e = np.full_like(eta, (1.0 - n) / n)
        s_T = -(self.E + P * self.V) / (n * R_GAS * T_K ** 2) * np.ones_like(eta)
        return eta, s_e, s_T


class Diffusion(FlowLaw):
    """Newtonian diffusion creep, optionally grain-size dependent (d^m)."""

    def __init__(self, A, E, V=0.0, m=0.0):
        self.A, self.E, self.V, self.m = A, E, V, m

    def __call__(self, T_K, edot, P=0.0, d=None, depth=0.0):
        eta = diffusion(T_K, self.A, self.E, self.V, P, d, self.m) * np.ones(np.shape(edot))
        s_T = -(self.E + P * self.V) / (R_GAS * T_K ** 2) * np.ones_like(eta)
        return eta, np.zeros_like(eta), s_T


class Composite(FlowLaw):
    """Mechanisms in parallel: 1/eta = sum 1/eta_i.

    d ln eta / dx = sum (eta/eta_i) d ln eta_i / dx."""

    def __init__(self, *laws):
        self.laws = laws

    def __call__(self, T_K, edot, P=0.0, d=None, depth=0.0):
        parts = [law(T_K, edot, P, d, depth) for law in self.laws]
        eta = 1.0 / sum(1.0 / e for e, _, _ in parts)
        s_e = sum(eta / e * se for e, se, _ in parts)
        s_T = sum(eta / e * sT for e, _, sT in parts)
        return eta, s_e, s_T


class CitcomSDEPV(FlowLaw):
    """CitcomCU's stress-dependent viscosity (visc_from_S), for comparisons:

        eta = 2 eta_T / (1 + (4 eta_T edot_II / sigma_t)^(1 - 1/n))

    with eta_T from ``base`` (e.g. Constant or a temperature law) and
    edot_II = sqrt(eps:eps/2) in model units."""

    def __init__(self, base, sigma_t, n):
        self.base, self.sigma_t, self.n = base, sigma_t, n

    def __call__(self, T_K, edot, P=0.0, d=None, depth=0.0):
        eT, seT, sTT = self.base(T_K, edot, P, d, depth)
        a = 1.0 - 1.0 / self.n
        X = (4.0 * eT * np.maximum(edot, 1e-300) / self.sigma_t) ** a
        eta = 2.0 * eT / (1.0 + X)
        f = a * X / (1.0 + X)                    # d ln(1+X) / d ln(eta_T) = d ln(1+X)/d ln(edot)
        s_e = seT * (1.0 - f) - f
        s_T = sTT * (1.0 - f)
        return eta, s_e, s_T


class Exponential(FlowLaw):
    """Frank-Kamenetskii (linearised Arrhenius) law, mostly for scaled models:

        eta = eta0 exp(-gamma (T - T0) + c depth),

    e.g. eta = exp(ln(1e4) (1 - T)) for gamma = ln 1e4, T0 = 1, c = 0, or
    Blankenbach et al. (1989) case 2b with gamma = ln 16384, c = ln 64.  T is
    the temperature the law is called with (kelvin in dimensional models);
    depth is passed by models that know it (scaled: 1 - z)."""

    def __init__(self, eta0, gamma, T0=0.0, depth_coefficient=0.0):
        self.eta0, self.gamma, self.T0, self.c = eta0, gamma, T0, depth_coefficient

    def __call__(self, T_K, edot, P=0.0, d=None, depth=0.0):
        lg = np.log(self.eta0) - self.gamma * (np.asarray(T_K, float) - self.T0)
        if self.c:
            lg = lg + self.c * np.asarray(depth, float)
        eta = np.exp(np.clip(lg, -690.0, 690.0)) * np.ones(np.shape(edot))
        return eta, np.zeros_like(eta), np.full_like(eta, -self.gamma)


class Viscoplastic(FlowLaw):
    """A viscous law limited by a yield stress (pseudo-plasticity).

    The plastic viscosity is eta_p = eta_min + yield_stress / (k edot), with
    edot the second invariant of the strain rate and::

        k = 2        (strain_rate='second_invariant': sigma_II = yield_stress at yield)
        k = sqrt(2)  (strain_rate='norm': yield_stress / sqrt(e_ij e_ij), as in
                      Tosi et al. 2015, eq. 8)

    and the two are combined as::

        'harmonic_mean': eta = 2 / (1/eta_v + 1/eta_p)   (Tosi et al. 2015, eq. 6)
        'harmonic':      eta = 1 / (1/eta_v + 1/eta_p)
        'minimum':       eta = min(eta_v, eta_p)."""

    COMBINATIONS = ('harmonic_mean', 'harmonic', 'minimum')
    STRAIN_RATES = {'second_invariant': 2.0, 'norm': np.sqrt(2.0)}

    def __init__(self, base, yield_stress, min_viscosity=0.0, combination='harmonic_mean',
                 strain_rate='second_invariant'):
        if combination not in self.COMBINATIONS:
            raise ValueError(f'combination must be one of {self.COMBINATIONS}')
        if strain_rate not in self.STRAIN_RATES:
            raise ValueError(f'strain_rate must be one of {tuple(self.STRAIN_RATES)}')
        self.base, self.sy, self.eta_min = base, yield_stress, min_viscosity
        self.combination, self.k = combination, self.STRAIN_RATES[strain_rate]

    def __call__(self, T_K, edot, P=0.0, d=None, depth=0.0):
        eb, seb, sTb = self.base(T_K, edot, P=P, d=d, depth=depth)
        e = np.maximum(edot, 1e-300)
        eta_p = self.eta_min + self.sy / (self.k * e)
        dp = -(eta_p - self.eta_min)                 # d eta_p / d ln edot
        if self.combination == 'minimum':
            v = eb <= eta_p
            return (np.where(v, eb, eta_p), np.where(v, seb, dp / eta_p),
                    np.where(v, sTb, 0.0) * np.ones_like(eb))
        f = 2.0 if self.combination == 'harmonic_mean' else 1.0
        a, b = 1.0 / eb, 1.0 / eta_p
        S = a + b
        # d ln eta = -(da + db) / S with da = -a d ln eta_v, db = -b d ln eta_p
        s_e = (a * seb + b * dp / eta_p) / S
        s_T = a * sTb / S
        return f / S, s_e, s_T


# ---------------------------------------------------------------------------
# Input-file form of the laws (see deepearth.params, section "rheology").

def from_config(c):
    """Build a FlowLaw from a validated rheology dict (deepearth.params)."""
    law = c['law']
    if law == 'constant':
        out = Constant(c['viscosity'])
    elif law == 'exponential':
        out = Exponential(c['viscosity'], c['gamma'], c['reference_temperature'],
                          c.get('depth_coefficient', 0.0))
    elif law == 'dislocation':
        out = Dislocation(c['prefactor'], c['activation_energy'], c['stress_exponent'],
                          c['activation_volume'])
    elif law == 'diffusion':
        out = Diffusion(c['prefactor'], c['activation_energy'], c['activation_volume'],
                        c['grain_size_exponent'])
    elif law == 'composite':
        out = Composite(*[from_config(p) for p in c['components']])
    elif law == 'viscoplastic':
        out = Viscoplastic(from_config(c['base']), c['yield_stress'], c['min_viscosity'], c['combination'],
                           c['strain_rate'])
    elif law == 'citcom_sdepv':
        out = CitcomSDEPV(from_config(c['base']), c['transition_stress'], c['stress_exponent'])
    else:
        raise ValueError(f'unknown flow law {law!r}')
    if c.get('max_viscosity') is not None and law != 'constant':
        out = Composite(out, Constant(c['max_viscosity']))
    return out
