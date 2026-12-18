"""Tosi et al. (2015) community benchmark for viscoplastic thermal convection
in a 2-D square box (Geochem. Geophys. Geosyst. 16, 2175-2196,
doi:10.1002/2015GC005807).

Boussinesq convection at Ra = 100 (surface value) in the unit square, free
slip everywhere, T = 1 at the bottom, 0 at the top, insulating sides, initial
T = (1 - y) + 0.01 cos(pi x) sin(pi y).  Viscosity (scaled, depth z = 1 - y):

    eta_lin   = exp(-ln(dEta_T) T + ln(dEta_z) z),           dEta_T = 1e5
    eta_plast = eta_star + sigma_Y / sqrt(eps:eps),           eps:eps = e_ij e_ij
    eta       = eta_lin                                       (cases 1, 3)
    eta       = 2 / (1/eta_lin + 1/eta_plast)                 (cases 2, 4, 5a)

with sqrt(eps:eps) = sqrt(2) edot in DeepEarth's convention (edot = second
invariant, sqrt(e_ij e_ij / 2)).

Cases (paper Table 1): 1 stagnant lid (dEta_z = 1); 2 mobile lid (dEta_z = 1,
eta_star = 1e-3, sigma_Y = 1); 3 stagnant lid (dEta_z = 10); 4 mobile lid
(dEta_z = 10, eta_star = 1e-3, sigma_Y = 1); 5a periodic (as 4 with sigma_Y = 4).

PUBLISHED holds the paper's Table 2 for the ten codes other than MC3D (whose
laterally averaged viscosity puts it far from the rest; the paper says so).
For cases 5a, 'Phi_min'/'Phi_max' are the table's <Phi> extremes as printed.
The values were extracted from the published PDF's text layer and spot-checked
against the printed table.
"""
import numpy as np
from .blankenbach import ConvectionBox

RA = 100.0
DETA_T = 1e5
CASES = {
    '1': dict(deta_z=1.0, eta_star=None, sigma_y=None),
    '2': dict(deta_z=1.0, eta_star=1e-3, sigma_y=1.0),
    '3': dict(deta_z=10.0, eta_star=None, sigma_y=None),
    '4': dict(deta_z=10.0, eta_star=1e-3, sigma_y=1.0),
    '5a': dict(deta_z=10.0, eta_star=1e-3, sigma_y=4.0),
}
STEADY = ('1', '2', '3', '4')

CODES = ('YACC', 'Plaatjes', 'CHIC', 'GAIA', 'StreamV', 'StagYY', 'FEniCS', 'Fluidity', 'ELEFANT', 'ASPECT')
PUBLISHED = {
    '1': {
        'Tmean': (0.7767, 0.7759, 0.7758, 0.7759, 0.776, 0.776, 0.7759, 0.7758, 0.7758, 0.7768),
        'Nu_top': (3.4298, 3.4159, 3.426, 3.4213, 3.4091, 3.419, 3.5889, 3.4253, 3.4214, 3.4305),
        'Nu_bot': (3.3143, 3.4159, 3.4259, 3.4213, 3.4091, 3.419, 3.4231, 3.3795, 3.313, 3.4142),
        'Vrms': (251.7997, 249.54, 249.2985, 250.0738, 252.0906, 249.541, 249.573, 248.9252, 249.134, 251.3069),
        'Vsurf_rms': (1.8298, 1.878, 1.8999, 1.8836, 1.8823, 1.8723, 1.8698, 1.8474, 1.8642, 1.8695),
        'Vsurf_max': (2.5516, 2.618, 2.6477, 2.6254, 2.64, 2.6104, 2.6066, 2.5761, 2.6119, 2.6064),
        'W': (2.4583, 2.369, 2.431, 2.4121, 2.4071, 2.4189, 2.4246, 2.4148, 2.4316, 2.4282),
        'Phi_over_Ra': (2.4333, 2.4119, 2.4189, 2.4165, 2.392, 2.4182, 2.4246, 2.4148, 2.4276, 2.4281),
    },
    '2': {
        'Tmean': (0.6058, 0.6034, 0.6034, 0.6071, 0.6068, 0.6029, 0.603203, 0.6027, 0.6036, 0.6049),
        'Nu_top': (8.5278, 8.556, 8.5428, 8.5217, 8.6489, 8.5491, 8.74753, 8.5693, 8.5115, 8.5758),
        'Nu_bot': (8.399, 8.5565, 8.5427, 8.5217, 8.6489, 8.5491, 8.64402, 8.5407, 8.4465, 8.5502),
        'Vrms': (142.202, 140.6809, 140.4654, 141.1409, 143.8518, 140.339, 140.522, 140.1871, 140.7087, 141.594),
        'Vsurf_rms': (105.1767, 104.729, 104.5639, 102.85, 105.0283, 104.582, 104.585, 104.4883, 104.1228, 104.9587),
        'Vsurf_max': (122.3238, 121.8606, 121.6508, 119.412, 122.9754, 121.668, 121.696, 121.5673, 121.766, 122.1282),
        'W': (7.6222, 7.5521, 7.543, 7.5199, 7.64, 7.5484, 7.55153, 7.5431, 7.5665, 7.5879),
        'Phi_over_Ra': (7.6194, 7.5494, 7.535, 7.469, 7.6422, 7.5339, 7.55153, 7.5431, 7.5585, 7.5879),
    },
    '3': {
        'Tmean': (0.7286, 0.7275, 0.7271, 0.7272, 0.7241, 0.7274, 0.727464, 0.7275, 0.7275, 0.7278),
        'Nu_top': (3.0374, 3.0298, 3.0324, 3.0314, 3.0253, 3.03025, 3.0918, 3.0399, 3.0347, 3.0371),
        'Nu_bot': (2.9628, 3.0298, 3.0323, 3.0314, 3.0253, 3.03025, 3.03487, 3.0376, 2.9908, 3.041),
        'Vrms': (100.9467, 100.024, 99.8701, 99.9917, 100.197, 100.018, 100.127, 100.0396, 100.1208, 100.3368),
        'Vsurf_rms': (2.0374, 2.0785, 2.0916, 2.0835, 2.0789, 2.07299, 2.07301, 2.0569, 2.0652, 2.0727),
        'Vsurf_max': (2.8458, 2.9029, 2.9201, 2.9094, 2.9207, 2.89495, 2.89501, 2.873, 2.9019, 2.8946),
        'W': (2.04, 2.0028, 2.034, 2.0269, 2.0235, 2.03002, 2.03482, 2.0298, 2.0384, 2.0362),
        'Phi_over_Ra': (2.0335, 2.0277, 2.0304, 2.0286, 2.0164, 2.0302, 2.03482, 2.0298, 2.037, 2.0362),
    },
    '4': {
        'Tmean': (0.5289, 0.5276, 0.5276, 0.5289, 0.5283, 0.527304, 0.527521, 0.5274, 0.5277, 0.5278),
        'Nu_top': (6.5572, 6.6156, 6.6074, 6.5913, 6.6356, 6.61082, 6.68224, 6.6401, 6.5912, 6.6249),
        'Nu_bot': (6.5243, 6.6158, 6.6073, 6.5913, 6.6356, 6.61082, 6.66899, 6.6326, 6.5834, 6.6267),
        'Vrms': (79.6202, 79.1358, 79.0181, 78.6652, 79.4334, 78.9903, 79.0684, 79.0318, 79.1105, 79.1996),
        'Vsurf_rms': (75.4814, 75.1727, 75.0434, 74.1719, 74.8587, 75.0606, 75.0975, 75.0827, 74.7596, 75.1903),
        'Vsurf_max': (89.294, 88.9715, 88.813, 87.6118, 89.1444, 88.823, 88.8753, 88.85, 88.9146, 88.9848),
        'W': (5.6512, 5.6251, 5.6076, 5.5903, 5.629, 5.61012, 5.61425, 5.6136, 5.6216, 5.6235),
        'Phi_over_Ra': (5.6463, 5.6174, 5.6024, 5.5434, 5.6325, 5.60152, 5.61425, 5.6136, 5.6182, 5.6235),
    },
    '5a': {
        'period': (0.0792, 0.0763, 0.07728, 0.0765, 0.07638, 0.07691, 0.0771, 0.07741, 0.076, 0.0768),
        'Tmean_min': (0.6543, 0.6494, 0.651, 0.6518, 0.6491, 0.651048, 0.651, 0.6509, 0.6514, 0.6516),
        'Tmean_max': (0.6722, 0.6693, 0.6689, 0.6695, 0.6671, 0.669124, 0.669, 0.669, 0.6693, 0.6696),
        'Nu_top_min': (2.695, 2.6787, 2.6896, 2.691, 2.6902, 2.6808, 2.6916, 2.6925, 2.6808, 2.6836),
        'Nu_top_max': (7.2792, 7.4019, 7.3553, 7.297, 7.4314, 7.41844, 7.4246, 7.4307, 7.3506, 7.4041),
        'Vrms_min': (41.9813, 41.3296, 41.492, 41.7587, 41.6742, 41.2701, 41.5434, 41.2488, 41.2578, 41.4086),
        'Vrms_max': (98.823, 99.2247, 98.4977, 98.004, 100.538, 99.9273, 98.7948, 98.5309, 100.089, 100.3461),
        'Phi_min': (1.3447, 1.3392, 1.3578, 1.345, 1.3351, 1.3339, 1.3629, 1.3479, 1.3307, 1.3324),
        'Phi_max': (9.2748, 9.41, 9.309, 9.14, 9.54, 9.4818, 9.3251, 9.3495, 9.5193, 9.5289),
    },
}


def viscosity_law(deta_z=1.0, eta_star=None, sigma_y=None, deta_t=DETA_T):
    """The benchmark's viscosity (deepearth.rheology laws) as a coupled-solver law
    f(T, edot, depth) -> (eta, d ln eta / d ln edot, d ln eta / dT)."""
    from ..rheology import Exponential, Viscoplastic
    law = Exponential(1.0, np.log(deta_t), 0.0, np.log(deta_z))
    if sigma_y is not None:
        law = Viscoplastic(law, sigma_y, eta_star, combination='harmonic_mean', strain_rate='norm')

    def f(T, edot, depth):
        return law(T, edot, depth=depth)
    f.law = law
    return f


class Tosi2015(ConvectionBox):
    """One case of Tosi et al. (2015) (see CASES).  ``diagnostics`` (from
    ConvectionBox) gives the benchmark's quantities: Tmean, Nu (top),
    Nu_bottom, Vrms, Vsurf_rms, Vsurf_max, eta_min, eta_max, W, Phi_over_Ra."""

    def __init__(self, case='1', n=64, element='p2p1', grading=0.0, dist=None, device=None, hierarchy=None,
                 sigma_y=None):
        if case not in CASES:
            raise ValueError(f'unknown Tosi et al. (2015) case {case!r}; choose one of {sorted(CASES)}')
        self.case = case
        par = dict(CASES[case])
        if sigma_y is not None:                      # case 5b: a sweep in the yield stress
            par['sigma_y'] = sigma_y
        self.law = viscosity_law(**par)
        super().__init__(RA, 1.0, self.law, n, element, grading, dist, device, hierarchy,
                         initial='conductive', amplitude=0.01)


# names of the published quantities in DeepEarth's diagnostics
DIAGNOSTIC = {'Tmean': 'Tmean', 'Nu_top': 'Nu', 'Nu_bot': 'Nu_bottom', 'Vrms': 'Vrms', 'Vsurf_rms': 'Vsurf_rms',
              'Vsurf_max': 'Vsurf_max', 'W': 'W', 'Phi_over_Ra': 'Phi_over_Ra'}


def published_summary(case):
    """Mean, min and max over the ten codes of each published quantity."""
    out = {}
    for k, v in PUBLISHED[case].items():
        a = np.asarray(v, float)
        out[k] = dict(mean=float(a.mean()), min=float(a.min()), max=float(a.max()))
    return out


# case 5a: published extremes over a cycle -> DeepEarth time-series column
PERIODIC = {'Tmean': 'Tmean', 'Nu_top': 'Nu', 'Vrms': 'Vrms', 'Phi': 'Phi_over_Ra'}


def periodic_summary(time, series, cycles=4, key='Nu'):
    """Period and extremes of a periodic run (case 5a).

    time: the step times; series: {name: values at those times}, with the
    columns of PERIODIC.  The period is the mean spacing of the last
    ``cycles`` upward crossings of ``key`` through its mean over the second
    half of the record (linear interpolation between steps); the extremes are
    taken over those cycles.  'period_spread' (largest minus smallest of the
    cycle lengths, over the period) says how periodic the record is.  Returns
    None if the record holds fewer than ``cycles`` complete cycles."""
    t = np.asarray(time, float)
    y = np.asarray(series[key], float)
    late = t >= t[0] + 0.5 * (t[-1] - t[0])
    y0 = y[late].mean()
    s = y - y0
    up = [t[i] - s[i] * (t[i + 1] - t[i]) / (s[i + 1] - s[i])
          for i in range(len(t) - 1) if late[i] and s[i] < 0 <= s[i + 1]]
    if len(up) < cycles + 1:
        return None
    z = np.array(up[-cycles - 1:])
    lengths = np.diff(z)
    window = (t >= z[0]) & (t <= z[-1])
    out = dict(period=float(lengths.mean()), period_spread=float(np.ptp(lengths) / lengths.mean()),
               cycles=int(cycles), from_time=float(z[0]), to_time=float(z[-1]))
    for pub, col in PERIODIC.items():
        if col in series:
            v = np.asarray(series[col], float)[window]
            out[f'{pub}_min'], out[f'{pub}_max'] = float(v.min()), float(v.max())
    return out


def compare_periodic(summary):
    """{quantity: (deepearth value, published mean, min, max, within range)} for case 5a."""
    pub = published_summary('5a')
    return {k: (summary[k], v['mean'], v['min'], v['max'], bool(v['min'] <= summary[k] <= v['max']))
            for k, v in pub.items() if k in summary}
