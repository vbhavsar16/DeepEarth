"""Viscoplastic flow law and the Tosi et al. (2015) benchmark."""
import os

import numpy as np
import pytest
import yaml

from test_distributed import ROOT


@pytest.mark.parametrize('combination', ['harmonic_mean', 'harmonic', 'minimum'])
@pytest.mark.parametrize('strain_rate', ['second_invariant', 'norm'])
def test_viscoplastic_law_derivatives(combination, strain_rate):
    """d ln eta / d ln edot and d ln eta / dT returned for Newton's method
    match finite differences, with a strain-rate dependent base law too."""
    from deepearth.rheology import CitcomSDEPV, Exponential, Viscoplastic
    rng = np.random.default_rng(3)
    T = rng.uniform(0.0, 1.0, 50)
    e = 10 ** rng.uniform(-2, 3, 50)
    d = rng.uniform(0, 1, 50)
    for base in (Exponential(1.0, np.log(1e5), 0.0, np.log(10.0)), CitcomSDEPV(Exponential(1.0, 2.0), 5.0, 3.0)):
        law = Viscoplastic(base, 2.0, 1e-3, combination, strain_rate)
        eta, s_e, s_T = law(T, e, depth=d)
        h = 1e-6
        fe = (np.log(law(T, e * np.exp(h), depth=d)[0]) - np.log(eta)) / h
        fT = (np.log(law(T + h, e, depth=d)[0]) - np.log(eta)) / h
        near_kink = np.zeros_like(eta, bool)
        if combination == 'minimum':                       # derivative jumps where the two cross
            eb = base(T, e, depth=d)[0]
            k = Viscoplastic.STRAIN_RATES[strain_rate]
            near_kink = np.abs(np.log(eb / (1e-3 + 2.0 / (k * e)))) < 1e-4
        assert np.allclose(s_e[~near_kink], fe[~near_kink], rtol=1e-4, atol=1e-6)
        assert np.allclose(s_T[~near_kink], fT[~near_kink], rtol=1e-4, atol=1e-6)


def test_tosi_viscosity_is_the_paper_formula():
    from deepearth.benchmarks.tosi2015 import viscosity_law
    T, e, z = np.array([0.1, 0.8]), np.array([3.0, 300.0]), np.array([0.9, 0.2])
    eta = viscosity_law(10.0, 1e-3, 4.0)(T, e, z)[0]
    lin = np.exp(-np.log(1e5) * T + np.log(10.0) * z)
    plast = 1e-3 + 4.0 / np.sqrt(2 * e ** 2)                      # sqrt(e_ij e_ij) = sqrt(2) edot
    assert np.allclose(eta, 2 / (1 / lin + 1 / plast), rtol=1e-14)


def test_tosi_case2_mobile_lid_coarse():
    """Case 2 (mobile lid) on 16 x 16 P2 cells is already within about 2 % of
    the mean of the ten published codes, and energy is balanced exactly."""
    from deepearth.benchmarks.tosi2015 import Tosi2015, published_summary, DIAGNOSTIC
    r = Tosi2015('2', n=16).run(error_tol=3e-2, steady_tol=1e-5)
    assert r['reason'] == 'steady'
    pub = published_summary('2')
    for k in ('Tmean', 'Nu_top', 'Nu_bot', 'Vrms', 'Vsurf_rms', 'Vsurf_max', 'W'):
        assert r[DIAGNOSTIC[k]] == pytest.approx(pub[k]['mean'], rel=0.02), k
    assert r['energy_balance_error'] < 1e-8
    assert r['Nu_bottom'] == pytest.approx(r['Nu'], rel=5e-3)        # 16 cells; 1e-5 at 64


def test_tosi_template_runs(tmp_path):
    from deepearth import models, params
    with open(os.path.join(ROOT, 'deepearth', 'templates', 'tosi2015_4.yaml')) as f:
        raw = yaml.safe_load(f)
    raw['mesh']['cells'] = 8
    raw['time'] = dict(raw['time'], max_steps=3)
    raw['output'] = {'directory': str(tmp_path), 'format': 'none'}
    c = params.validate(raw)
    c['name'] = 't'
    d = models.run(c, verbose=False).diagnostics
    assert d['reference'] == 'tosi2015_4'
    for k in ('Nu', 'Nu_bottom', 'Vrms', 'Vsurf_rms', 'W', 'Phi_over_Ra', 'eta_min', 'eta_max'):
        assert f'{k}_published_mean' in d or k in ('eta_min', 'eta_max')
        assert np.isfinite(d[k])


def test_tosi_5a_template_reports_too_few_cycles(tmp_path):
    from deepearth import models, params
    with open(os.path.join(ROOT, 'deepearth', 'templates', 'tosi2015_5a.yaml')) as f:
        raw = yaml.safe_load(f)
    raw['mesh']['cells'] = 8
    raw['time'] = dict(raw['time'], max_steps=4)
    raw['checkpoint'] = {'every': 0}
    raw['output'] = {'directory': str(tmp_path), 'format': 'none'}
    c = params.validate(raw)
    c['name'] = 't'
    d = models.run(c, verbose=False).diagnostics
    assert d['reference'] == 'tosi2015_5a' and 'periodic_note' in d
    with open(d['timeseries']) as f:
        head = f.readline()
    assert 'Phi_over_Ra' in head and 'Nu_bottom' in head


def test_periodic_summary_of_a_known_signal():
    from deepearth.benchmarks.tosi2015 import periodic_summary
    rng = np.random.default_rng(1)
    t = np.sort(np.concatenate([[0.0, 1.0], rng.random(4000)]))      # uneven steps, like adaptive dt
    P = 0.0766
    s = periodic_summary(t, {'Nu': 5 + 2 * np.sin(2 * np.pi * t / P), 'Vrms': 70 + 30 * np.cos(2 * np.pi * t / P),
                             'Tmean': 0.66 + 0 * t, 'Phi_over_Ra': 5 + 4 * np.sin(2 * np.pi * t / P) ** 2})
    assert s['period'] == pytest.approx(P, rel=1e-4)
    assert s['period_spread'] < 1e-3
    assert s['Nu_top_min'] == pytest.approx(3, abs=2e-3) and s['Nu_top_max'] == pytest.approx(7, abs=2e-3)
    assert s['Vrms_min'] == pytest.approx(40, abs=0.05) and s['Phi_max'] == pytest.approx(9, abs=0.01)
    assert periodic_summary(t[t < 0.2], {'Nu': np.sin(2 * np.pi * t[t < 0.2] / P)}) is None
