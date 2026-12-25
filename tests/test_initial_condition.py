"""Initial-condition builder (deepearth.initial_condition, model subduction_ic)."""
import json
import math
import os

import numpy as np
import pytest
from scipy.special import erf

from deepearth import cli, params
from deepearth import initial_condition as ic
from deepearth.params import InputError

KAPPA = 1e-6


def _cfg(**sections):
    raw = {'model': 'subduction_ic', 'mesh': {'fine_size': 20.0, 'coarse_size': 100.0}}
    for k, v in sections.items():
        raw.setdefault(k, {}).update(v)
    return params.validate(raw)


# ---- cooling profiles ---------------------------------------------------------
def test_half_space_is_erf():
    z, age = np.array([0.0, 10.0, 50.0, 200.0]), 40.0
    t = age * ic.SEC_PER_MYR
    want = erf(z * 1e3 / (2 * np.sqrt(KAPPA * t)))
    assert np.allclose(ic.half_space(z, age, KAPPA), want, rtol=0, atol=1e-15)


def _series(z, tau, L, nterms=4000):
    s = z / L
    return s + sum(2 / (math.pi * n) * math.exp(-tau * (n * math.pi) ** 2) * np.sin(n * math.pi * s)
                   for n in range(1, nterms + 1))


@pytest.mark.parametrize('tau', [0.005, 0.02, 0.1, 1.0])
def test_plate_model_matches_long_series(tau):
    """Against the series summed with many terms; below tau = 0.01 the code uses
    the half-space form, which must agree with the series there."""
    L = 125.0
    age = tau * (L * 1e3) ** 2 / KAPPA / ic.SEC_PER_MYR
    z = np.linspace(0.0, L, 51)
    assert np.allclose(ic.plate_cooling(z, age, L, KAPPA), _series(z, tau, L), rtol=0, atol=1e-12)


def test_plate_model_limits():
    z = np.linspace(0, 200, 41)
    f = ic.plate_cooling(z, 1e5, 125.0, KAPPA)               # very old: linear conduction to the base
    assert np.allclose(f, np.minimum(z / 125.0, 1.0), atol=1e-12)
    assert ic.plate_cooling(0.0, 55.0, 125.0, KAPPA) == 0.0
    assert np.all(ic.plate_cooling([130.0, 300.0], 55.0, 125.0, KAPPA) == 1.0)


# ---- slab geometry ------------------------------------------------------------
def test_analytic_slab_shape():
    dip, R, length = 45.0, 250.0, 500.0
    p = ic.analytic_slab(dip, R, length, 0.5)
    seg = np.hypot(*np.diff(p, axis=0).T)
    assert abs(seg.sum() - length) < 1e-3                    # chords of the arc are slightly short
    th = math.radians(dip)
    tip = np.array([R * math.sin(th) + (length - R * th) * math.cos(th),
                    R * (1 - math.cos(th)) + (length - R * th) * math.sin(th)])
    assert np.allclose(p[-1], tip, atol=1e-9)
    straight = ic.analytic_slab(30.0, 0.0, 100.0, 1.0)        # no bend
    assert np.allclose(straight[-1], [100 * math.cos(math.radians(30)), 50.0])


def test_projection_signed_distance_and_tip():
    trench = 1000.0
    s = ic.SlabSurface(trench, ic.analytic_slab(45.0, 0.0, 400.0, 1.0), 0.0, 1.0)
    c, nrm = math.cos(math.pi / 4), np.array([-math.sin(math.pi / 4), math.cos(math.pi / 4)])
    q = np.array([trench + 200 * c, 200 * c])                 # 200 km down the slab
    pts = np.array([q + 30 * nrm, q - 20 * nrm, [500.0, 40.0], [trench + 600.0, 600.0]])
    ell, n, beyond, qd = s.project(pts[:, 0], pts[:, 1])
    assert np.allclose(ell[:2], 200.0, atol=1e-9) and np.allclose(n[:2], [30.0, -20.0], atol=1e-9)
    assert abs(ell[2] + 500.0) < 1e-9 and abs(n[2] - 40.0) < 1e-9   # incoming plate: n = depth
    assert list(beyond) == [False, False, False, True]
    assert abs(qd[0] - 200 * c) < 1e-9


# ---- fields ---------------------------------------------------------------------
def test_temperature_in_plates_and_slab():
    c = _cfg(thermal={'adiabat': 0.0, 'cooling_model': 'half_space'})
    trench, age = c['slab']['trench_position'], c['plates']['subducting_age']
    s = ic.make_surface(c)
    # far left on the incoming plate: the half-space profile in depth
    T, A, layer = ic.fields_at(c, [300.0, 300.0, 4500.0], [30.0, 800.0, 30.0], s)
    want = 1400.0 * erf(30e3 / (2 * np.sqrt(KAPPA * age * ic.SEC_PER_MYR)))
    assert abs(T[0] - want) < 1e-9 and T[1] == 1400.0 and layer.tolist() == [0, 1, 0]
    over = 1400.0 * erf(30e3 / (2 * np.sqrt(KAPPA * c['plates']['overriding_age'] * ic.SEC_PER_MYR)))
    assert abs(T[2] - over) < 1e-9
    # inside the slab: the same profile in the distance normal to the slab top
    pts = s.v[-50] + np.array([-np.sin(np.pi / 4), np.cos(np.pi / 4)]) * 30.0
    Ts = ic.fields_at(c, [pts[0]], [pts[1]], s)[0][0]
    assert abs(Ts - want) < 1e-6


def test_top_warming_and_adiabat():
    c = _cfg(slab={'top_warming': 2.0, 'shape': 'points', 'points': [[0, 0], [300, 300]]},
             thermal={'adiabat': 0.5})
    s = ic.make_surface(c)
    trench = c['slab']['trench_position']
    T = ic.fields_at(c, [trench + 150.0 - 1e-7], [150.0], s)[0][0]   # just below the slab top at 150 km
    assert abs(T - (2.0 * 150.0 + 0.5 * 150.0)) < 1e-3


@pytest.mark.parametrize('placement, middle', [('centered', 0.0), ('above', 12.5)])
def test_interface_zone_is_a_band_of_uniform_width(placement, middle):
    """Along the whole slab top A = 1 on the middle line and 0 beyond half the thickness; the lower end is rounded."""
    c = _cfg(weak_zone={'placement': placement, 'trailing_edge': False})
    s = ic.make_surface(c)
    i = np.flatnonzero((s.ell > 30.0) & (s.v[:, 1] < 90.0))
    t = np.gradient(s.v, axis=0)[i]
    up = np.column_stack([t[:, 1], -t[:, 0]]) / np.hypot(*t.T)[:, None]         # into the overriding plate
    for off, A in ((0.0, 1.0), (6.25, 0.5), (-6.25, 0.5), (12.6, 0.0), (-12.6, 0.0)):
        p = s.v[i] + (middle + off) * up
        p = p[p[:, 1] > 0]
        assert len(p) > 20 and ic.fields_at(c, *p.T, s)[1] == pytest.approx(A, abs=2e-3)
    j = np.searchsorted(s.v[:, 1], 105.0)
    t = (s.v[j] - s.v[j - 1]) / np.hypot(*(s.v[j] - s.v[j - 1]))
    end = s.v[j - 1] + (105.0 - s.v[j - 1, 1]) / t[1] * t + middle * np.array([t[1], -t[0]])
    a = np.radians([-80.0, -30.0, 0.0, 45.0, 80.0])
    around = end + 6.25 * (np.cos(a)[:, None] * t + np.sin(a)[:, None] * np.array([t[1], -t[0]]))
    assert ic.fields_at(c, *around.T, s)[1] == pytest.approx(0.5, abs=2e-3)
    off = _cfg(weak_zone={'interface': False, 'trailing_edge': False})
    assert np.all(ic.fields_at(off, *s.v.T)[1] == 0.0)


def test_trailing_edge_weak_layer_at_the_wall():
    """By default the layer lies against the left wall, is weakest there and is as deep as the plate."""
    x = np.array([0.0, 10.0, 25.0, 60.0])
    s, g = 1.0 - 0.4 ** 2 * 2.2, np.exp(-0.5 * (35.0 / 25.0) ** 2)
    for profile, A in (('plateau', [1.0, 1.0, 0.5, 0.0]), ('sigma', [1.0, s, 0.0, 0.0]), ('gaussian', [1, 1, 1, g])):
        c = _cfg(weak_zone={'profile': profile})
        assert c['weak_zone']['trailing_edge_position'] == 0.0
        assert ic.fields_at(c, x, 0 * x + 50.0)[1] == pytest.approx(A, abs=1e-4)
    assert ic.fields_at(_cfg(), [0.0, 0.0, 0.0], [125.0, 137.5, 150.0])[1] == pytest.approx([1.0, 0.5, 0.0])


def test_trailing_edge_weak_layer_inside_the_plate():
    c = _cfg(weak_zone={'trailing_edge_position': 100.0})
    x = np.array([90.0, 100.0, 106.25, 112.5, 118.75, 125.0, 130.0])
    assert ic.fields_at(c, x, 0 * x + 50.0)[1] == pytest.approx([0, 0, 0.5, 1, 0.5, 0, 0], abs=1e-6)


def test_gaussian_smoothing_keeps_constants_and_lines():
    xs = np.concatenate([np.linspace(0, 100, 51), np.linspace(105, 400, 30)])
    zs = np.linspace(0, 200, 41)
    X, Z = np.meshgrid(xs, zs, indexing='ij')
    assert np.allclose(ic.gaussian_smooth(np.full(X.shape, 7.0), xs, zs, 10.0), 7.0)
    F = 3 * X - 2 * Z
    S = ic.gaussian_smooth(F, xs, zs, 5.0)
    inner = (X > 40) & (X < 60) & (Z > 40) & (Z < 160)          # away from the edges, uniform spacing
    assert np.allclose(S[inner], F[inner], atol=1e-8)


def test_graded_coordinates():
    g = ic.graded_coords(1000.0, 5.0, 50.0, 400.0, 500.0, 0.1)
    h = np.diff(g)
    assert g[0] == 0 and abs(g[-1] - 1000.0) < 1e-9 and np.all(h > 0)
    band = (g[:-1] >= 400) & (g[1:] <= 500)
    assert np.allclose(h[band], 5.0, rtol=0.02) and h.max() <= 50.0 * 1.02
    assert np.all(np.abs(np.diff(h)) <= 0.1 * h[1:] * 15)        # grows smoothly


def test_mesh_resolves_the_trailing_edge_weak_layer():
    c = params.validate({'model': 'subduction_ic', 'weak_zone': {'trailing_edge_position': 100.0}})
    gx, _ = ic.mesh_coords(c)
    h = np.diff(gx)
    in_layer = (gx[1:] > 100.0) & (gx[:-1] < 125.0)
    assert h[in_layer].max() < 6.0
    c['weak_zone']['trailing_edge'] = False
    gx, _ = ic.mesh_coords(c)
    assert np.diff(gx)[0] > 20.0


# ---- input checks and a run -------------------------------------------------------
@pytest.mark.parametrize('sets, msg', [
    ({'slab': {'trench_position': 6000.0}}, 'slab.trench_position'),
    ({'slab': {'shape': 'points'}}, 'slab.points: required'),
    ({'slab': {'shape': 'points', 'points': [[1, 0], [10, 10]]}}, 'must start at the trench'),
    ({'slab': {'shape': 'points', 'points': [[0, 0], 5]}}, 'list of at least two'),
    ({'weak_zone': {'trailing_edge_position': 1990.0}}, 'left of the trench'),
    ({'mesh': {'fine_size': 200.0}}, 'must not exceed'),
])
def test_input_errors(sets, msg):
    with pytest.raises(InputError, match=msg):
        _cfg(**sets)


def test_cli_run(tmp_path):
    out = tmp_path / 'ic'
    args = ['run', os.path.join(cli.TEMPLATES, 'subduction_ic.yaml'), '-q', '-s', f'output.directory={out}',
            '-s', 'mesh.fine_size=20', '-s', 'mesh.coarse_size=100', '-s', 'thermal.smoothing=10']
    assert cli.main(args) == 0
    with open(out / 'subduction_ic_diagnostics.json') as f:
        d = json.load(f)['diagnostics']
    assert os.path.exists(out / 'subduction_ic.h5') and os.path.exists(d['plot'])
    assert d['temperature_min'] >= 0.0 and abs(d['temperature_max'] - 1400.0) < 1e-6   # nonadiabatic T, capped
    assert abs(d['slab_tip_depth_km'] - (250 * (1 - math.cos(math.pi / 4))
                                         + (500 - 250 * math.pi / 4) * math.sin(math.pi / 4))) < 1e-6
    # the interface zone is about thickness x length along the slab above its depth
    assert 0.6 * 25 * 105 < d['weak_zone_area_km2']
