"""Steady 3D convection (deepearth.convection3d) and the Busse et al. (1994) benchmark."""
import json
import os

import numpy as np
import pytest

from deepearth import ckernels
from deepearth import hex as hx

pytestmark = pytest.mark.skipif(not ckernels.available(), reason='needs the compiled kernels (a C compiler)')


def test_vertex_to_nodes_is_exact_for_trilinear_fields():
    m = hx.box_mesh((3, 2, 4), (1.3, 0.7, 1.0))
    f = lambda x: 1 + 2 * x[:, 0] - x[:, 1] + 3 * x[:, 2] + x[:, 0] * x[:, 1] * x[:, 2]
    assert np.abs(m.vertex_to_nodes(f(m.vertex_coords())) - f(m.x)).max() < 1e-13


def test_vis_mesh_covers_the_box():
    m = hx.box_mesh((2, 3, 2), (1.0, 1.5, 1.0))
    v = m.vis_mesh()
    assert v.cells.shape == (8 * m.ne, 8) and v.nn == m.nn
    x = m.x[v.cells]                                         # (8 ne, 8, 3) linear hexahedra
    vol = np.prod(x.max(1) - x.min(1), axis=1).sum()
    assert vol == pytest.approx(1.5)
    # VTK order: corner 0 at the minimum, corner 6 at the maximum
    assert np.allclose(x[:, 0], x.min(1)) and np.allclose(x[:, 6], x.max(1))


def test_busse_viscosity_law():
    from deepearth.convection3d import busse_viscosity
    eta = busse_viscosity(20.0)
    assert eta(np.array(0.5)) == pytest.approx(1.0)
    assert eta(np.array(0.0)) / eta(np.array(1.0)) == pytest.approx(20.0, rel=1e-12)
    assert np.all(busse_viscosity(1.0)(np.linspace(0, 1, 5)) == 1.0)


@pytest.mark.parametrize('rigid', [True, False])
def test_subcritical_rayleigh_number_decays_to_conduction(rigid):
    """Below the onset of convection (Ra_c = 1708 rigid, 657.5 free slip) the
    perturbation decays: Nu = 1 from the consistent boundary flux, no flow."""
    from deepearth.convection3d import steady_convection, diagnostics, busse_viscosity
    m, u, p, T, info, heat = steady_convection((4, 4, 4), 300.0, 1.0, 1.0, busse_viscosity(1.0), rigid=rigid,
                                               tol=1e-10, max_it=60)
    d = diagnostics(m, u, T, heat, 1.0, 1.0)
    assert info['converged']
    assert d['Nu'] == pytest.approx(1.0, abs=1e-8)
    assert d['Vrms'] < 1e-6
    assert np.abs(T - (1 - m.x[:, 2])).max() < 1e-8


def test_busse_1a_coarse_mesh_is_within_two_percent():
    """Case 1a on 8 x 4 x 8 Q2 cells: Nu and Vrms within 1.5 %, and the 3D
    bimodal pattern (strong upwelling at (0, 0), weaker at (0, b))."""
    from deepearth.convection3d import run_busse, BUSSE
    d, info, _ = run_busse('1a', (8, 4, 8))
    ref = BUSSE['1a']['ref']
    assert info['converged'] and info['picard_iterations'] < 40
    for k in ('Nu', 'Vrms', 'T(0,0,0.5)', 'T(0,b,0.5)'):
        assert abs(d[k] - ref[k][0]) / ref[k][0] < 0.015, k
    assert d['w(0,0,0.5)'] > 2.5 * d['w(0,b,0.5)'] > 0


def test_busse_1a_second_steady_state():
    """A y-weighted start reaches case 1a's second steady state, with a downwelling
    at (0, b) and a higher Nu (CitcomCU finds the same one from the standard start
    at 32 x 16 x 32)."""
    from deepearth.convection3d import run_busse, BUSSE
    d, info, _ = run_busse('1a', (8, 4, 8), y_weight=2.0, max_it=40)   # converges from 16 x 8 x 16 cells
    assert d['w(0,b,0.5)'] < 0 < d['w(0,0,0.5)'] and d['Nu'] > BUSSE['1a']['ref']['Nu'][0] + 0.05


def test_cli_convection3d_with_reference(tmp_path):
    import yaml
    from deepearth import cli
    cfg = {'model': 'convection3d', 'name': 'c3',
           'mesh': {'cells': 4, 'cells_x': 4, 'cells_y': 4},
           'convection3d': {'rayleigh_number': 2e4, 'viscosity_contrast': 20.0, 'reference': 'busse_2'},
           'output': {'directory': str(tmp_path)}}
    path = tmp_path / 'c3.yaml'
    path.write_text(yaml.safe_dump(cfg))
    assert cli.main(['run', str(path), '--quiet']) == 0
    diag = json.load(open(tmp_path / 'c3_diagnostics.json'))['diagnostics']
    assert diag['converged'] and diag['multigrid_levels'] == 2
    r = diag['reference']['Nu']
    assert r['published'] == 3.0393 and r['relative_difference'] < 0.2      # 4^3 cells: wiring, not accuracy
    assert 'reference_warning' not in diag
    assert os.path.exists(tmp_path / 'c3.xdmf') and os.path.exists(tmp_path / 'c3.h5')


def test_mpi_matches_serial(tmp_path):
    """convection3d on 2 and 3 MPI processes (block partitions of the box) gives the serial answer."""
    import shutil
    import subprocess
    import sys
    from deepearth import cli
    mpiexec = shutil.which('mpiexec') or shutil.which('mpirun')
    if mpiexec is None:
        pytest.skip('no mpiexec')
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT='1', OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1',
               OMPI_MCA_rmaps_base_oversubscribe='1', PRTE_MCA_rmaps_default_mapping_policy=':oversubscribe',
               PYTHONPATH=root + os.pathsep + os.environ.get('PYTHONPATH', ''))
    res = {}
    for n in (1, 2, 3):
        out = tmp_path / f'np{n}'
        cmd = [mpiexec, '-n', str(n), sys.executable, '-m', 'deepearth', 'run',
               os.path.join(cli.TEMPLATES, 'busse_2.yaml'), '-q', '-s', 'mesh.cells=4',
               '-s', 'convection3d.tolerance=1e-9', '-s', f'output.directory={out}']
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-2000:]
        with open(out / 'busse_2_diagnostics.json') as f:
            res[n] = json.load(f)['diagnostics']
        assert os.path.exists(out / 'busse_2.xdmf')
    assert res[2]['processes'] == 2 and sorted(res[3]['process_grid']) == [1, 1, 3]
    for n in (2, 3):
        for k in ('Nu', 'Vrms', 'w(0,0,0.5)', 'T(a,b,0.5)', 'Q(0,0)'):
            assert res[n][k] == pytest.approx(res[1][k], rel=1e-6), (n, k)


def test_x_perturbation_gives_two_dimensional_rolls():
    """With free slip everywhere and an x-only perturbation (the 3D Blankenbach
    case of the GAUZZ paper) the steady state does not depend on y."""
    from deepearth.convection3d import steady_convection, diagnostics, busse_viscosity
    m, u, p, T, info, heat = steady_convection((8, 2, 8), 1e4, 1.0, 0.4, busse_viscosity(1.0), rigid=False,
                                               amplitude=0.02, perturbation='x', tol=1e-8)
    d = diagnostics(m, u, T, heat, 1.0, 0.4)
    assert info['converged']
    assert np.abs(u[:, 1]).max() < 1e-7 * np.abs(u).max()
    Tg = T.reshape(m.N[::-1])                                 # (z, y, x)
    assert np.abs(Tg - Tg[:, :1, :]).max() < 1e-8
    assert abs(d['Nu'] - 4.884409) / 4.884409 < 0.015         # Blankenbach et al. (1989) case 1a, 8 cells
    assert abs(d['Vrms'] - 42.864947) / 42.864947 < 0.01
