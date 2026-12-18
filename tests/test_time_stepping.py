"""Time stepping (deepearth.transient), checkpoints and restarts, the convection
model of the input file, and the Blankenbach et al. (1989) benchmark."""
import csv
import json
import os

import numpy as np
import pytest

from test_distributed import ROOT, _mpi


def _conduction_error(scheme, dt, t_end=0.1, n=16):
    """Pure conduction (Ra = 0) from T = 1 - z + sin(pi z): exact solution
    T = 1 - z + exp(-pi^2 t) sin(pi z).  Fixed steps; max-norm error at t_end."""
    from deepearth.benchmarks.blankenbach import ConvectionBox
    from deepearth.transient import TimeStepper
    b = ConvectionBox(Ra=0.0, n=n)
    m, cp = b.mesh, b.cp
    z = m.x[:, 1]
    x0 = np.zeros(cp.n)
    x0[cp.offT:] = 1 - z + np.sin(np.pi * z)
    ts = TimeStepper(cp, x0, scheme=scheme, cfl=np.inf, dt_initial=dt, growth=1.0, end_time=t_end,
                     max_steps=10000)
    x = ts.run()
    exact = 1 - z + np.exp(-np.pi ** 2 * t_end) * np.sin(np.pi * z)
    return np.max(np.abs(x[cp.offT:] - exact))


@pytest.mark.parametrize('scheme,order', [('bdf1', 1), ('bdf2', 2), ('cn', 2)])
def test_time_scheme_order(scheme, order):
    e1, e2 = _conduction_error(scheme, 0.02), _conduction_error(scheme, 0.01)   # space error ~2e-5
    rate = np.log2(e1 / e2)
    assert abs(rate - order) < 0.25, (e1, e2, rate)


def test_blankenbach_1a():
    """Case 1a on a 16 x 16 P2 mesh, time-stepped to steady state."""
    from deepearth.benchmarks.blankenbach import Blankenbach, REFERENCE
    d = Blankenbach('1a', 16).run()
    r = REFERENCE['1a']
    assert d['reason'] == 'steady'
    assert d['Nu'] == pytest.approx(r['Nu'], rel=2e-5)
    assert d['Vrms'] == pytest.approx(r['Vrms'], rel=3e-5)
    assert d['Tmean'] == pytest.approx(0.5, abs=1e-10)          # symmetry of the steady state


def test_checkpoint_restart_serial(tmp_path):
    """Stop after 12 steps, restart from the checkpoint: the same answer as an
    uninterrupted run (BDF2 history and the step size are restored)."""
    from deepearth.benchmarks.blankenbach import Blankenbach
    from deepearth.transient import Checkpointer, TimeStepper
    kw = dict(cfl=np.inf, error_tol=1e-3, dt_initial=1e-4, growth=2.0, max_steps=20)
    out = {}
    for mode in ('full', 'restart'):
        b = Blankenbach('1a', 8)
        ck = Checkpointer(b.cp, str(tmp_path / mode), keep=0)
        if mode == 'full':
            ts = TimeStepper(b.cp, b.initial_state(), checkpointer=ck, checkpoint_every=12, **kw)
        else:
            ts = ck.resume(str(tmp_path / 'full_000012.json'), **kw)
            assert ts.n == 12 and ts.T_prev is not None and ts.x_prev is not None
        x = ts.run()
        out[mode] = (ts.n, ts.t, b.diagnostics(x)['Nu'])
    assert out['full'][0] == out['restart'][0] == 20
    # equal to the Newton tolerance (the restarted run rebuilds its
    # preconditioner at another step, so the iterates differ by round-off)
    assert out['restart'][1] == pytest.approx(out['full'][1], rel=1e-8)
    assert out['restart'][2] == pytest.approx(out['full'][2], rel=1e-8)
    assert sorted(os.listdir(tmp_path)).count('full_000012.json') == 1


def test_checkpoint_rejects_other_mesh(tmp_path):
    from deepearth.benchmarks.blankenbach import Blankenbach
    from deepearth.transient import Checkpointer, TimeStepper
    b = Blankenbach('1a', 8)
    ck = Checkpointer(b.cp, str(tmp_path / 'a'))
    TimeStepper(b.cp, b.initial_state(), checkpointer=ck, dt_initial=1e-4, cfl=np.inf, max_steps=1).run()
    other = Blankenbach('1a', 6)
    with pytest.raises(ValueError, match='does not match'):
        Checkpointer(other.cp, str(tmp_path / 'b')).load(Checkpointer.latest(str(tmp_path / 'a')))


def _cli(args):
    from deepearth.cli import main
    return main(args)


def test_cli_convection_restart_and_series(tmp_path, capsys):
    """deepearth run: convection model, snapshots with a time-series index, a time
    series CSV and checkpoint.restart=latest continuing an interrupted run."""
    tpl = os.path.join(ROOT, 'deepearth', 'templates', 'blankenbach_1a.yaml')
    base = ['run', tpl, '-q', '-s', 'mesh.cells=8', '-s', f'output.directory={tmp_path}',
            '-s', 'output.snapshot_every=5', '-s', 'checkpoint.every=4']
    assert _cli(base + ['-s', 'time.max_steps=10']) == 0
    with open(tmp_path / 'blankenbach_1a_series.json') as f:
        assert [e['step'] for e in json.load(f)] == [0, 5, 10]
    assert _cli(base + ['-s', 'time.max_steps=17', '-s', 'checkpoint.restart=latest']) == 0
    with open(tmp_path / 'blankenbach_1a_series.json') as f:
        series = json.load(f)
    assert [e['step'] for e in series] == [0, 5, 10, 15, 17]
    with open(tmp_path / 'blankenbach_1a_timeseries.csv') as f:
        rows = list(csv.DictReader(f))
    assert [int(r['step']) for r in rows] == list(range(1, 18))
    with open(tmp_path / 'blankenbach_1a_diagnostics.json') as f:
        d = json.load(f)['diagnostics']
    assert d['steps'] == 17 and d['time_steps_this_run'] == 7 and d['stop_reason'] == 'max_steps'
    assert 'Nu_relative_error' in d
    import xml.etree.ElementTree as ET
    root = ET.parse(tmp_path / 'blankenbach_1a_series.xdmf').getroot()
    times = [float(t.get('Value')) for t in root.iter('Time')]
    assert times == sorted(times) and len(times) == 5

    # the same run from scratch gives the same state as the restarted one
    fresh = tmp_path / 'fresh'
    assert _cli(['run', tpl, '-q', '-s', 'mesh.cells=8', '-s', f'output.directory={fresh}',
                 '-s', 'checkpoint.every=4', '-s', 'time.max_steps=17', '-s', 'output.format=none']) == 0
    with open(fresh / 'blankenbach_1a_diagnostics.json') as f:
        d2 = json.load(f)['diagnostics']
    assert d2['time'] == pytest.approx(d['time'], rel=1e-8)
    assert d2['Nu'] == pytest.approx(d['Nu'], rel=1e-7)


def test_cli_convection_vtu_series(tmp_path):
    tpl = os.path.join(ROOT, 'deepearth', 'templates', 'blankenbach_2b.yaml')
    assert _cli(['run', tpl, '-q', '-s', 'mesh.cells=4', '-s', f'output.directory={tmp_path}',
                 '-s', 'output.format=vtu', '-s', 'output.snapshot_every=2', '-s', 'time.max_steps=3']) == 0
    import xml.etree.ElementTree as ET
    ds = ET.parse(tmp_path / 'blankenbach_2b_series.pvd').getroot().iter('DataSet')
    files = [e.get('file') for e in ds]
    assert files == [f'blankenbach_2b_{k:06d}_box.vtu' for k in (0, 2, 3)]
    assert all((tmp_path / f).exists() for f in files)


def test_convection_input_errors():
    from deepearth import params
    with pytest.raises(params.InputError, match='depth_coefficient is only available'):
        params.validate({'model': 'box', 'rheology': {'law': 'exponential', 'gamma': 1.0,
                                                      'depth_coefficient': 1.0}})
    with pytest.raises(params.InputError, match='divisible'):
        params.validate({'model': 'convection', 'mesh': {'cells': 12, 'refinements': 3}})
    with pytest.raises(params.InputError, match='time.end_time'):
        params.validate({'model': 'convection', 'time': {'end_time': 'never'}})
    c = params.validate({'model': 'convection'})
    assert c['solver']['nonlinear_rtol'] == 1e-6 and c['mesh']['refinements'] == 'auto'


def test_convection_gmg_and_refined_mesh_serial(tmp_path):
    """GMG on the refined hierarchy and a refined mesh without GMG give the
    direct solver's answer on the same mesh."""
    from deepearth import models, params
    res = {}
    for vpc, coupled in (('auto', 'block-direct'), ('gmg', 'block-iterative')):
        c = params.validate({'model': 'convection', 'mesh': {'cells': 16, 'refinements': 2},
                             'time': {'max_steps': 4}, 'solver': {'velocity_preconditioner': vpc,
                                                                  'coupled': coupled},
                             'output': {'directory': str(tmp_path / vpc), 'format': 'none'}})
        c['name'] = 'c'
        res[vpc] = models.run(c, verbose=False).diagnostics
    assert res['gmg']['mesh_refinements'] == 2
    assert res['gmg']['Nu'] == pytest.approx(res['auto']['Nu'], rel=1e-6)
    assert res['gmg']['Vrms'] == pytest.approx(res['auto']['Vrms'], rel=1e-6)


MPI_RUN = r'''
import json, sys
from deepearth.cli import main
sys.exit(main(sys.argv[1:]))
'''


@pytest.mark.parametrize('partitioning', ['distributed', 'replicated'])
def test_cli_convection_mpi_matches_serial(tmp_path, partitioning):
    """3 processes, restarted from a serial checkpoint: the same state as the
    serial run (a checkpoint can be read by any number of processes)."""
    tpl = os.path.join(ROOT, 'deepearth', 'templates', 'blankenbach_1a.yaml')
    common = ['-q', '-s', 'mesh.cells=8', '-s', 'checkpoint.every=3', '-s', 'checkpoint.keep=0']
    assert _cli(['run', tpl, '-s', f'output.directory={tmp_path / "s"}', '-s', 'time.max_steps=8']
                + common) == 0
    script = tmp_path / 'run.py'
    script.write_text(MPI_RUN)
    ck = tmp_path / 's' / 'checkpoints' / 'blankenbach_1a_000003.json'
    _mpi(3, [str(script), 'run', tpl, '-s', f'output.directory={tmp_path / "p"}', '-s', 'time.max_steps=8',
             '-s', f'checkpoint.restart={ck}', '-s', f'mesh.partitioning={partitioning}'] + common)
    d = {}
    for k in ('s', 'p'):
        with open(tmp_path / k / 'blankenbach_1a_diagnostics.json') as f:
            d[k] = json.load(f)['diagnostics']
    assert d['p']['partitioning'] == partitioning and d['p']['steps'] == 8
    assert d['p']['time'] == pytest.approx(d['s']['time'], rel=1e-10)
    assert d['p']['Nu'] == pytest.approx(d['s']['Nu'], rel=1e-8)
    assert d['p']['Vrms'] == pytest.approx(d['s']['Vrms'], rel=1e-8)
    assert os.path.exists(tmp_path / 'p' / 'blankenbach_1a.xdmf')
