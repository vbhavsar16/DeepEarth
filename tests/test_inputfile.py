"""Input files (deepearth.params), the DeepEarth command (deepearth.cli) and output (deepearth.output)."""
import json
import os

import numpy as np
import pytest
import yaml

from deepearth import params, cli
from deepearth.params import InputError, validate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _errors(cfg):
    with pytest.raises(InputError) as e:
        validate(cfg)
    return e.value.errors


# ---- validation -------------------------------------------------------------
def test_defaults_filled_and_yaml_floats():
    c = validate({'model': 'kinematic_slab',
                  'rheology': {'law': 'dislocation', 'prefactor': '28968.6', 'activation_energy': '540e3',
                               'stress_exponent': 3.5, 'max_viscosity': '1e25'}})
    assert c['mesh'] == {'element_size': 1.0, 'refinements': 0, 'element': 'p2p1', 'partitioning': 'auto'}
    assert c['rheology']['activation_energy'] == 540e3        # '540e3' is a string in YAML 1.1
    assert c['solver']['nonlinear'] == 'auto'
    assert 'box' not in c and 'cells' not in c['mesh']        # only what this model uses


def test_all_errors_reported_with_suggestions():
    errs = _errors({'model': 'box', 'solvr': {}, 'mesh': {'cell': 8, 'element_size': 2},
                    'solver': {'nonlinear': 'newtn', 'linear_rtol': -1, 'stokes': 3},
                    'rheology': {'law': 'dislocaton'}})
    text = '\n'.join(errs)
    assert len(errs) == 7
    assert "solvr: unknown section; did you mean 'solver'?" in text
    assert "mesh.cell: unknown parameter; did you mean 'cells'?" in text
    assert 'mesh.element_size: not used by model box' in text
    assert "did you mean 'newton'?" in text
    assert 'solver.linear_rtol: must be > 0' in text
    assert 'solver.stokes: expected a string' in text
    assert "did you mean 'dislocation'?" in text


def test_model_and_law_errors():
    assert 'model: missing' in _errors({})[0]
    assert "did you mean 'box'?" in _errors({'model': 'bx'})[0]
    errs = _errors({'model': 'box', 'rheology': {'law': 'dislocation', 'prefactor': 1.0, 'n': 3}})
    assert any('rheology.n: not a parameter of law dislocation' in e for e in errs)
    assert any('rheology.activation_energy: required' in e for e in errs)
    errs = _errors({'model': 'box', 'rheology': {'law': 'composite', 'components': [
        {'law': 'constant', 'viscosity': 1}, {'law': 'diffusion', 'prefactor': -1, 'activation_energy': 0}]}})
    assert errs == ['rheology.components[1].prefactor: must be > 0, got -1.0']
    errs = _errors({'model': 'kinematic_slab', 'geometry': {'decoupling_depth': 60.0}})
    assert errs[0].startswith('geometry: need 0 < upper_crust_base')
    assert 'section not used by model solcx' in _errors({'model': 'solcx', 'thermal': {}})[0]


def test_strain_rate_dependence():
    sd = params.strain_rate_dependent
    assert not sd({'law': 'exponential'})
    assert sd({'law': 'composite', 'components': [{'law': 'diffusion'}, {'law': 'dislocation'}]})


def test_rheology_from_config_matches_benchmark_law():
    from deepearth import rheology as R
    from deepearth.benchmarks.wvk2023 import PARAMS as p
    c = validate(yaml.safe_load(open(os.path.join(ROOT, 'deepearth/templates/wvk2023_case2.yaml'))))
    law = R.from_config(c['rheology'])
    ref = R.Composite(R.Dislocation(p['A_disl'], p['E_disl'], p['n_disl']), R.Constant(p['eta_max']))
    T, e = np.linspace(600, 1700, 7), np.logspace(-16, -12, 7)
    for a, b in zip(law(T, e), ref(T, e)):
        assert np.allclose(a, b)


def test_templates_validate_and_reference_is_current():
    for name in cli._templates():
        with open(os.path.join(cli.TEMPLATES, name + '.yaml')) as f:
            validate(yaml.safe_load(f), name)
    with open(os.path.join(ROOT, 'docs', 'parameters.md')) as f:
        assert f.read() == params.reference_markdown(), \
            'docs/parameters.md is stale: run  python -m deepearth params --markdown > docs/parameters.md'


def test_override_and_load(tmp_path):
    p = tmp_path / 'm.yaml'
    p.write_text('model: box\nmesh: {cells: 8}\n')
    c = params.load(str(p), ['mesh.cells=4', 'solver.stokes=direct', 'rheology.law=constant',
                             'rheology.viscosity=2'])
    assert c['name'] == 'm' and c['mesh']['cells'] == 4 and c['rheology']['viscosity'] == 2.0
    with pytest.raises(InputError):
        params.load(str(p), ['mesh.cells'])


# ---- runs through the command line ------------------------------------------
def _run(tmp_path, template, *sets, fmt='xdmf'):
    out = tmp_path / template
    args = ['run', os.path.join(cli.TEMPLATES, template + '.yaml'), '-q', '-s', f'output.directory={out}',
            '-s', f'output.format={fmt}'] + [a for s in sets for a in ('-s', s)]
    assert cli.main(args) == 0
    with open(out / f'{template}_diagnostics.json') as f:
        res = json.load(f)
    # the written input reproduces the run's configuration
    again = params.load(str(out / f'{template}_input.yaml'))
    assert again == res['provenance']['input']
    return out, res['diagnostics'], res['provenance']


def test_cli_box_isoviscous_matches_exact(tmp_path):
    _, d, prov = _run(tmp_path, 'box_isoviscous', 'mesh.cells=16')
    assert d['velocity_error'] < 1e-4
    assert prov['input']['model'] == 'box' and prov['deepearth_version']


def test_cli_box_q2_and_scaled_viscosity(tmp_path):
    _, d, _ = _run(tmp_path, 'box_isoviscous', 'mesh.cells=16', 'mesh.element=q2q1', 'rheology.viscosity=10')
    assert d['velocity_error'] < 1e-4                   # exact solution scaled by 1/viscosity


def test_cli_box_powerlaw_newton(tmp_path):
    _, d, _ = _run(tmp_path, 'box_powerlaw', 'mesh.cells=8')
    assert d['nonlinear']['F_rel'] < 1e-8 and not d['nonlinear']['fallback']


def test_cli_wvk2023_case1(tmp_path):
    out, d, _ = _run(tmp_path, 'wvk2023_case1', 'mesh.element_size=4')
    from deepearth.benchmarks.wvk2023 import REFERENCE
    assert abs(d['Ts'] - REFERENCE[1]['Ts']) < 2.0      # coarse mesh (4 km)
    h5py = pytest.importorskip('h5py')
    with h5py.File(out / 'wvk2023_case1.h5') as h5:
        prov = json.loads(h5.attrs['provenance'])
        assert prov['input']['mesh']['element_size'] == 4.0
        T = h5['domain/point/temperature'][()]
        assert T.max() == pytest.approx(1350, abs=10)
        assert h5['domain/topology'].shape[1] == 6
        y = h5['domain/geometry'][:, 1]
        assert y.max() == 0 and y.min() == -200           # depth written as y = -depth
    xdmf = (out / 'wvk2023_case1.xdmf').read_text()
    assert 'Triangle_6' in xdmf and 'Name="viscosity"' in xdmf


def test_vtu_output(tmp_path):
    out, _, _ = _run(tmp_path, 'box_isoviscous', 'mesh.cells=4', fmt='vtu')
    import xml.etree.ElementTree as ET
    root = ET.parse(out / 'box_isoviscous_box.vtu').getroot()
    piece = root.find('UnstructuredGrid/Piece')
    assert piece.get('NumberOfCells') == '32'
    names = [a.get('Name') for a in piece.iter('DataArray')]
    assert {'velocity', 'pressure', 'temperature', 'viscosity'} <= set(names)


def test_cli_check_and_errors(tmp_path, capsys):
    bad = tmp_path / 'bad.yaml'
    bad.write_text('model: box\nmesh: {cels: 8}\n')
    assert cli.main(['check', str(bad)]) == 2
    assert "did you mean 'cells'?" in capsys.readouterr().err
    assert cli.main(['check', os.path.join(cli.TEMPLATES, 'solcx.yaml')]) == 0
    assert cli.main(['template']) == 0 and 'wvk2023_case2' in capsys.readouterr().out


def test_petsc_options_split():
    mine, petsc = cli._split_petsc(['run', 'a.yaml', '-s', 'mesh.cells=4', '-stokes_ksp_monitor',
                                    '-ksp_rtol', '1e-9', '-q', '--set', 'x.y=1'])
    assert mine == ['run', 'a.yaml', '-s', 'mesh.cells=4', '-q', '--set', 'x.y=1']
    assert petsc == ['-stokes_ksp_monitor', '-ksp_rtol', '1e-9']


def test_mpi_run_matches_serial(tmp_path):
    """The same input on 2 MPI processes gives the serial answer (box, iterative solver)."""
    import shutil
    import subprocess
    import sys
    mpiexec = shutil.which('mpiexec') or shutil.which('mpirun')
    if mpiexec is None:
        pytest.skip('no mpiexec')
    # Open MPI: allow root (containers) and more processes than cores (small CI runners)
    env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT='1', OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1',
               OMPI_MCA_rmaps_base_oversubscribe='1', PRTE_MCA_rmaps_default_mapping_policy=':oversubscribe',
               PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''))
    res = {}
    for n in (1, 2):
        out = tmp_path / f'np{n}'
        cmd = [mpiexec, '-n', str(n), sys.executable, '-m', 'deepearth', 'run',
               os.path.join(cli.TEMPLATES, 'box_isoviscous.yaml'), '-q', '-s', 'mesh.cells=16',
               '-s', 'solver.stokes=iterative', '-s', 'solver.linear_rtol=1e-10', '-s', f'output.directory={out}',
               '-s', 'output.format=none']
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-2000:]
        with open(out / 'box_isoviscous_diagnostics.json') as f:
            res[n] = json.load(f)['diagnostics']
    assert res[2]['processes'] == 2
    assert res[2]['vrms'] == pytest.approx(res[1]['vrms'], rel=1e-8)
    assert res[2]['velocity_error'] == pytest.approx(res[1]['velocity_error'], rel=1e-4)


def test_cli_solkz_runs(tmp_path):
    _, d, _ = _run(tmp_path, 'solkz', 'mesh.cells=8', fmt='none')
    assert d['ndof'] > 0
    if d['velocity_error'] is not None:                 # analytic library available
        assert d['velocity_error'] < 0.1               # 8 cells: about 8 %


def test_cli_solcx_runs(tmp_path):
    _, d, _ = _run(tmp_path, 'solcx', 'mesh.cells=8', fmt='none')
    assert d['ndof'] > 0
    if d['velocity_error'] is not None:                 # analytic library available
        assert d['velocity_error'] < 1e-2
