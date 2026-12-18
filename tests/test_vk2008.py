"""van Keken et al. (2008) subduction benchmark on a coarse (2 km) mesh:
within 1.5 deg C of every published code (PGC, UM, WHOI) at the finest
resolution they report (except UM's case 1a wedge value, see
docs/benchmarks.md)."""
import json

import pytest

from test_distributed import _mpi


def _check(case, d, tol=1.5):
    from deepearth.benchmarks.vk2008 import PUBLISHED
    for k, key in enumerate(('T_11_11', 'T_slab', 'T_wedge')):
        ref = [v[k] for code, v in PUBLISHED[case].items() if not (case == '1a' and code == 'UM' and k == 2)]
        assert min(ref) - tol <= d[key] <= max(ref) + tol, (case, key, d[key], ref)


@pytest.mark.parametrize('case', ['1a', '1c', '2a'])
def test_vk2008(case):
    from deepearth.benchmarks.vk2008 import VanKeken2008
    _check(case, VanKeken2008(case, fm=2.0, verbose=False).run())


def test_vk2008_quads():
    from deepearth.benchmarks.vk2008 import VanKeken2008
    _check('1c', VanKeken2008('1c', fm=2.0, verbose=False, element='q2q1').run())


SCRIPT = r'''
import json, sys
import petsc4py; petsc4py.init(sys.argv)
from petsc4py import PETSc
from deepearth.benchmarks.vk2008 import VanKeken2008
d = VanKeken2008(sys.argv[1], fm=4.0, verbose=False, nref=1, distributed=True).run()
if PETSc.COMM_WORLD.getRank() == 0:
    print('RESULT ' + json.dumps(d))
'''


def test_vk2008_mpi_matches_serial(tmp_path):
    """Case 2b (dislocation creep) on 3 processes, distributed mesh (built
    at 4 km and refined once in parallel), equals the serial run."""
    from deepearth.benchmarks.vk2008 import VanKeken2008
    serial = VanKeken2008('2b', fm=4.0, verbose=False, nref=1).run()
    f = tmp_path / 'vk.py'
    f.write_text(SCRIPT)
    out = _mpi(3, [str(f), '2b'])
    par = json.loads(out.split('RESULT ', 1)[1].splitlines()[0])
    for k in ('T_11_11', 'T_slab', 'T_wedge'):
        assert par[k] == pytest.approx(serial[k], rel=1e-7)
    assert par['T_ndof'] == serial['T_ndof']


def test_vk2008_input_file(tmp_path):
    import json
    import os
    from deepearth.cli import TEMPLATES, main
    assert main(['run', os.path.join(TEMPLATES, 'vk2008_1c.yaml'), '-q', '-s', 'mesh.element_size=4',
                 '-s', f'output.directory={tmp_path}']) == 0
    with open(tmp_path / 'vk2008_1c_diagnostics.json') as f:
        d = json.load(f)['diagnostics']
    assert set(d['published']) == {'PGC', 'UM', 'WHOI'}
    for k in ('T_11_11', 'T_slab', 'T_wedge'):
        assert abs(d[k] - d['published']['UM'][k]) < 5.0          # 4 km mesh
    assert os.path.exists(tmp_path / 'vk2008_1c.xdmf')
