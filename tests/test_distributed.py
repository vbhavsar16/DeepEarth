"""Distributed meshes (deepearth.distributed): every answer must equal the serial one."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mpi(n, args, timeout=600):
    """Run ``python args...`` on n MPI processes; returns stdout."""
    mpiexec = shutil.which('mpiexec') or shutil.which('mpirun')
    if mpiexec is None:
        pytest.skip('no mpiexec')
    # Open MPI: allow root (containers) and more processes than cores (small CI runners)
    env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT='1', OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1',
               OMPI_MCA_rmaps_base_oversubscribe='1', PRTE_MCA_rmaps_default_mapping_policy=':oversubscribe',
               PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''))
    r = subprocess.run([mpiexec, '-n', str(n), sys.executable] + list(args), env=env, capture_output=True,
                       text=True, timeout=timeout)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


def test_distributed_quad_mesh_one_process():
    from deepearth.benchmarks.freeslip_box import tagged_box
    from deepearth.distributed import DistributedMesh
    from deepearth.quad import structured_quad_mesh
    d = DistributedMesh.from_tagged(tagged_box(4, 'q2q1'), nref=2)
    ref = structured_quad_mesh(16)
    assert d.quads and d.nn_global == ref.nn and d.nv_global == ref.nv
    assert d.integrate(np.ones_like(d.mesh.wdet)) == pytest.approx(1.0, rel=1e-12)
    assert np.allclose(d.sum_owned_nodes(d.mesh.x), ref.x.sum(0))
    assert d.evaluate(d.mesh.x[:, 0] ** 2 * d.mesh.x[:, 1] ** 2, [[0.3, 0.7]])[0] == pytest.approx(0.0441)


def test_distributed_mesh_one_process():
    from deepearth.benchmarks.freeslip_box import structured_mesh, tagged_box
    from deepearth.distributed import DistributedMesh
    d = DistributedMesh.from_tagged(tagged_box(4), nref=2)
    ref = structured_mesh(16)
    assert d.nn_global == ref.nn and d.nv_global == ref.nv
    assert [lv.mesh.ne for lv in d.levels] == [32, 128, 512]
    assert d.integrate(np.ones_like(d.mesh.wdet)) == pytest.approx(1.0, rel=1e-12)
    assert np.allclose(d.sum_owned_nodes(d.mesh.x), ref.x.sum(0))
    assert len(d.tm.boundary_nodes('left')) == 33


# Run on 3 processes: mesh numbering, Stokes (direct and multigrid on the
# distributed levels) and the coupled nonlinear solver; prints JSON.
SCRIPT = r'''
import json, sys, numpy as np
import petsc4py; petsc4py.init(sys.argv)
from petsc4py import PETSc
from deepearth.benchmarks.freeslip_box import tagged_box, exact
from deepearth.distributed import DistributedMesh, allreduce_sum
from deepearth.parallel import ParallelStokesProblem
from deepearth.coupled import SteadyCoupledProblem
comm = PETSc.COMM_WORLD
d = DistributedMesh.from_tagged(tagged_box(4) if comm.rank == 0 else None, nref=2)
m = d.mesh
out = dict(nn=d.nn_global, sumx=d.sum_owned_nodes(m.x).tolist(), area=d.integrate(np.ones_like(m.wdet)),
           x200=float(d.evaluate(m.x[:, 0] ** 2, [[0.3, 0.7]])[0]))
X, Z = m.xq[..., 0], m.xq[..., 1]
f = np.stack([np.zeros_like(X), 1e4 * np.sin(np.pi * Z) * np.cos(np.pi * X)], -1)
ue, we = exact(m.x[:, 0], m.x[:, 1])
for name, kw, H in (('direct', dict(solver='direct'), None),
                    ('gmg', dict(solver='iterative', velocity_pc='gmg', rtol=1e-10), d.levels)):
    st = ParallelStokesProblem(d, hierarchy=H)
    for b, comp in (('left', 0), ('right', 0), ('bottom', 1), ('top', 1)):
        st.set_velocity_component_bc(d.tm.boundary_nodes(b), comp, 0.0)
    st.pin_pressure((0.0, 0.0), 0.0)
    u, p = st.solve(np.ones_like(X), f, **kw)
    s = d.sum_owned_nodes(np.column_stack([(u[:, 0] - ue) ** 2 + (u[:, 1] - we) ** 2, ue ** 2 + we ** 2]))
    ov = d.owned_node[:m.nv]
    out[name] = float(np.sqrt(s[0] / s[1]))
    out[name + '_p'] = float(allreduce_sum([np.sum((p * (1 + m.x[:m.nv, 0]))[ov])], comm)[0])
# coupled: power-law viscosity, T prescribed
m.parent_cells = np.arange(m.ne)
x, z = m.x[:, 0], m.x[:, 1]
T = 1 - z + 0.1 * np.sin(np.pi * z) * np.cos(np.pi * x)
def visc(Tq, e):
    eta = (np.maximum(e, 1e-12) / 100.0) ** (-2 / 3)
    eta = 1 / (1 / eta + 1e-3)
    return eta, -2 / 3 * (1 - eta * 1e-3), 0 * eta
one = np.ones_like(m.wdet)
cp = SteadyCoupledProblem(m, m, np.arange(m.nn), visc, one, one, 0 * one, np.zeros((m.ne, 6, 2)),
                          buoyancy=(1e4, (0.0, 1.0)), dist=d)
for b, comp in (('left', 0), ('right', 0), ('bottom', 1), ('top', 1)):
    nb = d.tm.boundary_nodes(b)
    cp._add_bc(2 * nb + comp, np.zeros(len(nb)))
cp.pin_pressure(point=(0.0, 0.0))
cp.set_temperature_bc(np.arange(m.nn), T)
x0 = np.zeros(cp.n)
x0[cp.offT:] = T
for lin in ('block-direct', 'block-iterative'):
    u, p, _ = cp.split(cp.solve(x0, rtol=1e-10, linear_solver=lin))
    out['coupled_' + lin] = float(np.sqrt(d.integrate(np.sum(m.at_quad(u) ** 2, -1))))
if comm.rank == 0:
    print('RESULT ' + json.dumps(out))
'''


def test_distributed_solvers_match_serial(tmp_path):
    from deepearth.benchmarks.freeslip_box import run, run_nonlinear, structured_mesh
    script = tmp_path / 'dist.py'
    script.write_text(SCRIPT)
    line = [s for s in _mpi(3, [str(script)]).splitlines() if s.startswith('RESULT ')][0]
    r = json.loads(line[7:])
    ref = structured_mesh(16)
    assert r['nn'] == ref.nn
    assert np.allclose(r['sumx'], ref.x.sum(0))
    assert r['area'] == pytest.approx(1.0, rel=1e-12)
    assert r['x200'] == pytest.approx(0.09, rel=1e-12)           # P2 is exact for x^2
    serial = run(16)['err']
    assert r['direct'] == pytest.approx(serial, rel=1e-8)
    assert r['gmg'] == pytest.approx(serial, rel=1e-5)
    assert r['gmg_p'] == pytest.approx(r['direct_p'], rel=1e-6)

    def law(T, e):
        eta = (np.maximum(e, 1e-12) / 100.0) ** (-2 / 3)
        eta = 1 / (1 / eta + 1e-3)
        return eta, -2 / 3 * (1 - eta * 1e-3), 0 * eta
    s = run_nonlinear(16, law, A=0.1, rtol=1e-10)
    m = s['mesh']
    vrms = np.sqrt(m.integrate(np.sum(m.at_quad(s['u']) ** 2, -1)))
    assert r['coupled_block-direct'] == pytest.approx(vrms, rel=1e-9)
    assert r['coupled_block-iterative'] == pytest.approx(vrms, rel=1e-6)


@pytest.mark.parametrize('template, sets, keys', [
    ('box_powerlaw.yaml', ['mesh.cells=16'], ['vrms']),
    ('wvk2023_case1.yaml', ['mesh.element_size=8', 'mesh.refinements=1'], ['T200_100', 'Ts', 'Tw', 'Vrms']),
    ('box_isoviscous.yaml', ['mesh.cells=16', 'mesh.element=q2q1'], ['vrms', 'velocity_error']),
    ('box_powerlaw.yaml', ['mesh.cells=8', 'mesh.element=q2q1'], ['vrms']),
    ('wvk2023_case2.yaml', ['mesh.element_size=8', 'mesh.refinements=1', 'solver.nonlinear=picard-split',
                            'solver.nonlinear_rtol=1e-6'], ['T200_100', 'Ts', 'Tw', 'Vrms']),
    # quadrilaterals for the subduction model (gmsh recombination + DMPlex refinement)
    ('wvk2023_case1.yaml', ['mesh.element_size=8', 'mesh.refinements=1', 'mesh.element=q2q1'],
     ['T200_100', 'Ts', 'Tw', 'Vrms']),
    # geometric multigrid and the fully iterative preset inside the coupled solver
    ('box_powerlaw.yaml', ['mesh.cells=16', 'solver.coupled=block-iterative',
                           'solver.velocity_preconditioner=gmg'], ['vrms']),
    ('box_powerlaw.yaml', ['mesh.cells=16', 'solver.coupled=iterative'], ['vrms']),
    # every process holds the whole mesh (DistributedMesh.from_replicated)
    ('box_powerlaw.yaml', ['mesh.cells=16', 'mesh.partitioning=replicated', 'solver.coupled=block-iterative',
                           'solver.velocity_preconditioner=gmg'], ['vrms']),
    ('wvk2023_case2.yaml', ['mesh.element_size=8', 'mesh.refinements=1', 'mesh.partitioning=replicated',
                            'mesh.element=q2q1'], ['T200_100', 'Ts', 'Tw', 'Vrms']),
])
def test_cli_distributed_matches_serial(tmp_path, template, sets, keys):
    from deepearth import cli
    pytest.importorskip('h5py')
    res = {}
    for n in (1, 3):
        out = tmp_path / f'np{n}'
        args = ['-m', 'deepearth', 'run', os.path.join(cli.TEMPLATES, template), '-q', '-s', f'output.directory={out}']
        for s in sets:
            args += ['-s', s]
        _mpi(n, args)
        name = os.path.splitext(template)[0]
        with open(out / f'{name}_diagnostics.json') as f:
            res[n] = json.load(f)['diagnostics']
        if n == 3:                       # one HDF5 piece per process + one XDMF index
            assert sorted(p.name for p in out.glob('*.h5')) == [f'{name}_p{r:04d}.h5' for r in range(3)]
            assert (out / f'{name}.xdmf').read_text().count('Uniform') >= 3
    for k in keys:
        assert res[3][k] == pytest.approx(res[1][k], rel=1e-8), k


def test_coupled_q2_converges():
    """The coupled solver on Q2-Q1 quads: exact-solution error falls ~h^4 (nodal),
    and a power-law box agrees with P2-P1."""
    from deepearth.benchmarks.freeslip_box import exact, run_nonlinear

    def iso(T, e):
        return np.ones_like(T), 0 * T, 0 * T

    def pl(T, e):
        eta = 1 / (1 / (np.maximum(e, 1e-12) / 100.0) ** (-2 / 3) + 1e-3)
        return eta, -2 / 3 * (1 - eta * 1e-3), 0 * eta
    errs = []
    for n in (8, 16):
        r = run_nonlinear(n, iso, A=1.0, rtol=1e-10, element='q2q1')
        m, u = r['mesh'], r['u']
        ue, we = exact(m.x[:, 0], m.x[:, 1])
        errs.append(np.sqrt(np.sum((u[:, 0] - ue) ** 2 + (u[:, 1] - we) ** 2) / np.sum(ue ** 2 + we ** 2)))
    assert errs[1] < errs[0] / 12
    v = {}
    for el in ('p2p1', 'q2q1'):
        r = run_nonlinear(16, pl, A=0.1, rtol=1e-10, element=el)
        m = r['mesh']
        v[el] = np.sqrt(m.integrate(np.sum(m.at_quad(r['u']) ** 2, -1)))
    assert v['q2q1'] == pytest.approx(v['p2p1'], rel=1e-3)
