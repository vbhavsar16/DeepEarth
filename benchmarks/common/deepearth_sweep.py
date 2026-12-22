"""deepearth side of the code comparison (CitcomCU, ASPECT): time to solution and
relative L2 velocity error for the four box problems.

usage: [mpirun -np P] python deepearth_sweep.py <iso|tdep|sdepv|solcx> 8,16,32,64 [key=value ...]
  iso/tdep/solcx (MPI-parallel Stokes): solver=auto|direct|iterative, element=p2|q2, device=cpu|cuda|hip|kokkos,
         assembly=auto|host|device, ltol=1e-8,
         velocity_pc=hypre|gmg|gamg|..., schur_pc=hypre|jacobi|lu|..., krylov=fgmres|gcr
  sdepv (serial coupled SNES): method=newton|picard-newton|picard rtol=1e-8
         linear=auto|block-direct|direct|block-iterative|iterative
         mesh=distributed|replicated (default: distributed with several processes)
         resolve=1|0: also time a second solve with new viscosity values (t_resolve)
  any:   repeat=3 (best of N timings), skip=done.jsonl (leave out runs already in that file),
         out=file.jsonl (also append each result line to that file)
Needs DEEPEARTH_REF for tdep/sdepv (reference made with `ref` as first n list entry
prefix, e.g. `python deepearth_sweep.py tdep ref256`), DEEPEARTH_SOLCX_LIB for solcx.
Prints one JSON object per run."""
import json, os, sys, time
import petsc4py
petsc4py.init(sys.argv[:1])
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l2err import reference, deepearth_error
from deepearth.benchmarks import freeslip_box as fb, solcx
from deepearth import rheology as R

case, ns = sys.argv[1], sys.argv[2]
kw = KW = dict(a.split('=', 1) for a in sys.argv[3:])
from petsc4py import PETSc
# mesh=distributed (default with several processes): each process holds only
# its part of the mesh; mesh=replicated: every process holds the whole mesh
MESH = KW.get('mesh', 'distributed' if PETSc.COMM_WORLD.getSize() > 1 else 'replicated')
E, SDEPV = np.log(1e4), R.CitcomSDEPV(R.Constant(1.0), 100.0, 3.0)


def tdep_eta(X, Z, A=0.1):
    T = np.maximum(0, 1 - Z + A * np.sin(np.pi * Z) * np.cos(np.pi * X))
    return np.exp(E * (1 - T))


def linear(n):
    """iso / tdep / solcx with the MPI-parallel Stokes solver."""
    from deepearth.parallel import ParallelStokesProblem
    from deepearth.gmg import structured_hierarchy
    from deepearth.quad import structured_quad_mesh
    t0 = time.perf_counter()
    gmg = KW.get('velocity_pc') == 'gmg'
    comm = PETSc.COMM_WORLD
    nc, k = n, 0
    while nc % 2 == 0 and nc // 2 >= 4 and 2 * (nc // 2) ** 2 >= 16 * comm.getSize():
        nc, k = nc // 2, k + 1
    if MESH == 'distributed' and k > 0:
        # every process builds only its part: a coarse mesh on process 0 is
        # distributed and refined in parallel (as the deepearth command does)
        from deepearth.distributed import DistributedMesh
        el = 'q2q1' if KW.get('element', 'p2') == 'q2' else 'p2p1'
        dist = DistributedMesh.from_tagged(fb.tagged_box(nc, el) if comm.getRank() == 0 else None, k, comm,
                                           regions={'box': 0}, boundary_names=['left', 'right', 'bottom', 'top'])
        m, H, src = dist.mesh, (dist.levels if gmg else None), dist
    else:
        mk = structured_quad_mesh if KW.get('element', 'p2') == 'q2' else fb.structured_mesh
        H = structured_hierarchy(n, mk) if gmg else None
        m = H[-1] if H else mk(n)
        src, dist = m, None
    x, z = m.x[:, 0], m.x[:, 1]
    st = ParallelStokesProblem(src, hierarchy=H, device=KW.get('device'), assembly=KW.get('assembly'))
    st.set_velocity_component_bc(np.nonzero((x < 1e-12) | (x > 1 - 1e-12))[0], 0, 0.0)
    st.set_velocity_component_bc(np.nonzero((z < 1e-12) | (z > 1 - 1e-12))[0], 1, 0.0)
    st.set_pressure_bc(0, 0.0)
    X, Z = m.xq[..., 0], m.xq[..., 1]
    if case == 'iso':
        eta, f = np.ones_like(X), 1e4 * np.sin(np.pi * Z) * np.cos(np.pi * X)
    elif case == 'tdep':
        eta, f = tdep_eta(X, Z), 1e4 * 0.1 * np.sin(np.pi * Z) * np.cos(np.pi * X)
    else:
        eta = np.where(X.mean(1, keepdims=True) < 0.5, 1.0, 1e6) * np.ones_like(X)
        f = np.sin(np.pi * Z) * np.cos(np.pi * X)
    f = np.stack([np.zeros_like(X), f], -1)
    t1 = time.perf_counter()
    kw = {k: v for k, v in KW.items() if k in ('velocity_pc', 'schur_pc', 'krylov')}
    if 'ltol' in KW:                      # Krylov rtol (ASPECT's "Linear solver tolerance")
        kw['rtol'] = float(KW['ltol'])
    u, p = st.solve(eta, f, solver=KW.get('solver', 'auto'), **kw)
    t2 = time.perf_counter()
    # Assemble once more into the same matrices, as every later Picard/Newton
    # iteration or time step does: values only, the sparsity pattern, matrix
    # creation and (on a GPU) the device copies are done by the first assembly.
    t3 = time.perf_counter()
    b = st.assemble(eta, f)[2]
    t_re = time.perf_counter() - t3
    b.destroy()
    # A second solve of the same problem with new viscosity values, as each
    # Picard/Newton iteration or time step does: the matrices, their device
    # copies, the multigrid transfer operators and every symbolic product
    # are kept, only values are recomputed (resolve=0 to skip).
    t_res = None
    if KW.get('resolve', '1') != '0':
        t4 = time.perf_counter()
        st.solve(eta * 1.5, f, solver=KW.get('solver', 'auto'), **kw)
        t_res = time.perf_counter() - t4
    return dict(mesh=m, dist=dist, u=u, ndof=st.ndof, t_setup=t1 - t0, t_solve=t2 - t1, its=st.last_its,
                solver=st.last_solver, np=st.size, t_assemble=st.t_assemble, t_ksp=st.t_ksp,
                t_reassemble=t_re, t_resolve=t_res, its_resolve=st.last_its if t_res else None)


def solve(n, rtol=None):
    if case in ('iso', 'tdep', 'solcx'):
        r = linear(n)
    elif case == 'sdepv':
        r = fb.run_nonlinear(n, lambda T, e: SDEPV(T + 273.0, e), method=kw.get('method', 'newton'),
                             rtol=float(rtol or kw.get('rtol', 1e-8)),
                             linear_solver=kw.get('linear', 'block-direct'))
    return r


if ns.startswith('ref'):
    r = solve(int(ns[3:]), rtol=1e-11)
    m = r['mesh']
    np.savez(os.environ['DEEPEARTH_REF'], x=m.x, cells=m.cells, nv=m.nv, u=r['u'])
    print('reference written', os.environ['DEEPEARTH_REF'], r['t_solve'])  # serial only
    sys.exit()

ref = reference(case) if case in ('iso', 'solcx') or os.environ.get('DEEPEARTH_REF', 'none') != 'none' else None
from petsc4py import PETSc


def _done(n):
    """True if ``skip=<file.jsonl>`` already holds this run (resuming a sweep)."""
    if 'skip' not in KW or not os.path.exists(KW['skip']):
        return False
    want = dict(case=case, n=n, element=KW.get('element', 'p2'), velocity_pc=KW.get('velocity_pc', 'auto'),
                device=KW.get('device', 'cpu'), assembly=KW.get('assembly', 'auto'), np=PETSc.COMM_WORLD.getSize())
    with open(KW['skip']) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if all(r.get(k) == v for k, v in want.items()):
                return True
    return False


todo = [n for n in (int(a) for a in ns.split(',')) if not _done(n)]
if PETSc.COMM_WORLD.getRank() == 0 and len(todo) < len(ns.split(',')):
    print(f'already in {KW["skip"]}, skipped: n =', sorted(set(int(a) for a in ns.split(',')) - set(todo)),
          file=sys.stderr, flush=True)
if todo:
    solve(4)                                       # warm-up: imports, MUMPS
for n in todo:
    best = None
    for _ in range(int(kw.get('repeat', 1))):
        r = solve(n)
        best = r if best is None or r['t_solve'] < best['t_solve'] else best
    out = dict(code='deepearth', case=case, n=n, element=KW.get('element', 'p2'),
               velocity_pc=KW.get('velocity_pc', 'auto'), device=KW.get('device', 'cpu'),
               assembly=KW.get('assembly', 'auto'), ndof=int(best['ndof']), t_solve=round(best['t_solve'], 4),
               err_L2=deepearth_error(best['mesh'], best['u'], ref, best.get('dist')) if ref else None)
    if case in ('iso', 'tdep', 'solcx'):
        out['mesh'] = MESH
    for k in ('its', 'solver', 'np', 't_assemble', 't_ksp', 't_reassemble', 't_resolve', 'its_resolve'):
        if best.get(k) is not None:
            out[k] = round(best[k], 4) if isinstance(best[k], float) else best[k]
    if 'stats' in best:
        out.update(method=kw.get('method', 'newton'), rtol=float(kw.get('rtol', 1e-8)),
                   picard=best['stats']['picard_its'], newton=best['stats']['newton_its'])
    if PETSc.COMM_WORLD.getRank() == 0:
        print(json.dumps(out), flush=True)
        if 'out' in KW:
            with open(KW['out'], 'a') as fh:
                fh.write(json.dumps(out) + '\n')
