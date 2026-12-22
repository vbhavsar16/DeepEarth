"""One distributed 3D Stokes solve, timed, for strong and weak scaling runs.

Free-slip box [0, a] x [0, b] x [0, 1] of Q2-Q1 hexahedra, buoyancy
Ra sin(pi z) cos(pi x / a) cos(pi y / b), solved with FGMRES + Schur
fieldsplit and velocity geometric multigrid (the defaults of
deepearth.stokes3d).  The box is split over the MPI processes by
deepearth.hexdist.

usage: [mpirun -np P] python stokes3d_scaling.py NX,NY,NZ [key=value ...]
  contrast=1      viscosity jump: eta = contrast for x > a/2, 1 elsewhere (1: isoviscous)
  a=1 b=1         box lengths in x and y (z is 1)
  rtol=1e-8       Krylov tolerance
  schur_pc=hypre  PC of the Schur preconditioner Mp/eta
  repeat=2        timed solves (the best is reported; the first includes setup)
  out=file.jsonl  also append the result line to that file
Prints one JSON object (rank 0): sizes, process grid, times, iterations."""
import json
import os
import socket
import sys
import time

import petsc4py
petsc4py.init(sys.argv[:1])
import numpy as np
from petsc4py import PETSc

from deepearth import hexdist
from deepearth.stokes3d import StokesProblem3D

n = tuple(int(v) for v in sys.argv[1].split(','))
if len(n) == 1:
    n = n * 3
KW = dict(a.split('=', 1) for a in sys.argv[2:])
a, b = float(KW.get('a', 1.0)), float(KW.get('b', 1.0))
contrast = float(KW.get('contrast', 1.0))
rtol = float(KW.get('rtol', 1e-8))
repeat = int(KW.get('repeat', 2))
comm = PETSc.COMM_WORLD
size, rank = comm.getSize(), comm.getRank()


def barrier_time():
    comm.barrier()
    return time.perf_counter()


t0 = barrier_time()
hier, m = hexdist.distribute(n, (a, b, 1.0), comm, coarsest=2)
st = StokesProblem3D(m)
st.free_slip()
X, Y, Z = (m.xq[..., k] for k in range(3))
eta = np.where(X.mean(1, keepdims=True) > 0.5 * a, contrast, 1.0) * np.ones_like(X)
f = np.zeros(X.shape + (3,))
f[..., 2] = 1e4 * np.sin(np.pi * Z) * np.cos(np.pi * X / a) * np.cos(np.pi * Y / b)
t_setup = barrier_time() - t0

times, its = [], []
for _ in range(repeat):
    t1 = barrier_time()
    u, p = st.solve(eta, f, solver='iterative', hierarchy=hier, rtol=rtol,
                    schur_pc=KW.get('schur_pc', 'hypre'))
    times.append(barrier_time() - t1)
    its.append(st.last_its)
vmax = hexdist.allreduce_max(np.abs(u).max(initial=0.0), comm)

if rank == 0:
    line = json.dumps(dict(
        case='stokes3d', n=list(n), contrast=contrast, np=size, pgrid=list(hier[-1].pgrid),
        levels=len(hier), ndof=st.global_size, ndof_per_proc=st.global_size / size,
        t_setup=t_setup, t_first=times[0], t_solve=min(times), its=its, vmax=vmax, rtol=rtol,
        host=socket.gethostname(), nodes=int(os.environ.get('DEEPEARTH_NODES', 1))))
    print(line, flush=True)
    if 'out' in KW:
        with open(KW['out'], 'a') as fh:
            fh.write(line + '\n')
