# Time stepping, checkpoints and restarts

`deepearth.transient` advances the coupled velocity-pressure-temperature problem in
time. The flow has no time derivative (Stokes), so each step solves the energy
equation and the flow together, fully implicitly, with the same Newton (SNES)
solver as the steady models. All of the options of the steady solver
(direct or iterative linear solvers, BoomerAMG or geometric multigrid on the
velocity block, MPI, GPUs) work unchanged in time-dependent runs.

## Time discretisation

With M the (rho c_p weighted) temperature mass matrix and R(x) the steady
residual, a step from t_n to t_{n+1} = t_n + dt solves

- `bdf1` (backward Euler): M (T_{n+1} - T_n) / dt + R(x_{n+1}) = 0
- `bdf2` (default): M (a0 T_{n+1} + a1 T_n + a2 T_{n-1}) / dt + R(x_{n+1}) = 0
  with the variable-step coefficients a0 = (1 + 2w)/(1 + w), a1 = -(1 + w),
  a2 = w^2/(1 + w), w = dt_{n+1}/dt_n. The first step is backward Euler.
- `cn` (Crank-Nicolson): M (T_{n+1} - T_n) / dt + (R(x_{n+1}) + R(x_n)) / 2 = 0

Measured orders on a conduction problem with an exact solution
(`tests/test_time_stepping.py`): bdf1 0.94, bdf2 2.17, cn 2.0.

Every scheme is implicit, so no CFL limit is needed for stability.

## Step-size control

The default step is controlled by the local error. After each step, the
change of T from its linear extrapolation in time is an estimate of the local
truncation error,

    err = dt / (dt + dt_prev) * max |T_{n+1} - T_pred|,

and the next step is dt * 0.9 (error_tolerance / err)^(1/(p+1)), with p the
order (1 or 2). The factor is kept between 0.2 and `growth`. A step whose
error is above 2 error_tolerance is rejected and repeated with the smaller
step. An optional Courant number (`time.cfl`) and `time.max_step` cap the
step further.

As the flow approaches a steady state, the error estimate shrinks and the
step grows by `growth` (default 2) per step. Steady benchmarks therefore need
a few hundred steps. The run stops at `time.end_time`, after `time.max_steps`,
or once max |dT/dt| < `time.steady_tolerance`.

When only the steady state matters (the Blankenbach templates), a loose
tolerance is much faster and reaches the same state. With
`error_tolerance: 3e-2`, Blankenbach case 2a on a 16 x 16 mesh takes 83 steps
(8 s) instead of 3276 steps (220 s) with 1e-3. Its Nu is the same to 3e-7,
because the large BDF2 steps damp the slow oscillations of the transient.
For time-dependent results, keep the default 1e-3 or tighter.

## Solver reuse across steps

The linearised extrapolation of the last two states is the initial guess
for Newton. That initial guess usually leaves 1-3 Newton iterations per step.
The step's Newton tolerance is relative to the residual of the previous state
in the new step (`solver.nonlinear_rtol`, default 1e-6). The solver also stops
when the Newton update falls to round-off, because near steady state that
residual is tiny.

The PETSc objects persist from step to step: the SNES, the KSP and the
preconditioner. The preconditioner (LU factorisation or multigrid set-up) is
rebuilt every third Jacobian (`snes_lag_preconditioner 3`, persisting across
steps). FGMRES keeps the solves exact with a lagged preconditioner.

## Checkpoints

A checkpoint is written:

- every `checkpoint.every` steps;
- when `checkpoint.wall_minutes` of wall-clock time have passed since the
  last one (for queue limits);
- at the end of the run.

Files go to `<output.directory>/checkpoints/`:

- `<name>_<step>_pNNNN.npz`: one file per process. It holds the nodes that
  process owns, with their coordinates: velocity, pressure and temperature,
  the previous state (for the time predictor) and the previous temperature
  (for BDF2).
- `<name>_<step>.json`: the index. It holds time, step, the last and the next
  step size, the scheme, and the list of pieces. It is written last, by an
  atomic rename. So an index always names a complete checkpoint, even if a
  job is killed while writing.

`checkpoint.keep` checkpoints are kept (0 keeps all).

## Restarts

```
deepearth run model.yaml -s checkpoint.restart=latest      # the newest checkpoint of this run
deepearth run model.yaml -s checkpoint.restart=output/checkpoints/model_000400.json
```

A restart matches nodes by position, so it may use any number of MPI
processes and either partitioning. For example, a serial run can continue
on 64 processes. A checkpoint from a different mesh is refused with a clear
message.

A restarted run continues exactly: the BDF2 history, the predictor and the
next step size are all restored. It agrees with an uninterrupted run to the
Newton tolerance. The time series (`<name>_timeseries.csv`) and the snapshot
index are cut back to the restart step and then continued.

## Output of time-dependent runs

- `<name>_timeseries.csv`: one row per step: step, time, dt, Nu (consistent
  boundary flux), Nu_gradient, Vrms, Tmean, max |dT/dt|, Newton and linear
  iterations.
- With `output.snapshot_every: N`, the fields every N steps
  (`<name>_<step>.xdmf/.h5`, or `.vtu`/`.pvtu`). The time-series index
  `<name>_series.xdmf` (or `.pvd` for vtu) opens in ParaView and VisIt as one
  animation.
- The final fields, `<name>_diagnostics.json` and the resolved input, as for
  every model.

## Nusselt number

Nu is computed from the consistent boundary flux: the energy residual,
without the Dirichlet rows, summed over the top boundary nodes. It converges
faster than the gradient of the discrete temperature (`Nu_gradient`, also
reported). On a 32 x 32 P2 mesh, Blankenbach case 1a has Nu error 9e-7 with
the boundary flux, against 1.1e-2 with the gradient (4e-2 on 16 x 16).

## Python API

```python
from deepearth.benchmarks.blankenbach import ConvectionBox
from deepearth.transient import TimeStepper, Checkpointer

box = ConvectionBox(Ra=1e5, L=2.0, viscosity=my_law, n=64)   # my_law(T, edot, depth) -> eta, dlneta/dlnedot, dlneta/dT
ck = Checkpointer(box.cp, 'out/run', keep=3)
ts = TimeStepper(box.cp, box.initial_state(), scheme='bdf2', cfl=float('inf'), error_tol=1e-3,
                 dt_initial=1e-5, growth=2.0, end_time=0.1, diagnostics=box.diagnostics,
                 checkpointer=ck, checkpoint_every=100)
x = ts.run()
ts2 = Checkpointer(box.cp, 'out/run').resume(Checkpointer.latest('out/run'), error_tol=1e-3)   # continue
```

`TransientCoupledProblem` takes the same arguments as `SteadyCoupledProblem`,
so any model built on the steady coupled solver can be time-stepped.
