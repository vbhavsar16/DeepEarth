# Quick start

Models are described in YAML input files. You never need to edit Python to
run one, and every parameter has a default, units and documentation
([Input parameters](parameters.md)).

## 1. Start from a template

```bash
deepearth template                                  # list the ready-made inputs
deepearth template wvk2023_case2 > case2.yaml       # copy one to start from
```

Each template is one of the [cookbooks](cookbooks/index.md): a subduction
benchmark, a convection benchmark, an analytic solution or a box model.

## 2. Check it, then run it

```bash
deepearth check case2.yaml        # validate; prints the input with every default filled in
deepearth run case2.yaml          # run
```

Mistakes are reported all at once, with a suggestion where a name is
misspelled:

```text
deepearth: case2.yaml: 2 problem(s)
  rheology.stres_exponent: not a parameter of law dislocation; did you mean 'stress_exponent'?
  solver.nonlinear: 'newtn' is not one of auto, newton, picard-newton, picard, picard-split; did you mean 'newton'?
```

Any parameter can be changed on the command line without editing the file:

```bash
deepearth run case2.yaml -s mesh.element_size=2 -s solver.nonlinear=newton
```

## 3. Look at the results

Each run writes, into `output.directory`:

`<name>.xdmf` + `<name>.h5`
: mesh and fields (temperature, velocity, pressure, viscosity, strain rate,
  region). Open the `.xdmf` file in ParaView or VisIt.
  `output.format: vtu` writes VTK files instead.

`<name>_diagnostics.json`
: scalar results (for a benchmark, the quantities it reports and the
  published reference values), solver statistics and timings.

`<name>_input.yaml`
: the complete input with every default filled in; `deepearth run` on it repeats
  the run exactly.

Every file records its provenance: DeepEarth version and git commit, PETSc
version, time, command line and the full input.

## 4. Run in parallel

```bash
mpirun -np 4 deepearth run case2.yaml
```

Every model runs on a distributed mesh: a coarse mesh is built on one
process, partitioned with PETSc DMPlex and refined in parallel. Answers equal
the serial ones to round-off. See [Parallel runs](parallel.md).

## 5. Time-dependent runs and restarts

`model: convection` steps in time (BDF2 with adaptive steps by default),
writes snapshots, a time series and checkpoints. An interrupted run
continues, on any number of processes, with

```bash
deepearth run convection.yaml -s checkpoint.restart=latest
```

See [Time stepping](time_stepping.md).

## 6. Choose the solvers yourself

The defaults are adaptive (`auto`): a direct solver (MUMPS) for small
problems, multigrid-preconditioned Krylov solvers for large ones, Newton's
method with a Picard fallback for nonlinear rheology. Every choice can be
overridden in the input file (`solver.*`) and any PETSc option can be added
on the command line, for example:

```bash
deepearth run case2.yaml -stokes_ksp_monitor -stokes_fieldsplit_u_pc_type gamg
```

The Stokes solver has the option prefix `stokes_`, the heat solver `heat_`.

## 7. Scripting from Python

Everything the command does is available from Python:

```python
from deepearth import params, models

cfg = params.load('case2.yaml', overrides=['mesh.element_size=2'])   # validated, defaults filled
result = models.run(cfg)
print(result.diagnostics)
```

See the [API reference](api.md).
