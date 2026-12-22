# deepearth: subduction and mantle-flow modelling with PETSc

DeepEarth is a finite-element code for subduction zones and mantle convection,
written in Python on top of [PETSc](https://petsc.org) through petsc4py.
It solves the Stokes and heat equations with temperature-, pressure- and
stress-dependent rheology, in serial, under MPI and on GPUs, and it is
verified against analytic solutions and the community benchmarks of the
field.

```bash
deepearth template wvk2023_case1 > case1.yaml   # a subduction benchmark input
deepearth run case1.yaml                        # run it; open case1.xdmf in ParaView
mpirun -np 4 deepearth run case1.yaml           # the same model on 4 processes
```


:::{note}
**New here?** Start with [Installation](install.md) and the
[Quick start](quickstart.md), then pick a [cookbook](cookbooks/index.md)
close to your problem.
:::


```{toctree}
:maxdepth: 2
:caption: Getting started
:hidden:

install
quickstart
cookbooks/index
```

```{toctree}
:maxdepth: 2
:caption: User guide
:hidden:

parameters
time_stepping
initial_conditions
three_d
parallel
gpu
performance
```

```{toctree}
:maxdepth: 2
:caption: Verification and comparisons
:hidden:

benchmarks
code_comparison
citcomcu_comparison
reproducibility
```

```{toctree}
:maxdepth: 1
:caption: Reference
:hidden:

api
design_notes
contributing
releasing
changes
citing
```

## Contents

**Getting started:** [Installation](install.md) · [Quick start](quickstart.md) ·
[Cookbooks](cookbooks/index.md)

**User guide:** [Input parameters](parameters.md) · [Time stepping](time_stepping.md) ·
[Parallel runs](parallel.md) · [GPUs](gpu.md) · [Performance](performance.md)

**Verification:** [Benchmarks](benchmarks.md) · [Comparison with ASPECT and CitcomCU](code_comparison.md) ·
[Reproducing the results](reproducibility.md)

**Reference:** [API](api.md) · [Design notes](design_notes.md) · [Contributing](contributing.md) · [Releasing](releasing.md) ·
[Changes](changes.md) · [Citing](citing.md)
