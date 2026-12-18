# API reference

The command line (`deepearth run`) covers most work. For scripting, every model,
solver and mesh tool is available from Python. The modules below are listed
from the highest level (whole models) to the lowest (finite elements).

## Models and input files

```{eval-rst}
.. automodule:: deepearth.models
   :members: run, run_kinematic_slab, run_vk2008, run_box, run_solcx, run_solkz, run_convection

.. automodule:: deepearth.params
   :members: load, validate, apply_overrides
```

## Physics and solvers

```{eval-rst}
.. automodule:: deepearth.stokes
.. automodule:: deepearth.heat
.. automodule:: deepearth.coupled
.. automodule:: deepearth.transient
.. automodule:: deepearth.rheology
.. automodule:: deepearth.solvers
.. automodule:: deepearth.gmg
.. automodule:: deepearth.precond
.. automodule:: deepearth.linalg
```

## Meshes, parallel runs and GPUs

```{eval-rst}
.. automodule:: deepearth.meshing
.. automodule:: deepearth.refine
.. automodule:: deepearth.distributed
.. automodule:: deepearth.parallel
.. automodule:: deepearth.device
```

## Discretisation and assembly

```{eval-rst}
.. automodule:: deepearth.fem
.. automodule:: deepearth.quad
.. automodule:: deepearth.assembly
.. automodule:: deepearth.ckernels
```

## Output

```{eval-rst}
.. automodule:: deepearth.output
.. automodule:: deepearth.plotting
```
