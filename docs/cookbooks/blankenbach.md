# Thermal convection: Blankenbach et al. (1989)

Thermal convection in a box, heated from below (Blankenbach et al., 1989,
*Geophysical Journal International* 98:23-38). Cases 1a-1c are isoviscous at
Rayleigh numbers $10^4$-$10^6$; cases 2a and 2b have temperature- and
depth-dependent viscosity. DeepEarth reaches the steady states by time stepping,
with BDF2 and adaptive step sizes.

```bash
deepearth template blankenbach_1a > b1a.yaml
deepearth run b1a.yaml
mpirun -np 3 deepearth run b1a.yaml -s mesh.cells=64
```

The diagnostics report the Nusselt number (from the consistent boundary
flux), the rms velocity and the number of time steps, with the reference
values of the paper. Results:
[Benchmarks](../benchmarks.md#blankenbach-et-al-1989-thermal-convection).

## Time-dependent convection with checkpoints

The `convection` template runs a time-dependent model at Ra = $10^6$ with
snapshots, a time series and checkpoints:

```bash
deepearth template convection > conv.yaml
deepearth run conv.yaml
# stopped or killed? continue where it left off, on any number of processes:
mpirun -np 4 deepearth run conv.yaml -s checkpoint.restart=latest
```

It writes `<name>_series.xdmf` (open in ParaView to animate),
`<name>_timeseries.csv` and checkpoints. See
[Time stepping](../time_stepping.md).

```{literalinclude} ../../deepearth/templates/convection.yaml
:language: yaml
```

## Case 1a input

```{literalinclude} ../../deepearth/templates/blankenbach_1a.yaml
:language: yaml
```
