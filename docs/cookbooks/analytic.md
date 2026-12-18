# Analytic solutions and box models

These inputs have exact solutions (or a high-resolution reference), so each
run reports its own error. They are the quickest way to see the solvers'
accuracy and speed, and they are the problems of the
[code comparison](../code_comparison.md) with ASPECT and CitcomCU.

| Template | Problem |
|---|---|
| `box_isoviscous` | free-slip unit box, constant viscosity, $T' = \sin(\pi z)\cos(\pi x)$; exact solution |
| `box_tdep` | the same box with $\eta = \exp(\ln 10^4\,(1-T))$ |
| `box_powerlaw` | the same box with stress-dependent viscosity ($n = 3$), coupled Newton solver |
| `solcx` | SolCx: a $10^6$ viscosity jump at $x = 0.5$ |
| `solkz` | SolKz: viscosity varying smoothly by $10^6$ with height |

```bash
deepearth template box_isoviscous > box.yaml
deepearth run box.yaml -s mesh.cells=128
mpirun -np 4 deepearth run box.yaml -s mesh.cells=256 -s mesh.element=q2q1
```

The SolCx and SolKz errors need the analytic solutions, which are GPL
licensed and therefore not shipped with deepearth. Build them once from an ASPECT
checkout with `benchmarks/solcx/build_solcx_lib.sh` and
`benchmarks/solkz/build_solkz_lib.sh`, then set `DEEPEARTH_SOLCX_LIB` and
`DEEPEARTH_SOLKZ_LIB` to the libraries they print.

## Isoviscous box input

```{literalinclude} ../../deepearth/templates/box_isoviscous.yaml
:language: yaml
```

## SolCx input

```{literalinclude} ../../deepearth/templates/solcx.yaml
:language: yaml
```
