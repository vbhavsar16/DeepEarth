# Cookbooks

Each cookbook is a complete, ready-to-run input file that ships with deepearth.
Copy one with `deepearth template <name> > model.yaml`, run it with
`deepearth run model.yaml`, and change it from there. All of them are also
verification cases: the diagnostics file reports the published or exact
reference values next to the computed ones.

| Cookbook | Templates | What it shows |
|---|---|---|
| [Subduction zone, Wilson & van Keken (2023)](wvk2023.md) | `wvk2023_case1`, `wvk2023_case2` | kinematic slab, coupled/decoupled plate interface, nonlinear wedge |
| [Subduction zone, van Keken et al. (2008)](vk2008.md) | `vk2008_1c`, `vk2008_2b` | the classic corner-flow benchmark, isoviscous and dislocation creep |
| [Thermal convection, Blankenbach et al. (1989)](blankenbach.md) | `blankenbach_1a` ... `blankenbach_2b`, `convection` | time stepping, adaptive steps, checkpoints and restarts |
| [Viscoplastic convection, Tosi et al. (2015)](tosi2015.md) | `tosi2015_1` ... `tosi2015_5a` | yielding, depth-dependent viscosity, a periodic solution |
| [Analytic solutions and box models](analytic.md) | `box_isoviscous`, `box_tdep`, `box_powerlaw`, `solcx`, `solkz` | exact errors, large viscosity jumps, power-law rheology, multigrid |

```{toctree}
:hidden:

wvk2023
vk2008
blankenbach
tosi2015
analytic
```
