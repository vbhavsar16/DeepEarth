# Initial conditions for dynamic subduction models

Model `subduction_ic` builds the initial state of a dynamic subduction model and writes it, without
solving any flow equations. The dynamic model (in development) will start from the same input sections.
The builder is the first part of the Paper 2 work: it makes the temperature, weak zones and mantle layers
of a 2D section through a subduction zone, in the style of the models of Jadamec (2015) and
Bhavsar et al. (2025), from a short YAML file.

```bash
deepearth template subduction_ic > ic.yaml
deepearth run ic.yaml
```

This writes `ic.xdmf` / `ic.h5` (open them in ParaView) and a check plot, `ic_initial_condition.png`:

![Initial temperature and weak zones of the template](figures/initial_condition.png)

## What it builds

The section is Cartesian: x (km) along the surface, depth (km) down. The subducting plate lies left of
`slab.trench_position` and the slab dips to the right, under the overriding plate.

- **Slab geometry.** The top surface of the subducting plate is one curve: flat up to the trench, then the
  slab top. `slab.shape: analytic` bends it with radius `bending_radius` from horizontal to `dip` and
  continues straight, `length` km along the slab in all. `slab.shape: points` takes the slab top through
  a list of `[distance right of the trench, depth]` points.
- **Temperature.** Both plates use the plate model or half-space
  cooling (`thermal.cooling_model`; e.g. Turcotte & Schubert, *Geodynamics*). The subducting plate's profile is applied in the distance normal to
  the curve, so it bends into the slab; the overriding plate's profile is applied in depth. The slab top
  can warm with depth (`slab.top_warming`) and the plate temperatures can be smoothed with a Gaussian of
  width `thermal.smoothing`. The temperature is the nonadiabatic one, at most `thermal.mantle_temperature`,
  as in Boussinesq models such as those of Jadamec (2015), where the adiabat (0.3 K/km there) is added only
  inside the flow law, as T + T_ad. `thermal.adiabat` adds it to the field instead, for models that carry
  the full temperature.
- **Weak zones.** A fraction `weak_zone` (A) that is 1 on the middle line of a zone and falls to 0 away from it. The
  plate interface is a band of uniform `thickness` along the slab top, from the surface to `depth`, with a rounded lower end;
  `placement: above` puts it on top of the slab instead. A vertical layer at the trailing edge of the subducting plate frees the
  plate from the side of the domain. It lies against the left wall (`trailing_edge_position: 0`), where it is weakest,
  as in Jadamec (2015) and Bhavsar et al. (2025). `weak_zone.profile` sets how A falls with the distance: `sigma` (default,
  Jadamec et al. 2012), `gaussian` or `plateau`. A dynamic model turns A into a viscosity, for example
  eta = eta0 10^((1 - A) log10(eta_eff / eta0)).
- **Layers.** `layer` is 0 in the upper mantle and 1 below `domain.lower_mantle_depth`.
- **Mesh.** A tensor-product mesh of Q2 cells, `mesh.fine_size` around the trench and above
  `mesh.fine_depth`, growing by `mesh.grading_rate` km per km away from there up to `mesh.coarse_size`.

Every parameter is listed under [Parameters](parameters.md). The template's values are an illustrative
starting point, not a published setup.

## Checks

`tests/test_initial_condition.py` checks the cooling profiles against the closed forms (the plate model
against its series summed to 4000 terms, to 1e-12), the slab geometry and the signed distance from it,
the temperature inside the plates and the slab, the weak zones, the smoothing (constants and linear
fields are kept) and the mesh grading.

## Still to come

A spherical section with free slip on curved walls, slab geometry from Slab2 and plate ages from
seafloor-age grids, and input files for CitcomCU, so that the same initial state runs in both codes.
