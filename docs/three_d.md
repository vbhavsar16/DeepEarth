# 3D models

DeepEarth solves 3D Stokes flow and steady 3D convection in rectangular boxes
with Q2-Q1 (Taylor-Hood) hexahedra. This is the first part of the 3D code:
boxes with uniform or rectilinear cells, steady states, on CPUs, serial or with
MPI. Time-dependent 3D convection, curved 3D meshes and GPU runs come later.

```bash
deepearth template busse_1a > busse_1a.yaml
deepearth run busse_1a.yaml                 # one process
mpirun -np 4 deepearth run busse_1a.yaml    # four processes, same answer
```

## Model `convection3d`

Steady Boussinesq convection in a box `length_x` x `length_y` x 1, heated
from below (T = 1 at the bottom, T = 0 at the top, insulated sides):

- Velocity: rigid (no slip) or free-slip top and bottom
  (`convection3d.top_bottom`), free-slip (mirror-symmetric) sides.
- Viscosity: constant, or the temperature-dependent law of Busse et al.
  (1994) case 2 with `convection3d.viscosity_contrast` = eta(T=0)/eta(T=1).
- Mesh: `mesh.cells` across the depth, `mesh.cells_x` and `mesh.cells_y`
  along the box (default: the same cell size). Multigrid uses every level
  reached by halving all three counts together (down to 2 cells), so counts
  like 16 x 8 x 16 or 24 x 12 x 24 work well.
- Initial temperature: 1 - z + A (cos(pi x / length_x) + cos(pi y / length_y)) sin(pi z),
  an upwelling at (0, 0) (`perturbation_amplitude` A).

The steady state is found by Picard iteration: a Stokes solve with the
current temperature, then the steady advection-diffusion equation (Q2 with
streamline-upwind Petrov-Galerkin stabilisation) with that velocity. The
temperature updates are combined by Anderson acceleration (`anderson_depth`,
default 5, mixing `relaxation` 0.6), which needs about 20 iterations where
plain under-relaxed Picard needs about 185. The run stops when the largest
change of T in an iteration is below `convection3d.tolerance`.

Diagnostics: the Nusselt number Nu (from the consistent boundary flux at the
top), the root-mean-square velocity Vrms, the vertical velocity w and
temperature T at mid-depth below the corners, and the surface heat flux
Q = -dT/dz at the four top corners. With `reference: busse_1a` or
`busse_2`, each is compared with the benchmark value.

## Solvers

The Stokes system is solved like the 2D one: FGMRES with an upper
Schur-complement factorisation, the velocity block by one V-cycle of
geometric multigrid (nested boxes, Kronecker-product prolongations, Galerkin
coarse operators, Chebyshev/Jacobi smoothing), the Schur complement by the
pressure mass matrix scaled with the inverse cell viscosity. It needs 27
iterations per Stokes solve for Busse case 1a on 16 x 8 x 16 cells, 30 for
case 2 (viscosity contrast 20) on 16^3 cells and 26-28 for a 1000x contrast
across a free-slip box (relative tolerance 1e-9; `stokes_iterations_max` in
the diagnostics). The temperature uses MUMPS below 60k nodes, else GMRES with BoomerAMG.

3D Q2 matrices are dense: about 200 nonzeros per unknown. A 24 x 24 x 24
box (370k Stokes unknowns) peaks at 6.2 GB on one process; 24 x 12 x 24
(188k) at 3.2 GB.

## MPI

`deepearth.hexdist` splits the cells into px x py x pz blocks of nearly
equal size, choosing the process grid with the smallest interface area (any
process count works if each process gets at least one cell per direction).
Each process stores its block and one layer of neighbouring cells, owns the
nodes and vertices of its block, and assembles its rows without
communication, as for the 2D distributed meshes. Global numbers are
contiguous per process. The coarser multigrid levels reuse the fine split,
halved, so on coarse levels some processes may own nothing. Results on 2, 3
and 4 processes match the serial ones to the solver tolerance (the tests
check 2 and 3 processes).

## Output

Fields (velocity, temperature, pressure) are written at every Q2 node. For
ParaView each Q2 cell is written as eight linear hexahedra over its 27
nodes (`Hexahedron` in XDMF, VTK type 12), so no node value is lost. On
several processes each process writes its block.

## Busse et al. (1994) benchmark

Busse et al. (1994) compared 3D convection codes on steady cases with
rigid top and bottom and mirror-symmetric sides. Two cases are templates:

| template | Ra | box | viscosity |
|---|---|---|---|
| `busse_1a` | 3 x 10^4 | 1.0079 x 0.6283 x 1 | constant |
| `busse_2` | 2 x 10^4 (at T = 0.5) | 1 x 1 x 1 | eta = exp[Q/(T+G) - Q/(0.5+G)], contrast 20 |

The reference values and their uncertainties are the benchmark's standard
values as tabulated by Kameyama, Kageyama & Sato (2005, arXiv:physics/0410249,
Table 2). `benchmarks/busse/run_busse.sh` runs both cases at three
resolutions (one core each) and `benchmarks/busse/table.py` prints the
tables below from `results/busse1994`. Percentages are differences from the
standard value; `*` marks values inside its uncertainty.

**Case 1a**

| | 8 x 4 x 8 | 16 x 8 x 16 | 24 x 12 x 24 | extrapolated | Busse et al. (1994) |
|---|---|---|---|---|---|
| Stokes unknowns | 8,208 | 58,140 | 188,200 | | |
| Picard iterations | 24 | 24 | 25 | | |
| wall time (s, 1 core) | 15 | 162 | 476 | | |
| Nu | 3.4958 (1.18 %) | 3.5294 (0.23 %) | 3.534 (0.10 %) | 3.53765 (0.01 %) * | 3.5374 ± 0.0005 |
| Vrms | 40.634 (0.89 %) | 40.924 (0.18 %) | 40.966 (0.08 %) | 41.0004 (0.00 %) * | 40.999 ± 0.004 |
| w(0,0,0.5) | 114.1 (2.17 %) | 116.01 (0.53 %) | 116.36 (0.23 %) | 116.638 (0.01 %) * | 116.625 ± 0.03 |
| w(0,b,0.5) | 41.371 (2.15 %) | 40.828 (0.81 %) | 40.638 (0.34 %) | 40.4871 (0.03 %) * | 40.5 ± 0.03 |
| T(0,0,0.5) | 0.79558 (0.71 %) | 0.79954 (0.22 %) | 0.8005 (0.10 %) | 0.80127 (0.00 %) * | 0.8013 ± 5e-05 |
| T(0,b,0.5) | 0.62021 (0.23 %) | 0.61943 (0.11 %) | 0.61905 (0.05 %) | 0.618748 (0.00 %) * | 0.61876 ± 5e-05 |
| Q(0,0) | 7.4299 (10.68 %) | 6.8702 (2.35 %) | 6.76 (0.70 %) * | 6.67181 (0.61 %) * | 6.7127 ± 0.05 |
| Q(a,0) | 1.5462 (2.53 %) * | 1.5302 (1.47 %) * | 1.5212 (0.87 %) * | 1.51399 (0.40 %) * | 1.508 ± 0.05 |
| Q(0,b) | 3.3684 (6.12 %) | 3.2196 (1.44 %) * | 3.1934 (0.61 %) * | 3.1724 (0.05 %) * | 3.174 ± 0.05 |
| Q(a,b) | 0.75595 (5.87 %) * | 0.73564 (3.03 %) * | 0.72644 (1.74 %) * | 0.719075 (0.71 %) * | 0.714 ± 0.05 |

**Case 2**

| | 8 x 8 x 8 | 16 x 16 x 16 | 24 x 24 x 24 | extrapolated | Busse et al. (1994) |
|---|---|---|---|---|---|
| Stokes unknowns | 15,468 | 112,724 | 368,572 | | |
| Picard iterations | 18 | 18 | 18 | | |
| wall time (s, 1 core) | 25 | 311 | 675 | | |
| Nu | 2.9963 (1.41 %) | 3.0348 (0.15 %) * | 3.0378 (0.05 %) * | 3.04011 (0.03 %) * | 3.0393 ± 0.005 |
| Vrms | 34.615 (1.47 %) | 35.061 (0.20 %) | 35.101 (0.08 %) * | 35.1329 (0.01 %) * | 35.13 ± 0.05 |
| w(0,0,0.5) | 162.75 (1.90 %) | 165.3 (0.36 %) * | 165.66 (0.14 %) * | 165.951 (0.03 %) * | 165.9 ± 1 |
| w(0,b,0.5) | -25.826 (3.35 %) | -26.58 (0.52 %) | -26.667 (0.20 %) * | -26.7376 (0.07 %) * | -26.72 ± 0.1 |
| w(a,b,0.5) | -57.136 (1.88 %) | -58.151 (0.14 %) * | -58.21 (0.03 %) * | -58.2577 (0.05 %) * | -58.23 ± 0.1 |
| T(0,0,0.5) | 0.90006 (0.58 %) | 0.90431 (0.11 %) * | 0.90486 (0.05 %) * | 0.905307 (0.00 %) * | 0.90529 ± 0.001 |
| T(0,b,0.5) | 0.49336 (0.46 %) | 0.49596 (0.06 %) * | 0.49585 (0.04 %) * | 0.495759 (0.02 %) * | 0.49565 ± 0.001 |
| T(a,b,0.5) | 0.23818 (0.45 %) | 0.2397 (0.19 %) * | 0.23951 (0.11 %) * | 0.239357 (0.04 %) * | 0.23925 ± 0.001 |
| Q(0,0) | 6.1654 (5.68 %) | 5.8609 (0.46 %) | 5.8386 (0.08 %) * | 5.82073 (0.23 %) * | 5.834 ± 0.015 |
| Q(a,0) | 1.7406 (1.55 %) | 1.7303 (0.95 %) | 1.7224 (0.49 %) * | 1.71608 (0.12 %) * | 1.714 ± 0.015 |
| Q(a,b) | 0.78099 (1.69 %) * | 0.77845 (1.36 %) * | 0.77397 (0.78 %) * | 0.770392 (0.31 %) * | 0.768 ± 0.015 |

The extrapolated column is the Richardson extrapolation of the two finest
meshes (second order).

Every diagnostic converges towards the standard value as the mesh is
refined. Nu, Vrms and the mid-depth values are within a few tenths of a
percent at 16 cells across the depth. The corner heat fluxes converge
more slowly, since they are point derivatives at the corners of the box.

## The 3D convection case of the GAUZZ paper

Lee et al. (2026, GAUZZ) test their GPU Stokes solver on Blankenbach et al.
(1989) case 1a extended to a 1 x 0.4 x 1 box: Ra = 10^4, constant
viscosity, free slip on every side and T = 1 - z + 0.02 cos(pi x) sin(pi z),
which grows into rolls along y. The template `blankenbach_3d` is this setup
(`convection3d.perturbation: x`, `reference: blankenbach_1a`).
`benchmarks/gauzz/run_gauzz_cases.sh` runs it at several resolutions, and
SolCx at the paper's sizes, for the comparison runs on large machines.

| cells | Stokes unknowns | Picard iterations | wall time (s, 1 core) | Nu | Vrms |
|---|---|---|---|---|---|
| 10 x 4 x 10 | 12,512 | 12 | 15 | 4.853 (0.64 %) | 42.659 (0.48 %) |
| 20 x 8 x 20 | 89,700 | 12 | 144 | 4.8773 (0.15 %) | 42.811 (0.13 %) |
| 30 x 12 x 30 | 291,568 | 12 | 653 | 4.8812 (0.07 %) | 42.841 (0.06 %) |
| Blankenbach et al. (1989) | | | | 4.884409 | 42.864947 |

The rolls are invariant along y, so the 2D values of Blankenbach et al.
(1989) apply. The steady state takes 12 Picard iterations at every
resolution and converges at second order. Lee et al. (2026) report Nu =
4.881 and Vrms = 42.848 for this case after time stepping on 100 x 40 x 100
MINI elements (8.9 million unknowns); the 30 x 12 x 30 Q2-Q1 mesh above
(0.29 million Stokes unknowns) reaches about the same accuracy.

Both codes on the same 4 CPU cores (GAUZZ built for CPU by
`benchmarks/gauzz/run_gauzz_cpu.sh`, its defaults: MINI elements, time steps
of 0.001 from the paper's initial temperature; results in
`results/gauzz/blankenbach_3d_cpu`, table by
`benchmarks/gauzz/blankenbach_3d_cpu_table.py`). GAUZZ's time is its Stokes
and advection time until Vrms stays within 0.1 % of its final value; GAUZZ
prints Vrms only, so Nu is not compared.

| code | cells | Vrms | difference | time (s, 4 cores) |
|---|---|---|---|---|
| GAUZZ (MINI) | 20 x 8 x 20 | 42.751 | 0.26 % | 251 (steady at step 199) |
| GAUZZ (MINI) | 30 x 12 x 30 | 42.817 | 0.11 % | 1263 (steady at step 199) |
| DeepEarth (Q2-Q1) | 10 x 4 x 10 | 42.659 | 0.48 % | 9 |
| DeepEarth (Q2-Q1) | 20 x 8 x 20 | 42.811 | 0.13 % | 57 |
| DeepEarth (Q2-Q1) | 30 x 12 x 30 | 42.841 | 0.06 % | 499 |

At GAUZZ's accuracy DeepEarth is about 13 times (0.26 %) and 22 times
(0.11 %, against DeepEarth's 0.13 % at 20 x 8 x 20) faster. The 30 x 12 x 30
DeepEarth run gains little from 4 processes (499 s against 653 s on one);
the coarse levels of its multigrid hierarchy are the next thing to check.
GPU runs of both codes wait for a GPU node.

## CitcomCU on Busse case 1a

CitcomCU (Q1-P0 elements, time stepping) runs the same case with
`benchmarks/citcomcu/input_busse1a.template` (rigid top and bottom, two
initial perturbations, which needs `citcomcu_sum_perturbations.patch`);
`benchmarks/citcomcu/citcom_busse.py` reads Nu, Vrms and the point values
of every stored step together with CitcomCU's CPU time, and
`benchmarks/citcomcu/run_busse1a.sh` does both (the CitcomCU binary in
`CITCOM`). `benchmarks/citcomcu/busse_table.py` prints this table from
`results/citcomcu_busse` (one core; "CPU s to steady" is the CitcomCU CPU
time after which Nu stays within 0.1 % of its final value):

| run | stored steps | final time | CPU s to steady | Nu | Vrms | w(0,0,0.5) | w(0,b,0.5) |
|---|---|---|---|---|---|---|---|
| 16x8x16_standard | 80 | 3.34 | 411 | 3.4384 (2.80 %) | 40.438 (1.37 %) | 113.42 (2.75 %) | 43.266 (6.83 %) |
| 32x16x32_standard (second state) | 69 | 2.68 | 1563 | 3.6407 | 40.029 | 121.32 | -30.256 |
| 32x16x32_x_weighted | 60 | 2.41 | 1355 | 3.5213 (0.46 %) | 40.87 (0.32 %) | 115.68 (0.81 %) | 41.513 (2.50 %) |

From the standard start (both perturbations 0.05) CitcomCU reaches the
standard state on 16 x 8 x 16 elements but a second steady state on
32 x 16 x 32, with a downwelling at (0, b) and Nu = 3.64. This state is a
solution of the equations, not a CitcomCU artefact: DeepEarth reaches it
from a start with a doubled y perturbation
(`convection3d.perturbation_y_weight: 2`, `results/busse1994_mode2`):
Nu = 3.6375, Vrms = 39.905, w(0,0,0.5) = 119.18 and w(0,b,0.5) = -32.18 on
24 x 12 x 24 cells, within 0.1 %, 0.3 %, 1.8 % and 6 % of CitcomCU's values.
From an x-weighted start (0.1, 0.05) CitcomCU reaches the standard state on
32 x 16 x 32 elements too.

At equal accuracy DeepEarth is much faster: its 16 x 8 x 16 run (Nu 0.23 %
off, 162 s) is more accurate than CitcomCU on 32 x 16 x 32 elements (0.46 %,
about 1,350 s to steady), and its 8 x 4 x 8 run (1.18 %, 15 s) more accurate
than CitcomCU on 16 x 8 x 16 (2.80 %, about 410 s). CitcomCU steps in time
towards the steady state, its usual way of reaching one; DeepEarth solves for
it directly.
