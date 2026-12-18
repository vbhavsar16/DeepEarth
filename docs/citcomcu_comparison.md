# CitcomCU vs deepearth: first time-to-accuracy comparison (December 2026)

> Superseded by [code_comparison.md](code_comparison.md) (integrated L2 error, all problems, ASPECT and parallel runs). Kept for the history of the first CitcomCU runs.

## Setup

**Code.** CitcomCU is the version used in Bhavsar, Jadamec & Knepley
(doi:10.6084/m9.figshare.25686465), built from source with
`mpicc -O2`. The only change is a one-line patch that makes the initial
temperature mode independent of y
(`benchmarks/citcomcu/citcomcu_y_invariant_perturbation.patch`).

**How CitcomCU solves (from its source):**
- Q1–P0 elements on a regular grid.
- Uzawa conjugate gradient on pressure with a diagonal preconditioner.
- Multigrid V-cycles for velocity.
- Picard iteration for nonlinear viscosity, with 50/50 old/new viscosity
  averaging. It stops when |dU|/|U| < `sdepv_misfit` (default 1e-3), or
  after 50 iterations at most.

**CitcomCU has no 2D mode.** `Geometry=cart2d` is rejected ("geometry not
supported"). So the same 2D problem runs in CitcomCU as a y-invariant 3D box.
With `mgunity=1`, a grid of 2^L x 2^L elements in x–z carries 2^(L-1)
elements in y. Its velocity is y-independent (|v_y| < 0.1% of |v|).

**Problem.**
- Unit box, free slip on all walls, buoyancy Ra·T with Ra = 1e4, and
  T = 1 − z + A sin(πz) cos(πx). This is CitcomCU's own convection
  initial condition, solved once (`stokes_flow_only=1`).
- **Case A (isoviscous, A = 1):** the velocity has an exact analytic
  solution (`deepearth/benchmarks/freeslip_box.py`).
- **Case B (temperature-dependent, A = 0.1):** η = exp(E(1 − T)) with
  E = ln 10⁴, which is CitcomCU's `rheol=0`. The viscosity contrast is 10⁴.
  The reference is our own P2–P1 solution on 256x256 cells (592k unknowns).
  CitcomCU converges to it at its expected second-order rate, which supports
  the reference.

**Error.** Relative nodal L2 velocity error, computed in the same way for
both codes.

**Time.**
- CitcomCU: its own "cpu time taken for velocity step", which is the Stokes
  assembly plus solve. Mesh setup and mpirun start-up (~2.3 s) are left out.
- deepearth: Stokes assembly plus solve (MUMPS LU), after one warm-up solve. Mesh
  setup (milliseconds) and Python start-up are left out.

**Machine.** One core of the same 4-core cloud VM for both codes.

## Results

### Case A: isoviscous, analytic solution

| code | grid | unknowns (velocity) | Stokes time | velocity error |
|---|---|---|---|---|
| CitcomCU | 16x16x8 | 7.8k | 0.11 s | 4.9e-3 |
| CitcomCU | 32x32x16 | 55k | 0.70 s | 1.2e-3 |
| CitcomCU | 64x64x32 | 418k | 5.1 s | 3.3e-4 |
| CitcomCU | 128x128x64 | 3.2M | 36 s | 8.1e-5 |
| DeepEarth | 8x8 (P2) | 0.6k | 0.005 s | 5.6e-4 |
| DeepEarth | 16x16 | 2.2k | 0.020 s | 4.4e-5 |
| DeepEarth | 32x32 | 8.5k | 0.10 s | 3.6e-6 |
| DeepEarth | 64x64 | 33k | 0.56 s | 3.1e-7 |

### Case B: viscosity exp(E(1−T)), contrast 10⁴

| code | grid | Stokes time | velocity error |
|---|---|---|---|
| CitcomCU (accuracy 1e-4) | 16x16x8 | 0.18 s | 1.7e-2 |
| CitcomCU | 32x32x16 | 1.25 s | 4.3e-3 |
| CitcomCU | 64x64x32 | 8.7 s | 1.1e-3 |
| CitcomCU | 128x128x64 | 66.5 s | 3.0e-4 |
| DeepEarth | 16x16 | 0.023 s | 2.8e-3 |
| DeepEarth | 32x32 | 0.10 s | 2.5e-4 |
| DeepEarth | 64x64 | 0.62 s | 2.3e-5 |
| DeepEarth | 128x128 | 3.6 s | 2.0e-6 |

Tightening CitcomCU's `accuracy` from 1e-4 to 1e-6 doubled its time and did
not change the error, so the 1e-4 rows are its best time at each grid.

### Time to reach the same accuracy

| case | target error | CitcomCU (as run, 3D) | CitcomCU "2D-equivalent" (÷ y-layers) | DeepEarth | DeepEarth speed-up vs 2D-equivalent |
|---|---|---|---|---|---|
| A | ~1e-3 | 0.70 s | 0.044 s | ≤0.005 s | ≥ 9x |
| A | ~1e-4 | 36 s | 0.56 s | 0.020 s | ~28x |
| B | ~1e-3 | 8.7 s | 0.27 s | ~0.05 s | ~5x |
| B | ~3e-4 | 66.5 s | 1.04 s | 0.10 s | ~10x |

The "2D-equivalent" column divides CitcomCU's time by its number of
y-layers. This is generous to CitcomCU, because a 2D multigrid cycle costs
no more per unknown than a 3D one. It estimates what a 2D CitcomCU would
take; it is not a measurement.

## What this shows, and what it doesn't

1. **For the same accuracy on these 2D problems, DeepEarth is about 5–30x faster
   than even the generous 2D estimate for CitcomCU, and roughly 150–1800x
   faster than CitcomCU as it actually has to run them (in 3D).**
2. Most of the gain comes from the discretisation, not the solver. P2–P1
   (third-order velocity) needs far fewer unknowns than Q1–P0 (second
   order) for a smooth solution. The advantage shrinks where solutions are
   not smooth: sharp viscosity jumps, plate boundaries, the slab–wedge
   corner. The nonlinear and slab cases below test that.
3. DeepEarth uses a direct solver (MUMPS). In 2D that is fast, but its cost grows
   faster than linearly. CitcomCU's multigrid is O(N) and runs in parallel.
   In 3D and at large sizes, a direct solver will lose. That is why the
   scalable iterative solver (docs/performance.md §4) has to come before 3D.
4. Both codes ran serially. A quick 4-process CitcomCU run crashed (probably
   the per-process multigrid settings, `mgunit*l`); that is not
   investigated yet. DeepEarth is not parallel yet.

## Next comparisons

1. **Nonlinear:** the same box with power-law (SDEPV) and composite
   viscosity, comparing CitcomCU's damped Picard (stopping at 1e-3) with
   DeepEarth's Picard→Newton at the same final error.
2. **Sharp viscosity contrast:** a slab-like high-viscosity block (SolCx-type
   jump).
3. **Parallel:** CitcomCU on 4+ cores against DeepEarth once MPI is in.
4. **ASPECT**, which has a true 2D mode (Q2–Q1, the same order as ours):
   the cleanest 2D head-to-head.

Scripts to repeat everything: `benchmarks/citcomcu/README.md`.
