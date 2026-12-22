# DeepEarth vs CitcomCU vs ASPECT: time to accuracy (2D)

This report gives every comparison planned for the paper. It covers four problems, three codes, and runs on 1, 2 and 4 cores. Everything can be reproduced from this repository:

- `benchmarks/paper/run_all.sh` does all the runs.
- `benchmarks/paper/make_tables.py` builds the tables.
- `benchmarks/paper/plot_comparison.py` draws the figure.

The raw output is in `results/comparison/`, and every table is in `results/comparison/tables.md`. All runs were made on a 4-core cloud VM with nothing else running. The DeepEarth runs were repeated on Dec 17 2026 after the Schur preconditioner fix (DeepEarth 0.2.0, commit fd9f237; the field split had been taking its off-diagonal blocks from a matrix whose B blocks were zero, so earlier DeepEarth times were 1.3-1.6x too slow). The ASPECT and CitcomCU runs are from Dec 11 2026; spot checks on the Dec 17 VM (`results/comparison/aspect_check.txt`, `citcom_check.txt`: ASPECT r = 7, CitcomCU L6) time within -5 % to +12 % of the Dec 11 runs, so the two sets are comparable to about 10 %. All three codes will be rerun together on a dedicated machine for the paper.

![time to accuracy](figures/code_comparison.png)

## Summary

| problem | vs CitcomCU (1 core, equal accuracy) | vs ASPECT 3.0 (1 core, equal accuracy) |
|---|---|---|
| isoviscous | 38-3200x faster (4-65x per y-layer, see below) | DeepEarth 1.0-3.4x faster above errors of 3e-5 and below 1e-6; ASPECT up to 1.4x faster in between (DeepEarth's meshes step from 32 to 64 cells there) |
| T-dependent viscosity (1e4) | 220-1000x faster (14-19x per y-layer) | **DeepEarth 1.0-2.4x faster** (1.9x at 1e-6), except near 3e-4 where ASPECT is 1.2x faster |
| power law, n = 3 (CitcomCU SDEPV) | 260-2500x faster (14-53x per y-layer) | **DeepEarth 2.1-4.0x faster** (Newton vs ASPECT's best nonlinear tolerance at each accuracy) |
| SolCx, 1e6 viscosity jump (analytic) | 470-3900x faster (26-62x per y-layer) | **DeepEarth 1.0-1.85x faster at every accuracy** (1.8x at 1e-6) |

Ratios are read off the Pareto fronts at 25 target errors (panel g). DeepEarth's single-core points were rerun on Dec 18 after the `auto` solver change (GMG from 30k unknowns on regular meshes); ASPECT's and CitcomCU's are from Dec 11. Times below about 0.1 s vary by up to 60 % between runs on these shared machines.

On 4 cores at 592k unknowns DeepEarth is 1.7-2.4x faster than ASPECT: isoviscous 2.2-2.3 s vs 4.0 s, SolCx 2.5-3.1 s vs 6.0 s. Both are much faster than CitcomCU on the same number of cores, at equal resolution.

These are the honest conclusions:

1. **DeepEarth beats CitcomCU in every case by a wide margin.** This holds even when CitcomCU is credited with a hypothetical perfect 2D mode (its time divided by its number of y-layers).
2. **DeepEarth beats ASPECT on the nonlinear problem by 2-4x.** This comes from the Newton solver.
3. **On linear problems DeepEarth beats ASPECT at almost every accuracy,** and is about 1.8x faster at the large sizes a paper run uses (1e-6, variable viscosity). The gain comes from PETSc: a geometric-multigrid velocity block (PCMG with Galerkin coarse operators, Chebyshev/Jacobi smoothing) inside a Schur-complement field split, compiled assembly into persistent matrices, a Q2-Q1 quadrilateral element, and ASPECT's own linear tolerance (1e-7) for both codes. Until Dec 17, `auto` kept MUMPS up to 60k unknowns with a hierarchy, which made ASPECT up to 1.4x faster on the isoviscous box at 1e-5 to 1e-6. Since Dec 18 `auto` switches to GMG from 30k unknowns on regular meshes (n = 64 isoviscous: 0.36 s instead of 0.67 s). ASPECT is still up to 1.4x faster on the isoviscous box between 3e-5 and 1e-6, because DeepEarth's uniform meshes jump from 32 cells (1.5e-5) to 64 cells (1.9e-6) there. Graded wedge meshes keep MUMPS up to 200k unknowns: on the wvk2023 wedge with a 3-level hierarchy, MUMPS takes 0.10 / 0.41 / 2.6 s at 15k / 46k / 168k unknowns against GMG's 0.21 / 0.83 / 4.5 s (54-57 iterations). Both choices stay user-selectable (`solver: direct|iterative`).

## Problems

Every problem is set in a unit box with free slip on all walls. The forcing is a buoyancy Ra T' with T' = A sin(πz) cos(πx).

| case | viscosity | Ra, A | reference |
|---|---|---|---|
| isoviscous | 1 | 1e4, 1 | analytic |
| T-dependent | exp(ln(1e4) (1 - T)), with T = 1 - z + T' (CitcomCU TDEPV, rheol 0) | 1e4, 0.1 | DeepEarth P2 n = 512 (2.4M unknowns, rtol 1e-12) |
| power law | 2 / (1 + (4 ε̇_II / 100)^(2/3)), the CitcomCU SDEPV law with n = 3 and σ_t = 100 | 1e4, 1 | DeepEarth n = 128 (Newton, rtol 1e-11) |
| SolCx | 1 for x < 0.5, 1e6 for x > 0.5; body force (0, sin πz cos πx) | | analytic (Zhong 1996; Underworld/ASPECT code) |

### Error measure

The error is the relative L2 norm of the velocity error, ‖u_h − u_ref‖ / ‖u_ref‖. It is integrated with Gauss quadrature over each code's own interpolant: P2 triangles or Q2 quads for DeepEarth, Q2 quads for ASPECT, and Q1 bricks for CitcomCU on its y = 0 plane (`benchmarks/common/l2err.py`).

Nodal errors are *not* used. They flatter Q2 on uniform quads (superconvergence at the nodes) by about 10x.

For the T-dependent and power-law cases the reference is a finer DeepEarth solution (P2, n = 512 and n = 128). Errors below 2e-7 (T-dependent) and 1e-6 (power law) are therefore not resolved and are left out of the figure.

### Time measure

Time is the cost of the solve, including assembly:

- **deepearth:** assembly + solver setup + solve. Mesh generation is excluded.
- **ASPECT:** its own timers for "Assemble Stokes system", "Build Stokes preconditioner" and "Solve Stokes system".
- **CitcomCU:** its own "cpu time for velocity step".

Each code is run at the settings that make it fast:

- **deepearth:** 'auto' solver with the structured mesh hierarchy. That is direct (MUMPS) up to 30k unknowns per core (60k before Dec 18), and above that FGMRES with an upper Schur preconditioner (A as the preconditioning matrix, the viscosity-weighted pressure mass matrix for the Schur complement): geometric multigrid on the velocity block and BoomerAMG on the cell-harmonic Mp/η. Linear tolerance 1e-7, the same as ASPECT; for the T-dependent case 1e-8 points are added at n = 128 and 256, because at 1e-7 the Q2 solve at n = 256 stops before reaching its discretisation error (1.45e-6 against 5.5e-7). Both P2-P1 triangles and Q2-Q1 quads are shown. On 2 and 4 cores it is iterative. The power law uses Newton from a cold start with rtol 1e-8.
- **ASPECT:** `block AMG`, linear tolerance 1e-7. The power law uses `iterated defect correction Stokes` (Newton) at nonlinear tolerances 1e-3, 1e-4 and 1e-5, and the best one is used.
- **CitcomCU:** accuracy 1e-4 (tighter does not change the error), multigrid, SDEPV misfit 1e-3 (its default).

## Codes and fairness notes

**CitcomCU** is Vivek's modified version (figshare 10.6084/m9.figshare.25686465). It uses Q1-P0 elements, Uzawa CG on the pressure, and multigrid for velocity. It is 3D only (the cart2d geometry is rejected), so every problem is run as a y-invariant box with 2^(L-1) elements in y.

The "per y-layer" rows divide its time by the number of y-layers. That is a generous upper bound on what a 2D CitcomCU could do. The harness patches only the input, not the solver:

- a y wavenumber for the initial perturbation;
- `DEEPEARTH_XJUMP`, which assigns materials by x for SolCx.

The patches are in `benchmarks/citcomcu/*.patch`.

**ASPECT 3.0.0** was built in the container against Ubuntu's deal.II 9.5.1, which comes with Trilinos 13.2 and p4est. That deal.II is built *without SIMD vectorization*. This matters little for the matrix-based `block AMG` solver used here, but a tuned build could still be somewhat faster.

The problems are defined in an ASPECT plugin, `benchmarks/aspect/deepearth_box.cc`. It provides the material model and a velocity dump. SolCx uses ASPECT's own benchmark plugin.

**DeepEarth** is this repository, Python + petsc4py, with PETSc 3.19 from apt. Linear problems go through `deepearth.parallel.ParallelStokesProblem`, which is the same code on 1 to N processes; element integrals are a small C kernel (`deepearth/_c/kernels.c`) writing straight into the CSR arrays of persistent PETSc matrices. The power law goes through the coupled SNES solver, which is serial. The power-law and CitcomCU/ASPECT non-T-dependent rows are from the first comparison run (same machine); the ASPECT r=7/8 runs were repeated and agree within 10 %.

## Time to reach a given error (1 core, seconds)

The values are interpolated log-log along each code's Pareto front. A "-" means the code was not run fine enough to reach that error: CitcomCU stops at L7, which is 128 × 128 × 64 elements. Full tables, with every run, are in `results/comparison/tables.md`.

| problem | code | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-7 |
|---|---|---:|---:|---:|---:|---:|---:|
| isoviscous | DeepEarth P2 | 0.005 | 0.005 | 0.020 | 0.14 | 0.88 | 2.9 |
| | DeepEarth Q2 | 0.006 | 0.006 | 0.014 | 0.084 | 0.58 | 1.9 |
| | ASPECT | 0.012 | 0.012 | 0.020 | 0.074 | 0.41 | 2.7 |
| | CitcomCU (per y-layer) | 0.13 (0.016) | 3.6 (0.13) | - | - | - | - |
| T-dependent | DeepEarth P2 | 0.007 | 0.044 | 0.36 | 1.5 | 7.0 | - |
| | DeepEarth Q2 | 0.007 | 0.038 | 0.29 | 1.5 | 8.4 | - |
| | ASPECT | 0.016 | 0.056 | 0.36 | 2.4 | 12.6 | - |
| | CitcomCU (per y-layer) | 1.5 (0.089) | 49 (0.90) | - | - | - | - |
| power law | DeepEarth Newton | 0.038 | 0.15 | 1.5 | - | - | - |
| | ASPECT (best nonlinear tolerance) | 0.12 | 0.65 | 5.1 | - | - | - |
| | CitcomCU (per y-layer) | 10 (0.52) | - | - | - | - | - |
| SolCx | DeepEarth P2 | 0.005 | 0.024 | 0.16 | 0.95 | 4.0 | - |
| | DeepEarth Q2 | 0.005 | 0.025 | 0.15 | 0.94 | 3.6 | - |
| | ASPECT | 0.006 | 0.033 | 0.17 | 1.2 | 7.7 | - |
| | CitcomCU (per y-layer) | 2.5 (0.14) | 111 (1.7) | - | - | - | - |

For the power law, DeepEarth's default nonlinear solver is now `auto`: Newton from the initial guess, abandoned after 4 consecutive steps that each cut |F| by less than 2x, then Picard-Newton from the same guess. On this problem it takes the pure-Newton path (7-8 steps, the "deepearth Newton" times above; Picard-Newton is about 2.5x slower). On the wvk2023 case 2 wedge Newton stalls after 5 steps and `auto` falls back, costing 13 % more than Picard-Newton alone (4.4 s vs 3.9 s at fm = 2 km) and giving the same diagnostics. All three methods stay selectable.

## Parallel runs (seconds, strong scaling)

The table compares the three codes at equal *resolution*, not equal accuracy. At equal accuracy CitcomCU would need far more elements. For reference, DeepEarth reaches CitcomCU's L7 isoviscous accuracy (1.8e-4) at n = 16 in 0.02 s on one core.

| code, size | problem | 1 core | 2 cores | 4 cores | speed-up on 4 |
|---|---|---:|---:|---:|---:|
| DeepEarth P2 n = 256 (592k unknowns, GMG) | isoviscous | 6.9 | 4.1 | 2.3 | 3.0 |
| | T-dependent | 7.8 | 4.3 | 2.5 | 3.1 |
| | SolCx | 7.5 | 4.6 | 2.5 | 3.0 |
| DeepEarth Q2 n = 256 (592k unknowns, GMG) | isoviscous | 7.2 | 4.1 | 2.2 | 3.2 |
| | T-dependent | 7.9 | 4.5 | 2.5 | 3.1 |
| | SolCx | 8.6 | 5.2 | 3.1 | 2.8 |
| ASPECT r = 8 (same unknowns) | isoviscous | 11.7 | 7.4 | 4.0 | 3.0 |
| | SolCx | 19.0 | 10.6 | 6.0 | 3.1 |
| CitcomCU L7 (128 × 128 × 64 Q1) | isoviscous | 44.9 | 23.4 | 13.7 | 3.3 |
| | SolCx | 112.9 | 64.4 | 37.3 | 3.0 |
| CitcomCU L6 | power law | 43.7 | 25.4 | 15.9 | 2.7 |

DeepEarth's iterations stay flat with core count (Q2: 15 isoviscous, 20-21 T-dependent and SolCx; P2: 22-23 and 28-29; before the Dec 16 preconditioner fix they were 23-25/35-37 and 32-34/45-47), so it scales like ASPECT. GPU runs go through the same PETSc objects; see `docs/gpu.md`.

## Solver findings that made this possible

- **Classical Gram-Schmidt was the "Schur preconditioner fails" bug.** The spectrum of the Schur complement preconditioned with the viscosity-weighted pressure mass matrix is well conditioned even at a 1e6 jump: κ ≈ 4 for SolCx, measured with dense eigenvalues at n = 8 and 16. FGMRES with PETSc's default classical Gram-Schmidt lost orthogonality and stalled at a relative residual of about 1e-6. With modified Gram-Schmidt, convergence is mesh-independent.
- **Cell-harmonic viscosity in Mp/η.** It is used in the Schur preconditioner only (the operator keeps quadrature-point viscosity) and keeps the preconditioner robust when cells cut a viscosity jump.
- **BoomerAMG on Mp/η beats Jacobi.** It roughly halves the outer iterations and scales in parallel.
- **Newton problems are preconditioned with the Picard velocity block** (as in Fraters et al. 2019), with a [u | p | T] multiplicative split. This gives about 21 linear iterations per Newton step, independent of mesh size.
- **Where the iterative solver is still weak:**
  - The kinematic wedge of wvk2023 needs about 90 linear iterations per Newton step because of its thin corner.
  - A stiff block that does *not* line up with element edges converges only when the viscosity is cell-averaged.
  - 'auto' picks the direct solver at these 2D sizes, so neither weakness affects default runs.

## What changed since the first comparison (all four speed-ups done)

1. **Preconditioner reuse across Picard iterations and time steps** (`pc_reuse='never'|'always'|'adaptive'|k`). Persistent KSPs keep MUMPS's symbolic analysis and, when asked, the AMG/GMG hierarchy. Measured: setup is only about 6 % of an iterative solve here, so on the power-law Picard loop reuse does not pay ('never' 44.6 s, 'adaptive' 52.6 s, 'always' 211 s at n = 128). It stays an option for time-dependent runs, where the viscosity changes slowly.
2. **Compiled assembly.** A C kernel computes the CSR pattern once and writes element contributions straight into the value array of persistent PETSc matrices. Re-assembly at 592k unknowns went from 4.3 s to 0.7 s (first assembly 2.1 s with the symbolic pass). Without a C compiler the numpy path is used.
3. **Q2-Q1 quadrilaterals** (`deepearth.quad`, `element=q2`). About 2.3x more accurate than P2-P1 at equal unknowns on smooth flow, and 1.3x on the viscosity-jump case.
4. **Geometric multigrid velocity block** on nested structured meshes (`velocity_pc='gmg'`, chosen automatically when a hierarchy is given). 1.2-1.5x faster than BoomerAMG per solve; one Chebyshev/Jacobi sweep per level was the fastest smoother.

5. **'auto' nonlinear mode** (Newton with fallback), now the default; see the power-law note above.
6. **GMG on unstructured meshes** (`deepearth/refine.py`). A coarse gmsh mesh becomes a DMPlex with its region and boundary labels; DMPlex refines it uniformly and the labels follow to every level, so the finest level is an ordinary DeepEarth mesh with tags and the coarser ones feed `velocity_pc='gmg'`. The grading of the coarse mesh is kept, and polygonal geometry (boxes, the wvk2023 slab) is reproduced exactly (wvk2023 case 1 diagnostics at fm = 1 km agree with the reference to 0.04 K; `run_wvk2023.py --nref 3`). Measured, Stokes solve, 1 core, rtol 1e-7:

   | mesh | unknowns | MUMPS | BoomerAMG | GMG |
   |---|---:|---:|---:|---:|
   | unit box, unstructured, isoviscous | 280k | - | 7.0 s (26 its) | 3.2 s (30 its) |
   | | 1.1M | - | 27.0 s (28) | 13.5 s (32) |
   | unit box, unstructured, 1e6 jump on a mesh line | 297k | - | 9.7 s (41) | 5.5 s (46) |
   | wvk2023 wedge (graded, fm 0.5 km) | 228k | 3.4 s | 14.6 s (79) | 8.2 s (93) |
   | wvk2023 wedge (fm 0.25 km) | 908k | 27.0 s | 68.5 s (85) | 37.3 s (97) |

   (Measured before the Dec 16 Schur preconditioner fix.) GMG is 1.8-2.2x faster than BoomerAMG everywhere and its iteration counts do not grow with refinement. On the wedge, though, both need about 90 outer iterations, and that does not drop even with an exact velocity solve (71) or an exact Schur preconditioner solve (74): the viscosity-weighted pressure mass matrix is a poor Schur approximation in the thin corner. So MUMPS stays the faster choice for the 2D wedge, and 'auto' keeps it there. A jump that cuts through cells (not on a mesh line) still slows GMG down (143 iterations vs 51 for BoomerAMG), so meshes should follow material boundaries, which the subduction meshes do.

Still to try: a better Schur preconditioner for the wedge corner (e.g. augmented Lagrangian / grad-div, or BFBt), and the GPU runs.


## GAUZZ on SolCx (same CPU)

GAUZZ 1.0.0 (Lee et al. 2026; FEniCS 2019 + PETSc, P2-P1, Uzawa-CG pressure
iteration with GMRES/BoomerAMG inner solves) was built for CPU from its own
Dockerfile with the CUDA parts removed and run with its default settings on
the same 4-core machine as DeepEarth (Dec 20 2026; one run at a time, each
twice, faster time kept; GAUZZ "Total", DeepEarth wall time, DeepEarth with
its default solver). `benchmarks/gauzz/run_gauzz_cpu.sh` builds the image and
runs the GAUZZ cases. GAUZZ ships no analytic SolCx files, so its P2 velocity
is saved and measured with the same relative L2 error as the other codes
(`benchmarks/gauzz/gauzz_error.py`). Raw logs: `results/gauzz/solcx_cpu`;
table: `benchmarks/gauzz/solcx_table.py`.

| cores | mesh | GAUZZ error | GAUZZ time (s) | DeepEarth time at that error (s) | speed-up |
|---|---|---|---|---|---|
| 1 | 32^2 | 5.82e-04 | 0.17 |  |  |
| 1 | 64^2 | 1.37e-04 | 0.84 | 0.0604 | 14x |
| 1 | 128^2 | 3.36e-05 | 4.19 | 0.123 | 34x |
| 1 | 256^2 | 8.37e-06 | 17.9 | 0.281 | 64x |
| 1 | 512^2 | 2.09e-06 | 70.1 | 0.627 | 112x |
| 4 | 128^2 | 3.36e-05 | 1.11 | 0.141 | 8x |
| 4 | 256^2 | 8.37e-06 | 5.17 | 0.254 | 20x |
| 4 | 512^2 | 2.09e-06 | 21.2 | 0.45 | 47x |

| cores | mesh | DeepEarth error | DeepEarth time (s) |
|---|---|---|---|
| 1 | 16^2 | 4.36e-04 | 0.0336 |
| 1 | 32^2 | 3.46e-05 | 0.121 |
| 1 | 64^2 | 2.83e-06 | 0.533 |
| 1 | 128^2 | 2.39e-07 | 1.99 |
| 1 | 256^2 | 2.30e-08 | 9.51 |
| 1 | 512^2 | 6.58e-09 | 34.6 |
| 4 | 16^2 | 4.36e-04 | 0.0586 |
| 4 | 32^2 | 3.46e-05 | 0.139 |
| 4 | 64^2 | 2.83e-06 | 0.402 |
| 4 | 128^2 | 2.39e-07 | 0.998 |
| 4 | 256^2 | 2.34e-08 | 3.72 |
| 4 | 512^2 | 6.82e-09 | 15.1 |

GAUZZ's error falls at second order because its SolCx script represents the
density and viscosity cell-wise (DG0); DeepEarth's falls at third order. At
GAUZZ's accuracy DeepEarth is 14-112 times faster on one core and 8-47 times
on four. On the same mesh (512^2, 2.4M unknowns) DeepEarth takes 35 s against
70 s on one core and 15 s against 21 s on four, with a 300 times smaller
error. GAUZZ's 1024^2 run did not fit in the machine's 15 GB on 4 ranks. The
GPU comparison needs a GPU node (ACCESS).

This comparison exposed a slow default: the box models (`box`, `solcx`,
`solkz`) built no multigrid hierarchy unless `velocity_preconditioner: gmg`
was given, so `auto` kept MUMPS up to 200k unknowns per process. They now
pass their nested meshes to the solver, which takes GMG from 30k unknowns
(4 processes, 592k unknowns: 14.1 s -> 3.7 s).
