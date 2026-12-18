# Performance notes: 2D solver optimisation (December 2026)

This note covers where time goes in the 2D kinematic-slab model, what was
changed to make it faster, what did not work, and how we plan to compare
speed with CitcomCU and ASPECT fairly. All timings are on one core of the
cloud dev machine (4 cores, PETSc 3.19, MUMPS), so only ratios between runs
are meaningful.

## 1. Why the nonlinear solve was slow

Case 2 of Wilson & van Keken (2023) has a dry-olivine dislocation-creep wedge:
eta ~ exp(E/(nRT)) edot^((1-n)/n) with n = 3.5, capped at 1e25 Pa s. The
first version solved it by segregated Picard iteration (Stokes with lagged
viscosity, then heat, repeat), which needed 62 iterations to converge.

- **Picard converges only linearly.** For a power law the Picard map
  contracts by roughly 1 - 1/n ≈ 0.7 per step. The exponential temperature
  dependence (d ln eta/dT ≈ -0.02 /K at 1000 K) couples T back into the
  viscosity and makes it worse. Late iterations improved the error by only
  ~15% each.
- **Each iteration rebuilt everything.** Per iteration, about 60% of the time
  went to two fresh MUMPS factorisations (Stokes, then heat) and about 30% to
  assembly, mostly scipy turning COO triplets into CSR (sort plus
  duplicate summation) every time.

## 2. What changed

| change | where | effect |
|---|---|---|
| Fixed-pattern assembly: the CSR pattern and the element-to-CSR map are built once; each assembly is one `np.bincount`; Dirichlet rows/columns are removed on the value array | `deepearth/assembly.py` | assembly no longer sorts |
| Element kernels written as batched BLAS matrix products instead of `einsum` | `deepearth/coupled.py` | Jacobian kernels 3x faster |
| Matrix-free residual (element vectors straight from fields) | `deepearth/coupled.py` | residual 6x faster |
| Wedge Stokes + full-mesh heat solved as **one** coupled (u, p, T) system with PETSc SNES | `deepearth/coupled.py` | T–u coupling handled by the solver, not by alternation |
| Exact Newton Jacobian: d eta/d edot, d eta/dT and the u·grad T term | `deepearth/coupled.py` | checked against finite differences to 1e-10 (`tests/test_nonlinear.py`) |
| Flow laws return eta, d ln eta/d ln edot and d ln eta/dT; the composite (harmonic) law combines them | `deepearth/rheology.py` | any law, Newtonian or not, works with Newton |
| Linear solver `block-direct`: FGMRES with block Gauss–Seidel [Stokes \| T] and an exact LU per block (two smaller LUs instead of one big one), Eisenstat–Walker tolerances | `LINEAR_PRESETS` | about 35% faster than one monolithic LU |

Every option stays user-selectable.

- `nonlinear_solver`:
  - `picard-newton` (default)
  - `newton`
  - `picard` (SNES defect correction)
  - `picard-split` (the original segregated loop, kept for reference)
- `linear_solver`: `block-direct` (default) or `direct`.
- Any PETSc option with the prefix `-coupled_` can be added on top, for
  example `-coupled_snes_monitor`, `-coupled_snes_linesearch_type l2`, or
  other `-coupled_ksp_*` and `-coupled_pc_*` options.
- Newtonian (linear) rheology goes through the same code with
  d eta/d edot = 0, and case 1 needs no nonlinear iteration.

**Picard-then-Newton details.** The Picard phase takes full steps, because
a Picard step is not a descent direction for |F|. A backtracking line search
on Picard steps fails at 1 km, and that was the first bug we found. Once
|F| < 1e-3 |F0|, the solver switches to Newton with a backtracking line
search. If Newton fails, it takes more Picard steps and tries Newton again.

## 3. Results

Wilson & van Keken (2023) case 2. Diagnostics agree with the original Picard
code to 0.01 °C / 0.01 mm/yr at every resolution.

| fm (km) | T dofs | before: Picard its / time | after: Picard+Newton its / time | speed-up |
|---|---|---|---|---|
| 2 | 12 042 | 62 / 19.8 s | 14+9 / 4.3 s | 4.6x |
| 1 | 46 233 | ~62 / 126 s | 12+7 / 17.8 s | 7.1x |
| 0.5 | 183 761 | ~65 / 381 s | 13+5 / 98 s | 3.9x |

Case 1 (isoviscous, one linear solve): 0.4 s / 1.8 s / 10.4 s at fm = 2 / 1 / 0.5.

At fm = 0.5 about 80% of the time is now spent in MUMPS factorisations
(two per iteration, about 170k unknowns each).

## 4. What did not work, and why

**Newton is not quadratic here (10–25 Newton steps from a cold start).**
Near zero strain rate the capped power law gives a viscous stress
σ = 2η(ε̇)ε̇ ≈ 2η_max (ε̇ − c ε̇^(2−1/n)), because η_max/η_disl ∝ ε̇^(1−1/n).
Its second derivative ∝ ε̇^(−1/n) is unbounded as ε̇ → 0 (Hölder, not Lipschitz, Jacobian), so Newton loses its
quadratic rate wherever the wedge is nearly stagnant. Regularising the strain
rate (ε̇ → sqrt(ε̇² + ε₀²)) restores fast Newton convergence, with 6 Newton
steps at ε₀ = 1e-2. But it changes the answer by up to 10 °C, so it is **not**
used. Pure Newton from the isoviscous guess stalls; that is why
Picard-then-Newton is the default. Anderson-accelerated Picard
(`-coupled_snes_type anderson` with a Picard npc) took a similar 22
iterations.

**Iterative Stokes (Schur complement + AMG) is slower than MUMPS in 2D.**

- On the wedge, the viscosity-weighted pressure-mass Schur preconditioner
  needed **71 FGMRES iterations even with exact inner solves**. The thin
  26.6° wedge corner and the coupling-point singularity give a poor inf-sup
  constant, so the mass matrix is a weak approximation of the Schur
  complement.
- On a unit box with an element-unaligned 1e4 viscosity jump, the
  generalised eigenvalues of (S, M_p/η) spread over [0.002, 0.99], against
  [0.14, 0.99] for an isoviscous box. This matches the breakdown at large
  viscosity ratios reported for ASPECT (Clevenger & Heister 2021).
- Up to ~400k unknowns, MUMPS was 7–15x faster than the best AMG
  configuration we tried (hypre, GAMG, nodal coarsening, inner CG).
- The coupled `iterative` preset was therefore removed until it is fixed.

Planned fixes, needed before 3D and large parallel runs:

1. Weighted BFBt / LSC Schur approximations (Rudi et al. 2017), which are
   robust to viscosity contrast.
2. GAMG with rigid-body near-null space on the velocity block.
3. Geometric multigrid once the mesh lives in DMPlex.

## 5. Compiled assembly, second round (December 2026)

Profiling the GPU runs and the Blankenbach time stepping showed that the
assembly was still a large share of the run time: 64 % of the GPU Stokes run
on Colab, and half of every time step of the coupled solver. Three changes:

| change | where |
|---|---|
| Linear-time symbolic phase: the sparsity pattern and the element-to-CSR map are built with a marker array over the local unknowns (no global sort, no global-size arrays), for any mix of element sizes | `deepearth/_c/kernels.c: csr_build`, used by `ParallelStokesProblem` and `CSRPattern` |
| Fused kernels: the Stokes system and its preconditioner in one pass; the coupled Jacobian (Picard or Newton, with the time-derivative and Crank-Nicolson terms), its preconditioner, the residual and the quadrature-point fields in C | `stokes_add2`, `coupled_qp`, `coupled_res`, `coupled_jac` |
| New values are written straight into PETSc's value arrays (`MatSeqAIJGetArrayWrite`; diagonal and off-diagonal blocks for MPIAIJ, through `MatMPIAIJGetSeqAIJ`) instead of `MatSetValuesCSR`; this works for the GPU matrix types too | `deepearth.linalg.CSRWriter` |

The numpy kernels stay as the fallback without a C compiler, and the tests
check that both give the same matrices and residuals to round-off
(`tests/test_assembly_kernels.py`).

One core of the development container, P2-P1 free-slip box at n = 512
(2.36 M unknowns, 70 M nonzeros per matrix):

| step | before | after |
|---|---:|---:|
| first assembly (symbolic + numeric) | 12.2 s | 5-6 s |
| symbolic phase alone | 8.0 s | 1.1-2.0 s |
| each later assembly | 3.1 s | 1.3-1.7 s |
| refill of the two PETSc matrices | 1.25 s | 0.13 s |

Coupled time stepping, Blankenbach case 2a with 64 cells, 20 steps: 30 s
before, 18 s after. The Jacobian went from 10.3 s to 1.5 s and the residual
from 4 s to 0.7 s. The rest is now the sparse direct solver.
Wilson & van Keken (2023) case 2 at 0.5 km: 116 s before, 99 s after, with the
same results to the last digit.

## 6. Parallel (MPI) status

Everything runs in parallel on distributed DMPlex meshes: Stokes (direct,
AMG and geometric multigrid), heat and the coupled nonlinear solver, for
every model. See [parallel.md](parallel.md) for the design, the checks
against serial runs and timings.

## 7. Fair timing comparison with CitcomCU and ASPECT (plan)

What the reference codes do:

- **CitcomCU** (Zhong 2006, JGR 111, B04409; Citcom lineage of Moresi &
  Gurnis 1996):
  - Q1–P0 elements on a regular Cartesian grid.
  - An Uzawa-type conjugate-gradient iteration on pressure.
  - Velocity solved by multigrid with Gauss–Seidel smoothing.
  - Nonlinear rheology by Picard iteration.
  - MPI domain decomposition.
- **ASPECT** (Kronbichler, Heister & Bangerth 2012; Clevenger & Heister 2021;
  Fraters et al. 2019 for Newton):
  - Q2–Q1 Taylor–Hood elements on adaptive octree meshes.
  - FGMRES with a block-triangular preconditioner: one AMG V-cycle (Trilinos
    ML), or a matrix-free GMG V-cycle with a Chebyshev smoother, for
    velocity, and a viscosity-weighted pressure mass matrix for the Schur
    complement.
  - Picard, or Picard → Newton with stabilisation.
  - GMG was 3x faster than AMG end to end on 18.5M dofs and needed 27–28
    iterations at all scales.

Rules for the comparison:

1. **Same problem and same accuracy.** Compare wall-clock time to reach a
   given error against an analytic or reference solution, not time per
   iteration or per dof. Q1–P0, Q2–Q1 and P2–P1 have different accuracy per
   dof.
2. **Same hardware and core count.** Report setup, assembly, solve and
   total time separately, plus peak memory.
3. **Problems every code can run:**
   - Stokes only: SolCx / SolKz (Zhong 1996 analytic solutions), and the
     ASPECT multi-sinker benchmark at viscosity ratios 1e2–1e6.
   - Convection (after time stepping is added): Blankenbach et al. (1989)
     and King et al. (2010).
   - Regional subduction (after the free-slip dynamic stage): Schmeling et
     al. (2008) free subduction.
   - Global: Kramer et al. (2021) annulus solutions (ASPECT has these
     benchmarks).
4. Build CitcomCU (small C/MPI code, builds in minutes) and ASPECT (deal.II;
   Docker image or spack) on the same machine, and script the runs in
   `benchmarks/timing/` so anyone can repeat them.

We have **not** run CitcomCU or ASPECT yet, so there is no head-to-head
number here. The fair first comparison is the multi-sinker/SolCx Stokes
solve, and it needs the robust iterative Schur solver from §4 first. In
2D at benchmark sizes, our direct-solver path is already the fast option.

## Direct or iterative: where `auto` switches (December 18, 2026)

With a geometric-multigrid hierarchy, `solver='auto'` used to keep MUMPS up to
60k unknowns per process everywhere. That limit came from the graded
subduction wedges, where MUMPS wins for longer. On regular box meshes the
crossover comes much earlier. Here are serial timings of the Stokes solve
(seconds, PETSc 3.19, P2-P1 unless noted, GMG with a Krylov rtol of 1e-8, best of 2):

| unknowns | iso MUMPS | iso GMG | SolCx MUMPS | SolCx GMG | T-dep MUMPS | T-dep GMG | Q2-Q1 iso MUMPS | Q2-Q1 iso GMG |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9.5k | 0.083 | 0.090 | 0.121 | 0.089 | 0.086 | 0.115 | 0.093 | 0.079 |
| 21k | 0.241 | 0.165 | 0.352 | 0.213 | 0.228 | 0.269 | 0.271 | 0.193 |
| 38k | 0.511 | 0.375 | 0.560 | 0.401 | 0.490 | 0.551 | 0.580 | 0.359 |
| 84k | 1.416 | 1.060 | 1.367 | 0.989 | 1.395 | 0.975 | 1.732 | 1.082 |
| 149k | 3.247 | 1.534 | 3.234 | 2.560 | | | | |

Both solvers reach the same discretisation error. `auto` now treats a mesh as
regular when its largest cell is at most 4 times the area of its smallest
(`deepearth.solvers.is_regular`; uniform boxes, and boundary-layer grading up
to about 0.6). On regular meshes it switches to GMG from 30k unknowns per
process. Graded meshes are different: on the Wilson & van Keken (2023) wedge
with a 3-level hierarchy (area ratios of 40 to 170 and more), MUMPS takes
0.10 / 0.41 / 2.6 s at 15k / 46k / 168k unknowns against GMG's 0.21 / 0.83 /
4.5 s (54-57 iterations). So graded meshes now keep the general limit of 200k
unknowns per process, as without a hierarchy (before: 60k). The coupled (u, p, T)
solver's `auto` is unchanged. The December 11 and 17 code-comparison runs
used the old 60k limit; at 30-60k unknowns the new choice is about 1.4x faster
on the isoviscous and SolCx boxes and about 10% slower with the 1e4
T-dependent viscosity.
