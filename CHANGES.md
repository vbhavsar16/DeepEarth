# Changes

DeepEarth uses [semantic versioning](https://semver.org): MAJOR.MINOR.PATCH, where a
MINOR release adds features without breaking input files, and a MAJOR release
may change them (listed here under "Breaking").  The version is set in
`deepearth/__init__.py`.

## Unreleased

- `subduction_ic`: corrected weak zones. The trailing-edge weak layer now lies against the left wall by default
  (`weak_zone.trailing_edge_position: 0`, was 500 km), and the plate interface is a band of uniform thickness along the slab
  top with a rounded end. New options `weak_zone.placement` (centered, above) and `weak_zone.profile` (sigma, gaussian,
  plateau), and `mesh.trailing_edge_size` for the cells across the trailing-edge layer. The check plot shows the weak-zone
  field. `placement: above`, `profile: plateau` and `trailing_edge_position: 500` come closest to the zones of 1.1.0.

## 1.1.0 (2026-12-22)

Archived on Zenodo (<https://doi.org/10.5281/zenodo.25544324>). Input files for 1.0.0 run
unchanged.

- Comparison with ASPECT and CitcomCU rerun for all three codes on one machine (Dec 22 2026): on one core and at equal
  accuracy DeepEarth is 1.3-3.7x faster than ASPECT with variable viscosity and 2.9-8.2x with the power law. See docs/code_comparison.md.
- Faster default solver for the box models (`box`, `solcx`, `solkz`): with `velocity_preconditioner: auto`
  they now give the solver their nested meshes, so it uses geometric multigrid from 30k unknowns instead of
  MUMPS up to 200k per process (SolCx at 592k unknowns on 4 processes: 14 s -> 3.7 s).
- `convection3d.perturbation_y_weight`: reaches the second steady state of Busse case 1a.
- New model `subduction_ic` (template `subduction_ic`): the initial-condition builder for dynamic
  subduction models. Plate-model or half-space temperatures bent into an analytic or point-defined slab,
  plate-interface and trailing-edge weak zones, mantle layers, a graded tensor-product mesh, Gaussian
  smoothing, XDMF/HDF5 output and a check plot. See docs/initial_conditions.md.
- 3D: Q2-Q1 hexahedra on rectilinear boxes (`deepearth.hex`), 3D Stokes with geometric multigrid
  (`deepearth.stokes3d`), and the new model `convection3d` (templates `busse_1a`, `busse_2`): steady 3D
  convection by Anderson-accelerated Picard iteration, with the Busse et al. (1994) benchmark
  diagnostics. 3D fields are written as linear hexahedra (each Q2 cell split in eight) for ParaView.
  Template `blankenbach_3d`: Blankenbach case 1a rolls in a 1 x 0.4 x 1 box (the 3D case of the GAUZZ paper).
- MPI for 3D boxes (`deepearth.hexdist`): block partition, owner-computes assembly, distributed multigrid.
- Faster multigrid setup and mesh building: point location for the multigrid transfers is compiled (P2-P1 at 2.4 million
  unknowns: 2.4 s -> 0.95 s), structured meshes are built 4x faster.
- Scaling results on one node with 64 CPU cores and eight A100 GPUs (`results/gpu/a100_node_2026-12-22`, docs/gpu.md) and the
  scripts to repeat them on a rented machine (`benchmarks/scaling/rental`).
- Fixed: `OwnedRows.to_local` could hang on several processes when one process's local numbering equalled
  the global one.

## 1.0.0 (2026-12-19)

First public release, archived on Zenodo
(<https://doi.org/10.5281/zenodo.25403093>). Changes since 0.1.0 (internal):

### Breaking
- The code is renamed from saa to **DeepEarth**: the Python package is
  `deepearth`, the command `deepearth` (`deepearth run model.yaml`), the
  environment variables `DEEPEARTH_*` (were `SAA_*`) and the cache
  `~/.cache/deepearth`. Input files are unchanged. The `code` field of the
  stored benchmark results (`results/`) was relabelled the same way; their
  numbers are unchanged, and raw run logs keep the old name.
  CitcomCU binaries built with the SolCx patch before the rename read
  `SAA_XJUMP`; rebuild them with the current patch (`DEEPEARTH_XJUMP`), and
  rebuild the ASPECT plugin (`libdeepearth_box`).
- `deepearth --version`.

### Changed
- `solver: auto` with a multigrid hierarchy switches to the iterative Stokes
  solver from 30k unknowns per process on regular meshes (largest cell at most
  4x the smallest; was 60k), where GMG overtakes MUMPS much earlier. On
  graded meshes such as subduction wedges MUMPS stays faster, so they now
  keep the general 200k limit (was 60k). Measurements in docs/performance.md.

- First Stokes assembly about 1.8x faster (2.36M unknowns, one core: 7.3 s
  -> 3.9 s; emulated device path 7.3-8.5 s -> 4.7 s): the element-to-CSR map
  is int32 (half the memory traffic, no conversion for the GPU), Dirichlet
  bookkeeping and the pressure block's pattern are compiled, and serial
  matrices are created on DeepEarth's CSR arrays without a copy.

### Added
- Manual (Sphinx, `docs/`): installation, quick start, cookbooks for every
  template, user guide, verification, API reference and a maintainer release
  guide; built on every pull request and published to GitHub Pages from
  `main` (`.github/workflows/docs.yml`).
- Docker image with PETSc (MUMPS, hypre), Open MPI, gmsh and DeepEarth
  (`Dockerfile`), pushed to the GitHub Container Registry on release tags
  (`.github/workflows/docker.yml`).
- conda-forge recipe ready for submission (`packaging/conda-forge`).
- Time stepping (`deepearth.transient`): `TransientCoupledProblem` solves the
  energy equation and the flow together, fully implicitly, with BDF2
  (variable step), BDF1 or Crank-Nicolson. `TimeStepper` has adaptive steps
  by local-error control (and optional CFL), a time predictor for Newton,
  solver objects that persist across steps with a lagged preconditioner, and
  it stops at an end time or at a steady state.
- Checkpoints and restarts (`deepearth.transient.Checkpointer`): one file per
  process plus an index written last, every N steps, every N wall-clock
  minutes and at the end. Restarts match nodes by position, so a run can
  continue on another number of processes.
- `model: convection`: time-dependent Boussinesq convection in a box from the
  input file, with `time`, `checkpoint` and `output.snapshot_every` options,
  a per-step time series (CSV) and an XDMF/PVD time-series index for
  ParaView. Templates for the five Blankenbach et al. (1989) cases and a
  general convection example.
- Blankenbach et al. (1989) benchmark (`deepearth.benchmarks.blankenbach`), with
  Nu from the consistent boundary flux.
- van Keken et al. (2008) subduction benchmark, cases 1a-2b
  (`deepearth.benchmarks.vk2008`).
- The exponential flow law takes a `depth_coefficient`
  (eta = eta0 exp(-gamma (T - T0) + c depth)); every flow law accepts depth.
- `mesh.grading` (boundary-layer refinement) and `mesh.refinements` for the
  convection model.
- Distributed meshes (`deepearth.distributed.DistributedMesh`): a coarse mesh on
  process 0 is partitioned by DMPlex and refined in parallel, with one overlap
  layer per process; global numbering from the DMPlex star forest. Stokes
  (`ParallelStokesProblem(dist_mesh)`, including geometric multigrid on the
  distributed levels) and the coupled velocity-pressure-temperature SNES
  solver (`SteadyCoupledProblem(..., dist=...)`) run on it. Every model runs
  under `mpirun` (`mesh.partitioning: auto | distributed | replicated`);
  output is written in per-process pieces with one XDMF/PVTU index.
- The coupled nonlinear (velocity, pressure, temperature) solver supports
  Q2-Q1 quadrilaterals, so nonlinear boxes run with `mesh.element: q2q1`.
- Quadrilateral (Q2-Q1) meshes and the segregated `picard-split` loop run on
  distributed meshes too; `DistributedMesh.submesh` (e.g. the wedge, with its
  own numbering and multigrid levels) and a distributed `HeatProblem`.
- The pressure null space is pinned at a location (`pin_pressure(point)`), so
  the answer does not depend on how the mesh is partitioned.
- YAML input files: `deepearth run model.yaml`. One schema (`deepearth/params.py`) defines
  every parameter, its default, units and documentation; unknown keys, wrong
  types and out-of-range values are all reported at once, with suggestions
  for misspelled names. `-s section.key=value` overrides any parameter;
  PETSc options pass through.
- `deepearth check`, `deepearth params` (the reference, also in `docs/parameters.md`) and
  `deepearth template` (six example inputs: Wilson & van Keken 2023 cases 1 and 2,
  isoviscous, temperature-dependent and power-law boxes, SolCx).
- Output as XDMF + HDF5 (ParaView, VisIt) or VTK `.vtu`, with quadratic cells.
  Every output records its provenance: DeepEarth version and git commit, PETSc
  version, time, command line and the complete input. The resolved input is
  written next to the results and reruns the same model.
- Rheology from input files: constant, exponential (Frank-Kamenetskii),
  dislocation, diffusion, composite and CitcomCU's stress-dependent law, with
  an optional harmonic viscosity cap.
- Kinematic-slab model takes any flow law and Stokes solver settings, and uses
  geometric multigrid on DMPlex-refined meshes.
- Kinematic-slab model on Q2-Q1 quadrilaterals (`mesh.element: q2q1`): gmsh
  makes an all-quadrilateral mesh and DMPlex refines it. It matches the P2-P1
  results to 0.04 K at 0.5 km (Wilson & van Keken 2023, case 2).
- `DistributedMesh.from_replicated`: a mesh every process holds is shared out
  like a distributed one, so `mesh.partitioning: replicated` runs every model,
  element and solver under MPI.
- Geometric multigrid on the velocity block inside the coupled nonlinear
  solver (`SteadyCoupledProblem(..., hierarchy=...)`, `velocity_pc`), and a
  GPU option for it (`device=`, `solver.device`).
- Point location in any mesh of convex quadrilaterals (`Q2Mesh.locate`), and
  `Q2Mesh.submesh`.
- `solver.picard_relaxation`: under-relaxed (log-viscosity) segregated Picard.
  The kinematic slab's `auto` method falls back to it, then to Newton, when the
  coupled solver fails from the isoviscous guess (very coarse meshes).
- Continuous integration (GitHub Actions): conda-forge PETSc on Linux (macOS
  weekly) and Ubuntu's PETSc 3.19, including a 2-process MPI run.
- `environment.yml`, `CONTRIBUTING.md`, `CITATION.cff`.

- Faster assembly: a linear-time symbolic phase in C for any mix of element
  sizes, a fused Stokes system/preconditioner kernel, compiled kernels for the
  coupled Jacobian, residual and quadrature-point fields, and refills written
  straight into PETSc's matrix value arrays (`deepearth.linalg.CSRWriter`, also for
  GPU matrix types). First Stokes assembly at 2.4 M unknowns 12 s -> 6 s;
  coupled time stepping about 40 % faster. Numpy kernels remain the fallback.
- Stokes assembly on the GPU (`deepearth.device`; `ParallelStokesProblem(...,
  assembly=)`, input `solver.assembly: auto | host | device`): element
  matrices, Dirichlet elimination and matrix values are computed on the GPU
  (CUDA or HIP kernels compiled on first use), so only the viscosity crosses
  to the device each assembly.
- Viscoplastic flow law (`law: viscoplastic`): wraps any flow law with a
  yield stress, eta_plast = min_viscosity + yield_stress / strain rate,
  combined by `harmonic_mean` (Tosi et al. 2015), `harmonic` or `minimum`,
  with the strain rate taken as the second invariant or as sqrt(e_ij e_ij).
  Exact Newton derivatives for every combination.
- Tosi et al. (2015) viscoplastic convection benchmark, cases 1-4 and 5a
  (`deepearth.benchmarks.tosi2015`, templates `tosi2015_1` ... `tosi2015_5a`), with
  the published values of all ten codes for comparison. For the periodic
  case 5a the run reports the period and the extremes over its last four
  cycles (`deepearth.benchmarks.tosi2015.periodic_summary`).
- `model: solkz` and `deepearth.benchmarks.solkz`: the SolKz benchmark (viscosity
  varying smoothly by 1e6 in depth) on P2-P1 or Q2-Q1, serial or MPI. The GPL
  analytic solution is built from an ASPECT checkout
  (`benchmarks/solkz/build_solkz_lib.sh`) and is not shipped.
- A manufactured-solution test for Stokes with a variable viscosity
  (`tests/test_stokes_mms.py`): h^3 velocity and h^2 pressure on triangles
  and quadrilaterals.
- More convection diagnostics: Nu at the bottom (consistent flux), the
  energy balance (W = integral of T u_z, Phi/Ra and their mismatch), the
  viscosity range, and the RMS and maximum surface velocity. The time series
  (`<name>_timeseries.csv`) also records Nu at the bottom, W and Phi/Ra.

### Fixed
- The iterative Stokes solver's 'upper' Schur factorization took its
  off-diagonal blocks from the preconditioning matrix P, whose B and B^T
  blocks are zero, so it acted as a block-diagonal preconditioner. A is now
  the preconditioning matrix too (P's velocity block is A's) and P's pressure
  block (-Mp/eta) is given as the Schur preconditioner: 30-40 % fewer
  iterations (T-dependent box, n=512: 50 -> 32; solve 49 -> 37 s), and the
  second full matrix and its velocity-block copy are gone (peak memory at
  2.4M unknowns 10.9 -> 9.5 GB). `assemble()` on the compiled path now
  returns that pressure block as P.
- The same Schur fix for the serial `StokesProblem` (freeslip_box, SolCx,
  SolKz, slab models) and for `ParallelStokesProblem` without a C compiler
  (shared helper `linalg.schur_pressure_pre`): SolKz 39-40 -> 22-25
  iterations. A test checks that all three paths take the same iterations.
  The coupled solver's three-field split was checked and is not affected
  (its preconditioning matrix keeps every off-diagonal coupling).

### Benchmarks (Dec 17)

- Code comparison rerun for DeepEarth after the Schur fix (`docs/code_comparison.md`,
  `results/comparison/`): 1.1-2.3x faster than ASPECT at equal accuracy on the
  T-dependent and SolCx boxes, 3-4.4x on the power law; on 4 cores at 592k
  unknowns 2.2-3.1 s against ASPECT's 4.0-6.0 s.
- Wilson & van Keken (2023) resolution table for both elements next to the
  published TerraFERMA and Sepran values (`docs/benchmarks.md`).
- Fully coupled manufactured solution (T- and strain-rate-dependent
  viscosity, buoyancy, advection, variable conductivity): optimal rates on
  P2-P1-P2 and Q2-Q1-Q2 (`tests/test_coupled_mms.py`). `SteadyCoupledProblem`
  takes an optional fixed `body_force`.
- The Stokes solver keeps less per nonzero between assemblies (no row and
  global-column copies, 32-bit local columns, no copy of the shape-function
  derivatives in serial): one 2.4M-unknown P2 solve peaks at 8.6 GB instead of
  10.3 GB, which fits Colab's 12 GB.
- Kinematic slab with `velocity_pc='gmg'` crashed in the slab solve, which has
  no mesh hierarchy; the slab now ignores that setting.
- The `iterative` coupled preset failed under MPI (ILU is serial in PETSc); the
  temperature block now uses block-Jacobi ILU.
- Quadrilateral point location could return a wrong cell for a point outside
  a candidate cell when Newton had not converged; the map is now checked.
- The coupled solver's iterative linear solves now stop at an absolute
  residual of 1 % of the Newton target. Before, the relative tolerance could
  ask for a residual below round-off one step from convergence; the Krylov
  solver then stagnated to its iteration limit and Newton was reported as
  failed. Whether that happened depended on the CPU's BLAS kernels. A
  `ksp_atol` option still overrides it. A failed solve now also reports the
  residual it reached and PETSc's reason.
- GPU assembly failed on its first write (PETSc error 74) because the
  matrix had no device copy yet; it is now created first. Found on a Colab T4.
- Stokes problems built one after another in one process (a resolution
  sweep) kept the earlier problems' PETSc objects, about 0.4 GB each at 150k
  unknowns: petsc4py parks objects on a parallel communicator until
  `garbage_cleanup`. A new `ParallelStokesProblem` now frees them first
  (`deepearth.linalg.release_garbage`), which also fixes a GPU out-of-memory error
  at 2.4 M unknowns.
- PETSc 3.26 renamed the modified Gram-Schmidt option; DeepEarth uses
  `ksp_orthogonalization mgs` there, so no deprecation warning.

### Changed
- The coupled nonlinear solver defaults to `auto` (Newton, with a
  Picard-then-Newton fallback).

## 0.1.0

First version: 2D steady kinematic-slab models (Wilson & van Keken 2023
benchmark), P2-P1 and Q2-Q1 Stokes, coupled Newton/Picard solver, MPI Stokes,
GPU support through PETSc, comparisons with CitcomCU and ASPECT.
