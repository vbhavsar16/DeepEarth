# Design and research notes — step 1: 2D kinematic-slab models

*Status: December 2026, first working version (`deepearth` 0.1.0).*

This note records what was learned while setting up the project, the design
decisions taken for the first code, how the code is verified and validated,
and what comes next. It is a working document. Update it as the code grows.

## 1. Goal and staged plan

The long-term target is one subduction modelling code that covers what is now
spread over CitcomCU/CitcomS, ASPECT, Underworld, LaMEM, pTatin3D, TerraFERMA
and others, with documentation. It should handle regional and global domains,
2D and 3D, composite non-Newtonian rheology with grain size, kinematic or
free-slip/dynamic slabs, and parallel runs, and it should import geometry and
thermal data from other models.

The build order (each stage verified before moving on):

1. **2D kinematic slab, steady state** (this step): prescribed slab velocity,
   Stokes flow in the mantle wedge, heat advection–diffusion everywhere.
2. 2D kinematic, time dependent; geometry from real margins (Syracuse et al.
   2010 style slab tables); composite rheology (diffusion + dislocation +
   cap, then grain-size evolution).
3. 2D dynamic (buoyancy-driven) subduction with free-slip / free-surface
   boundaries; Picard → Newton (SNES).
4. 2D cylindrical / global annulus.
5. 3D regional (grid builder in the spirit of TECTMod_3D), then 3D spherical.

## 2. What PETSc gives us (and what it doesn't)

PETSc provides parallel data structures and solvers:

- **Vec/Mat, KSP, PC, SNES, TS**: distributed linear algebra, Krylov solvers,
  preconditioners, nonlinear (Newton, with line search) and time steppers.
  Everything is selectable at run time through the options database, so a
  solver can be changed without touching code.
- **PCFIELDSPLIT**: block preconditioners for saddle-point problems such as
  Stokes (Schur complement with a viscosity-scaled pressure mass matrix,
  multigrid on the velocity block). This is the standard scalable approach
  for variable-viscosity Stokes in geodynamics (May & Moresi 2008; Brown et
  al. 2012; used by pTatin3D and LaMEM).
- **Multigrid**: GAMG (algebraic, built in), hypre BoomerAMG, and geometric
  MG on structured grids.
- **Direct solvers**: MUMPS, SuperLU_DIST, UMFPACK through `-pc_factor_mat_solver_type`.
- **Mesh managers (DM)**:
  - `DMDA`: structured, logically rectangular grids. Simple and fast, but
    hard to fit a dipping slab interface.
  - `DMStag`: staggered structured grids (finite-volume/finite-difference
    Stokes, as in LaMEM-type codes).
  - `DMPlex`: unstructured meshes (triangles/tets/quads/hexes) with
    parallel distribution, overlap, labels for boundaries and regions, and
    `PetscFE` finite elements. This is the route to unstructured, parallel 2D/3D.

**Python or C?** petsc4py exposes essentially the whole PETSc API (Vec, Mat,
KSP, SNES, TS, DMDA/DMStag/DMPlex, options database) from Python, and runs
under MPI with mpi4py. PETSc does **not** force us to write the model in C.
The one place where C is effectively required is the `PetscDS` pointwise
residual/Jacobian callbacks used by DMPlex+PetscFE assembly: they must be C
function pointers, and Python callbacks there would be far too slow.

**Decision: hybrid, Python first.**

- Model setup, geometry, boundary conditions, rheology, nonlinear loops,
  I/O and diagnostics are Python.
- Element integrals are written as vectorised numpy (einsum over all cells at
  once), so the arithmetic runs in compiled code. Global matrices go to
  PETSc, and all solves are PETSc (MUMPS by default, fieldsplit/AMG through
  options).
- If profiling shows assembly is the bottleneck (likely in 3D), the element
  kernels move to C (or Cython/numba) behind the same Python interface. For
  3D parallel runs the mesh moves to DMPlex (from petsc4py). The physics
  modules stay unchanged.

This keeps the code readable and easy to extend (the user's preference)
without giving up PETSc's solvers. An alternative worth reconsidering
before the 3D stage is to build on a Python FE layer that already generates
C kernels on top of PETSc (FEniCSx/dolfinx, which TerraFERMA's successor
`fenics-sz` uses, or Firedrake). That would trade some control for much
less code to maintain.

## 3. The 2D kinematic-slab model (implemented)

Equations (non-dimensional, steady state):

- Stokes in the wedge: −∇·(2η ε̇(u)) + ∇p = 0, ∇·u = 0.
- Stokes in the slab, with the slab-top velocity prescribed. The result is
  rigid translation, as in the benchmark papers.
- Heat: ρc_p u·∇T = ∇·(k∇T) + H, with crustal k and H in the overriding plate.

Discretisation: P2–P1 Taylor–Hood triangles for Stokes, P2 Galerkin for T,
on a gmsh mesh that conforms to the slab top, the plate base, the crustal
layer and the diagnostic regions. The wedge and slab velocities are solved on
separate sub-meshes, so velocity is discontinuous across the decoupled part
of the slab–wedge interface, which is the usual approach (TerraFERMA,
fenics-sz). Temperature is continuous on the full mesh.

The nonlinear rheology (case 2) is solved as one coupled (u, p, T) system
with PETSc SNES: Picard steps, then Newton with an exact Jacobian
(`deepearth/coupled.py`). It takes about 20 iterations instead of 62, and is 4–7x
faster overall. The original segregated Picard loop is kept as
`nonlinear_solver='picard-split'`. See `docs/performance.md`.

Code layout:

| module | content |
|---|---|
| `deepearth/fem.py` | P2/P1 basis, quadrature, `P2Mesh` (from a P1 triangulation), sub-meshes, point location/evaluation |
| `deepearth/meshing.py` | gmsh → `P2Mesh` with named regions and boundaries |
| `deepearth/linalg.py` | COO→PETSc AIJ, Dirichlet elimination, KSP from options |
| `deepearth/assembly.py` | fixed CSR pattern, one-`bincount` numeric assembly |
| `deepearth/coupled.py` | coupled steady Stokes + heat with SNES (Picard / Newton / Picard→Newton) |
| `deepearth/stokes.py` | Taylor–Hood Stokes, field-split index sets, strain-rate invariant |
| `deepearth/heat.py` | steady advection–diffusion |
| `deepearth/rheology.py` | diffusion / dislocation creep, harmonic composite |
| `deepearth/analytic/cornerflow.py` | Batchelor corner-flow solution |
| `deepearth/benchmarks/wvk2023.py` | benchmark geometry, BCs, driver, diagnostics |

## 4. How the community verifies and validates these models

Verification (is the equation solved correctly?):

1. **Method of manufactured solutions (MMS)**: choose an exact field, derive
   the source term, and check the error converges at the theoretical rate
   for the element. This is the standard code-verification tool (Roache;
   Salari & Knupp). For P2 temperature, expect L2 error ~ h³.
2. **Analytic Stokes solutions**: Batchelor (1967) corner flow, which is
   exactly the kinematic wedge flow used by McKenzie (1969) and case 1a of
   van Keken et al. (2008). Also Moresi et al. (1996) "SolCx/SolKz" sharp
   viscosity-jump solutions (used by Underworld/ASPECT), and Kramer, Davies
   & Wilson (2021, GMD) analytic solutions in cylindrical/spherical shells
   (the `assess` package) for the global stage.
3. **Convergence under mesh refinement** of benchmark diagnostics.

Validation / inter-code comparison (community benchmarks):

- **Subduction thermal structure, kinematic slab**: van Keken et al. (2008,
  PEPI 171) cases 1a/1b/1c/2a/2b (45° slab, coupling at 50 km, T(11,11)
  plus slab and wedge L2 norms). It was updated and corrected by **Wilson &
  van Keken (2023) / van Keken & Wilson (2023, PEPS)**: 26.6° slab, crust
  with heat production, coupling at 80 km, and diagnostics T(200,−100),
  slab-top average, wedge average and wedge V_rms. Reference values come
  from TerraFERMA and Sepran at three resolutions. This is the benchmark
  we use first.
- **Thermal convection**: Blankenbach et al. (1989) and King et al. (2010)
  for the dynamic stage. Zhong et al. (2008) for 3D spherical shells.
- **Free (dynamic) subduction**: Schmeling et al. (2008, PEPI 171), a
  slab sinking with a free surface / "sticky air". Crameri et al. (2012)
  for free-surface treatments.
- **Visco-plastic convection**: Tosi et al. (2015, G3).
- **Real-margin suites**: Syracuse, van Keken & Abers (2010) and van Keken
  et al. (2011) geometries and slab-top temperatures for 56 subduction
  zones. These are a natural next test and the input format for "convert
  other models' data".

## 5. Results so far

Verification (`pytest tests`):

| test | quantity | observed rate | expected |
|---|---|---|---|
| corner flow, Dirichlet on all sides | velocity L2 | 2.9–3.0 | 3 |
| | pressure L2 (mean-free) | 1.8–2.0 | 2 |
| heat MMS (advection + variable k + source) | T L2 | 3.0 | 3 |

Validation (Wilson & van Keken 2023 benchmark): full resolution tables for
both elements next to the published TerraFERMA and Sepran values are in
`docs/benchmarks.md`.

Case 1 agrees with TerraFERMA to within 0.1 °C at every resolution.
For case 2, T(200,−100) and T_s agree to about 0.1 °C at 0.5 km; T_w and
V_rms sit with Sepran, a few °C and 1 % above TerraFERMA, inside the
spread between the two reference codes. The Kelvin offset is 273 K as in the
paper's Table 2.

Solver notes (see also `docs/performance.md`): the default 2D solve is MUMPS LU. A Schur-complement
fieldsplit (exact velocity block, pressure mass-matrix Schur preconditioner)
converges in ~65 FGMRES iterations. With GAMG on the velocity block it needs
~190, so the iterative preconditioner still needs tuning (near-nullspace,
smoother, mesh grading). This matters for 3D.

## 6. Next steps

1. ~~Newton (SNES) for non-Newtonian rheology~~ (done, `docs/performance.md`); diffusion creep + composite in the benchmarks.
2. Time-dependent heat (TS), and the van Keken et al. (2008) cases for
   completeness.
3. General slab geometry from tabulated slab surfaces (Slab2 / Syracuse
   et al. 2010), and a geometry/grid builder.
4. Parallel assembly on DMPlex; tune fieldsplit + GAMG/hypre preconditioners.
5. Dynamic slab (buoyancy) with free-slip, then Schmeling et al. (2008).

## References (short)

- Batchelor (1967), *An Introduction to Fluid Dynamics*.
- Blankenbach et al. (1989), GJI 98.
- Brown et al. (2012), Composable linear solvers for multiphysics, ISPDC.
- Crameri et al. (2012), GJI 189.
- Dalcin et al. (2011), Parallel distributed computing using Python (petsc4py), Adv. Water Res. 34.
- King et al. (2010), GJI 180.
- Kramer, Davies & Wilson (2021), GMD 14.
- May & Moresi (2008), PEPI 171.
- McKenzie (1969), GJRAS 18.
- Schmeling et al. (2008), PEPI 171.
- Syracuse, van Keken & Abers (2010), PEPI 183.
- Tosi et al. (2015), G3 16.
- van Keken et al. (2008), A community benchmark for subduction zone modeling, PEPI 171.
- van Keken & Wilson (2023), An introductory review of the thermal structure of subduction zones: II, PEPS 10, doi:10.1186/s40645-023-00588-6.
- Wilson & van Keken, *fenics-sz* (Jupyter book, https://cianwilson.github.io/fenics-sz/).
- Zhong et al. (2008), G3 9.
