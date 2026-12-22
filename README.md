# DeepEarth

A PETSc-based subduction-zone modelling code, written in Python on top of
[petsc4py](https://petsc.org/release/petsc4py/). The plan is to cover
regional and global, 2D and 3D, kinematic and dynamic slabs, composite
non-Newtonian rheology with grain size, and parallel runs. Every stage is
verified and validated against published benchmarks before the next one
starts.

**Current stage: 2D models.** The code reproduces the Wilson & van Keken
(2023) and van Keken et al. (2008) subduction benchmarks (kinematic slab,
steady), the Blankenbach et al. (1989) convection benchmark (time-stepped
to steady state, with checkpoints and restarts) and the Tosi et al. (2015)
viscoplastic convection benchmark.

![case 1](docs/figures/wvk2023_case1.png)

## Install

The manual (`docs/`, built with Sphinx and published to GitHub Pages) has the
full instructions. The quickest route is Docker, which needs nothing else
installed; the image for each release is on the GitHub Container Registry:

```bash
docker run --rm -it -u $(id -u):$(id -g) -v "$PWD":/work \
    ghcr.io/vbhavsar16/deepearth:latest deepearth run model.yaml
```


Requirements for a native install: PETSc with petsc4py (MUMPS and hypre recommended), numpy, scipy,
matplotlib, gmsh (Python API), PyYAML, and h5py for XDMF output.

```bash
# conda-forge (Linux, macOS)
mamba env create -f environment.yml && mamba activate deepearth
pip install -e .
# or Debian/Ubuntu: apt install python3-petsc4py python3-yaml python3-h5py; pip install gmsh; pip install -e .
```

## Run a model from an input file

Models are described in YAML input files; no Python editing is needed.

```bash
deepearth template                                  # list the example inputs
deepearth template wvk2023_case2 > case2.yaml       # start from one
deepearth run case2.yaml                            # run it
deepearth run case2.yaml -s mesh.element_size=2     # change any parameter on the command line
mpirun -np 4 deepearth run case2.yaml              # every model runs in parallel (distributed mesh)
deepearth check case2.yaml                          # validate; print the input with all defaults
deepearth params                                    # every parameter, its default and units
```

A minimal input:

```yaml
model: kinematic_slab
mesh:
  element_size: 1.0          # km
rheology:
  law: dislocation           # constant | exponential | dislocation | diffusion | composite | citcom_sdepv
  prefactor: 28968.6
  activation_energy: 540.0e3
  stress_exponent: 3.5
  max_viscosity: 1.0e25
solver:
  nonlinear: auto            # auto | newton | picard-newton | picard | picard-split
output:
  format: xdmf               # xdmf | vtu | none
```

Mistakes are reported all at once, with a suggestion where a name is
misspelled:

```
deepearth: case2.yaml: 2 problem(s)
  rheology.stres_exponent: not a parameter of law dislocation; did you mean 'stress_exponent'?
  solver.nonlinear: 'newtn' is not one of auto, newton, picard-newton, picard, picard-split; did you mean 'newton'?
```

Each run writes, into `output.directory`:

- `<name>.xdmf` + `<name>.h5`: mesh and fields (temperature, velocity,
  pressure, viscosity, strain rate, region) with quadratic cells; open the
  `.xdmf` in ParaView or VisIt. `output.format: vtu` writes VTK files instead.
- `<name>_diagnostics.json`: scalar results (for the benchmark, T(200,-100),
  slab and wedge temperatures, Vrms), solver statistics and timings.
- `<name>_input.yaml`: the complete input with every default filled in;
  `deepearth run` on it repeats the run.

Time-dependent runs (`model: convection`) also write a time series
(`<name>_timeseries.csv`), snapshots with a ParaView/VisIt animation index
(`output.snapshot_every`), and checkpoints. An interrupted run continues
with `deepearth run model.yaml -s checkpoint.restart=latest`, on any number of
processes. See [docs/time_stepping.md](docs/time_stepping.md).

Every file records its provenance: DeepEarth version and git commit, PETSc version,
time, command line and the full input. The parameter reference is
[docs/parameters.md](docs/parameters.md).

The Python API stays available for scripting (`deepearth.models.run(cfg)`, or the
classes below), and `examples/run_wvk2023.py` still runs the benchmark directly:

```bash
python examples/run_wvk2023.py --case 1 --fm 1.0 --plot case1.png
```

### Linear solvers

Every Stokes solve takes `solver='auto' | 'direct' | 'iterative'`
(`deepearth/solvers.py`). `auto` uses MUMPS below 200k unknowns per process and
the iterative solver above, falling back to direct if it fails. The
iterative solver is FGMRES (modified Gram-Schmidt) with a block-triangular
Schur preconditioner; `krylov`, `velocity_pc` (hypre, gamg, lu, ...),
`schur_pc` (hypre, jacobi, lu, ...) and `velocity_its` are keyword options,
and any PETSc option (prefix `stokes_`) overrides them.

With nested structured meshes (`deepearth.gmg.structured_hierarchy`) passed as
`ParallelStokesProblem(mesh, hierarchy=H)`, the velocity block uses geometric
multigrid (`velocity_pc='gmg'`) and `auto` switches to the iterative solver
from 30k unknowns per process when the finest mesh is regular (largest cell
at most 4x the area of the smallest). On graded meshes such as subduction
wedges MUMPS stays faster for longer, so they keep the general 200k limit. `pc_reuse='never'|'always'|'adaptive'|k` keeps
the preconditioner across Picard iterations or time steps.

Unstructured hierarchies come from DMPlex regular refinement of a coarse
gmsh mesh (`deepearth.refine.refine_hierarchy`; region and boundary tags carry over),
e.g. `KinematicSlabModel(case, fm, nref=3)` or `run_wvk2023.py --nref 3`.

Nonlinear solves default to `method='auto'`: Newton first, falling back to
Picard-then-Newton if Newton stalls; `newton`, `picard-newton` and `picard`
stay selectable.

### Elements

P2-P1 (Taylor-Hood) triangles from `deepearth.fem`, or Q2-Q1 quadrilaterals from
`deepearth.quad` (`structured_quad_mesh`). Both go through the same Stokes code.

### GPUs

`ParallelStokesProblem(..., device='cuda')` (or `DEEPEARTH_DEVICE=cuda`) puts the
matrices, vectors, Krylov solver and multigrid on the GPU through PETSc
(CUDA, HIP or Kokkos builds). See [docs/gpu.md](docs/gpu.md) and the Google
Colab notebook `benchmarks/gpu/deepearth_gpu_colab.ipynb`.

### MPI

Under `mpirun` every model runs on a distributed mesh: a coarse mesh is
built on process 0, partitioned by PETSc DMPlex and refined in parallel, so no
process ever holds the fine mesh. Stokes, heat and the coupled nonlinear
solver assemble only the rows each process owns, and results are written in
pieces, one per process, joined by one XDMF (or PVTU) file. Answers equal the
serial ones to round-off. Details, the Python API and timings:
[docs/parallel.md](docs/parallel.md).

### Comparison with CitcomCU and ASPECT

[docs/code_comparison.md](docs/code_comparison.md) has every comparison
(isoviscous, T-dependent, power law, SolCx 1e6 jump; 1, 2 and 4 cores),
reproducible with `benchmarks/paper/run_all.sh`. Speed and solver notes are in
[docs/performance.md](docs/performance.md). Any PETSc
option can be appended. The Stokes solver has the prefix `stokes_`, the
heat solver `heat_`, for example:

```bash
python examples/run_wvk2023.py --case 1 --fm 2 \
  -stokes_ksp_type fgmres -stokes_pc_type fieldsplit -stokes_pc_fieldsplit_type schur \
  -stokes_pc_fieldsplit_schur_precondition a11 -stokes_fieldsplit_u_pc_type gamg \
  -stokes_ksp_converged_reason
```

## Tests

```bash
pytest -q
```

Continuous integration runs them on every pull request (conda-forge PETSc and
Ubuntu's PETSc 3.19, including a 2-process MPI run).

- `test_cornerflow.py`: Stokes against the analytic corner flow (rates h³ / h²).
- `test_heat_mms.py`: advection–diffusion manufactured solution (rate h³).
- `test_wvk2023_case1.py`: benchmark case 1 on a coarse mesh.
- `test_freeslip_box.py`: free-slip box with an analytic solution (rate h³).
- `test_nonlinear.py`: Newton Jacobian against finite differences, and the SNES solvers against the original Picard loop on case 2.
- `test_solvers.py`, `test_fast_paths.py`: direct/iterative/GMG solvers, Q2-Q1, C kernels, MPI, DMPlex refinement, the auto nonlinear mode.
- `test_inputfile.py`: input validation, the `deepearth` command, output files, serial = MPI.
- `test_distributed.py`: distributed meshes; Stokes, multigrid, the coupled solver and the `deepearth` command on 3 processes equal serial runs.
- `test_time_stepping.py`: orders of the time schemes, Blankenbach case 1a, checkpoint restarts (serial, and serial checkpoint continued on 3 processes), snapshot and time-series output.
- `test_vk2008.py`: van Keken et al. (2008) cases 1a, 1c, 2a (triangles and quadrilaterals) against the published codes, and on 3 processes.
- `test_tosi2015.py`: viscoplastic law derivatives against finite differences, the Tosi et al. (2015) viscosity, case 2 against the published codes, energy balance.

## Contributing and citing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CITATION.cff](CITATION.cff);
changes are listed in [CHANGES.md](CHANGES.md). Please cite the version you
used:

- Bhavsar, V. (2026). DeepEarth: PETSc-based modelling of subduction zones
  and mantle convection (version 1.1.0) [software]. Zenodo.
  https://doi.org/10.5281/zenodo.25403092
  (this DOI covers all versions; the Zenodo page lists the DOI of each one,
  for example 10.5281/zenodo.25403093 for version 1.0.0)

DeepEarth builds on this earlier work; please cite it too where relevant:

- Bhavsar, V., Jadamec, M., & Knepley, M. (2025). Influence of initial slab
  dip, plate interface coupling, and nonlinear rheology on dynamic weakening
  at the lithosphere-asthenosphere boundary. *Journal of Geophysical
  Research: Solid Earth*, 130(1), e2023JB028423.
  https://doi.org/10.1029/2023JB028423
- Bhavsar, V. *Two-Dimensional Modeling of the Dynamics of Non-linear Flow in
  Subduction Zones* (PhD dissertation).
  [ProQuest](https://www.proquest.com/openview/6908ade40047163cba3d310cc35dc073/1)
- Bhavsar, V., Jadamec, M., & Knepley, M. (2024). CitcomCUvbh23 (version 5)
  [software]. figshare. https://doi.org/10.6084/m9.figshare.25686465
  (the CitcomCU version used in the code comparisons)

## Docs

- [docs/design_notes.md](docs/design_notes.md): PETSc study, Python/C choice,
  model formulation, verification survey, results, roadmap.
- [docs/time_stepping.md](docs/time_stepping.md): time schemes, step control,
  checkpoints and restarts.
- [docs/benchmarks.md](docs/benchmarks.md): Blankenbach et al. (1989),
  van Keken et al. (2008) and Tosi et al. (2015) results.
