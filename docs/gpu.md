# Running DeepEarth on GPUs

DeepEarth reaches GPUs through PETSc. No DeepEarth code is written for a particular GPU. The
same Python solve runs on CUDA (NVIDIA), HIP (AMD) or Kokkos devices when PETSc
was built with them.

```python
st = ParallelStokesProblem(mesh, hierarchy=H, device='cuda')   # or $DEEPEARTH_DEVICE=cuda
u, p = st.solve(eta, f)
```

## What runs where

| step | device |
|---|---|
| mesh, partition, symbolic assembly (sparsity pattern, element-to-matrix map) | CPU, once |
| element matrices, Dirichlet elimination, matrix values (Stokes solver) | GPU (`deepearth.device`, compiled with `nvcc`/`hipcc` on first use), timed as `t_assemble`; `assembly='host'` forms them on the CPU instead |
| system and preconditioner matrices | GPU (`aijcusparse` / `aijhipsparse` / `aijkokkos`, converted once after the first fill) |
| FGMRES, Schur fieldsplit, vectors | GPU |
| velocity block: geometric multigrid | GPU: Chebyshev/Jacobi smoothers, Galerkin PtAP coarse operators, prolongations |
| velocity block without a mesh hierarchy: GAMG | GPU (setup partly on the CPU) |
| Schur block Mp/η | GPU, Jacobi. Mp/η is spectrally equivalent to its diagonal, so this costs a few more iterations but no host transfer |
| coarsest multigrid level (a few hundred unknowns) | CPU, redundant LU |

On a device `solver='auto'` always picks the iterative solver, because sparse
direct solvers stay on the host. Every choice can still be overridden, for
example `velocity_pc='gamg'`, `schur_pc='hypre'` (when hypre was built with
CUDA), or any PETSc option with the `stokes_` prefix.

### The coupled nonlinear solver

`SteadyCoupledProblem(..., device='cuda')` (input files: `solver.device`)
puts the Newton/Picard Jacobian, its preconditioning matrix and the SNES
vectors on the device; assembly stays on the CPU. `linear_solver='auto'`
then means the `iterative` preset: FGMRES with the [u | p | T] block
Gauss-Seidel split, geometric multigrid on the velocity block when a mesh
hierarchy exists, GAMG otherwise, Jacobi on Mp/η and block-Jacobi ILU-GMRES
on the temperature. Give a hierarchy on GPUs: on the power-law box GAMG needs
about twice BoomerAMG's outer iterations even with the tuned defaults
(threshold 0.05, Chebyshev window 0.2-1.1, two sweeps; PETSc's own defaults
need ten times as many), while GMG needs fewer than BoomerAMG.
This path is checked with a CPU stand-in for the device matrix type
(`tests/test_quads_and_solvers.py::test_coupled_device_path`); it still has to
be timed on a real GPU.

### Assembly on the GPU

On Colab's T4, CPU assembly was 64 % of a GPU Stokes run (below). With
`device='cuda'` or `'hip'` the Stokes solver now forms the element matrices on
the GPU (`assembly='auto'`, the default; input files: `solver.assembly`):

1. once: the basis gradients, quadrature weights and the slot of every
   element-matrix entry in the CSR value array are copied to the GPU;
2. every assembly: only the viscosity at the quadrature points goes to the
   GPU; one thread per element row forms that row and adds it to the system
   and preconditioner values with atomic adds; Dirichlet rows and columns
   are eliminated on the GPU; the values are written straight into PETSc's
   device matrices (`MatSeqAIJCUSPARSEGetArrayWrite`, or the HIP version; for
   MPI matrices the diagonal and off-diagonal blocks).

The kernels (`deepearth/_c/device_kernels.cu`) are compiled on first use with
`nvcc` (`$NVCC`, `$DEEPEARTH_CUDA_ARCH`, default `-arch=native`) or `hipcc`
(`$HIPCC`) into the DeepEarth cache. Without a compiler, `assembly='auto'` falls
back to CPU assembly; `assembly='device'` stops with the compiler's error.
The same source compiled for the CPU (`assembly='emulate'`) runs the
identical element code over host matrices; the tests use it to check the GPU
arithmetic against the CPU kernels in serial and with MPI. The coupled
nonlinear solver still assembles on the CPU.

## Trying it on Google Colab (free T4 GPU)

Open `benchmarks/gpu/deepearth_gpu_colab.ipynb` in Colab and pick a T4 GPU runtime.
The notebook:

1. installs conda-forge PETSc 3.25 built with CUDA (`petsc=3.25.*=cuda12_real*`, CUDA 12.6) and petsc4py into `/content/env` with micromamba (condacolab's pixi-based release fails on Colab);
2. clones the DeepEarth repository (a private development copy asks for a GitHub token);
3. builds the SolCx analytic solution from ASPECT's source (GPL, so not shipped);
4. runs `benchmarks/gpu/gpu_scaling.sh`: the isoviscous, T-dependent and SolCx
   boxes at n = 64 to 512 (37k to 2.4M unknowns) on 1 CPU core, on all CPU
   cores with MPI, and on the GPU with GMG and with GAMG;
5. draws `gpu_scaling.png/pdf` with `benchmarks/gpu/plot_gpu.py` and downloads
   `gpu_results.zip`, which also has `-log_view` profiles of the CPU and GPU runs.
   The results are written to `deepearth_gpu_results_v2` in your Google Drive as they
   come, so a runtime disconnect does not lose them. Running step 4 again does only
   the runs that are not in `gpu_scaling.jsonl` yet (`gpu_scaling.sh` passes
   `skip=` to `deepearth_sweep.py`), so a lost runtime costs only the run it was on.

The script runs the GPU cases twice: with GPU assembly (the default) and
with `assembly=host`, to measure what device assembly saves. Each run reports
`t_assemble` (first assembly: sparsity pattern, matrix creation, device copies
and values) and `t_reassemble` (values only, into the same matrices, which is
what every later nonlinear iteration or time step costs).

The free tier gives 2 vCPUs and a 16 GB T4, so it is a first check of the GPU
path rather than a paper-grade benchmark. For the paper the same script runs
unchanged on a rented node, with a larger `NS` (n = 1024 is 9.4M unknowns) and
`NP` set to the node's core count. On AMD GPUs use `DEVICE=hip`.

**PETSc 3.26 and GPU memory.** PETSc 3.26 forms sparse matrix products on
cuSPARSE matrices with `cusparseSpGEMM` (default algorithm) instead of the
`cusparseSpGEMMreuse` routines that 3.22 to 3.25 use, and the default algorithm
needs much more scratch memory. With 3.26 the Galerkin product `P^T A P` that
builds the multigrid's second-finest level runs a 16 GB T4 out of memory at
n = 512 (2.4M unknowns, Colab, Dec 16 2026), which fits with 3.22 and 3.25. The
notebook therefore pins PETSc 3.25. On 3.26 with a small GPU, the PETSc option
`-matptap_backend_cpu` forms that product on the CPU instead.

## Results: Google Colab, Tesla T4 (Dec 17 2026)

Raw data, logs and machine info: `results/gpu/colab_t4_2026-12-17/`
(`gpu_scaling.jsonl`, `log_cuda.txt` and `log_cpu.txt` with `-log_view` at
n = 512). Figure: `docs/figures/gpu_scaling_colab_t4.pdf` (Krylov solve time
against unknowns). PETSc 3.25.6 (conda-forge, CUDA 12.6), DeepEarth commit 6daf640,
P2-P1, linear tolerance 1e-8, best of 2 runs, assembly on the device. Colab gives
2 vCPUs, which are one physical core, so the CPU baseline is 1 core.

Stokes solve at 2.36M unknowns (n = 512), seconds:

| problem | CPU 1 core, GMG: solver / total | T4 GPU, GMG: solver / total | solver speed-up | total speed-up |
|---|---:|---:|---:|---:|
| isoviscous | 26.7 / 37.9 | 5.5 / 14.4 | 4.9x | 2.6x |
| T-dependent (1e4) | 30.9 / 41.1 | 5.2 / 14.4 | 6.0x | 2.9x |
| SolCx (1e6 jump) | 32.4 / 41.2 | 5.2 / 14.7 | 6.2x | 2.8x |

At 592k unknowns the solver speed-up is 5.3-6.1x.

- **Assembly on the GPU.** Re-assembling the values (what a Picard or time step
  does; the sparsity pattern is kept) takes 1.7 s on the T4 against 3.5-4.6 s
  when the same GPU run assembles on the host and 4.1-4.6 s on the CPU, a 2.1-2.7x
  gain at n = 512.
- **Where the GPU time goes.** The first assembly (7.5-8.4 s) is mostly the one-off
  symbolic phase, which runs on the CPU, and dominates the GPU total. In the
  `-log_view` profile the Krylov iterations themselves take 1.1 s on the T4 against
  18.2 s on the CPU core (about 17x); the multigrid setup (Galerkin products, sub-matrix
  extraction, host-device copies) adds 4.7 s. Time stepping reuses the pattern and,
  where the viscosity changes little, the preconditioner, so per step the GPU gain
  approaches the 17x of the iterations. The next targets are the GPU multigrid
  setup and the symbolic phase.
- **The solver scales on the GPU as on the CPU, roughly O(N).** GMG iterations stay
  flat with refinement: 29-31 isoviscous, 36-38 T-dependent, 37-39 SolCx, against
  24-32 on the CPU (the GPU path uses Jacobi instead of BoomerAMG on the Schur block).
- **GMG beats GAMG on the GPU by about 2.2-2.5x.** GAMG needs 87-164 iterations.
- **Two MPI ranks give no speed-up**, as expected on one physical core.
- Errors are identical on CPU and GPU (same discretisation; for example SolCx
  4.555e-8 at n = 512).

These runs are the first after the Schur preconditioner fix (0e2cb58: the field
split now takes the off-diagonal blocks from A, not from P, whose B blocks are
zero), which cut iterations by 30-40 %. Earlier GPU data were made with the old
preconditioner and are kept only for the record: `results/gpu/colab_t4.jsonl`
(Dec 12, PETSc 3.22.3, host assembly; n = 512 GPU total 22.0-23.3 s) and
`results/gpu/colab_t4_petsc325_*partial.jsonl` (Dec 16, interrupted runs).

## Results: A100 nodes, 1-8 GPUs against 64 CPU cores (Dec 22 2026)

Raw data, machine details and the full tables: `results/gpu/a100_node_2026-12-22/`
(`README.md`, `summary.csv`). Figure: `docs/figures/scaling_a100.pdf`, made by
`benchmarks/scaling/plot_a100.py`. Node A has 8 A100-SXM4 40 GB GPUs and 2 AMD EPYC 7532
CPUs (64 cores). Node B has 2 A100 80 GB PCIe GPUs. PETSc 3.25.6 (CUDA 12.6), P2-P1, GMG,
tolerance 1e-8. "First" is the whole first solve (mesh, assembly, setup, Krylov). "Second"
is a solve with new viscosity values that reuses the setup, as every Picard, Newton or
time step does.

2D isoviscous problem at 9.4M unknowns (n = 1024), node A, seconds, first / second:

| | 1 | 2 | 4 | 8 | 64 |
|---|---:|---:|---:|---:|---:|
| CPU cores | 63.9 / 42.7 | 51.0 / 31.8 | 28.0 / 18.6 | 17.2 / 12.2 | 3.8 / 2.7 |
| A100 GPUs | 22.7 / 4.03 | 22.1 / 3.65 | 11.4 / 1.85 | 6.6 / 1.08 | |

- **Repeated solves are where the GPUs win.** With the setup reused, 8 GPUs are 2.5x
  faster than all 64 cores at 9.4M unknowns and 3.1x at 37.8M (3.99 against 12.4 s). One
  GPU is 10.6x faster than one core. For a one-off solve the 64 cores win (3.8 against
  6.6 s), because the setup runs largely on the host.
- **Multi-GPU scaling** at 37.8M unknowns: 4 to 8 GPUs gives 1.9x (47.0 to 24.8 s first,
  7.50 to 3.99 s second). From 1 to 2 GPUs at 9.4M there is almost no gain.
- **GAMG fits on one 80 GB GPU** at 9.4M unknowns (it ran out of memory on 40 GB), but it
  takes 5x more iterations, and GMG is 2.4-2.9x faster on the second solve.
- **What fixed the first run.** In the first run (DeepEarth 5534e82) every MPI process
  built the whole 2D mesh and multigrid hierarchy, and MPI packed the processes onto the
  first cores. Now each process builds its own part (DMPlex distribution and parallel
  refinement), and processes are spread over both sockets. 8 GPUs went from 11.2 to 6.6 s,
  64 cores from 9.6 to 3.8 s, and 4 to 8 GPUs at 37.8M from 1.17x to 1.9x. The 64-core
  weak-scaling run, which ran out of 484 GB before, now takes 16.1 s.
- Not used: n = 2048 on 2 x 80 GB GPUs (32.7 s second solve, about twice what the 4- and
  8-GPU runs suggest; cause not known yet). Times from nodes A and B are not compared with
  each other, because their GPUs and host CPUs differ.

## Status

The device path is exercised in the test suite with a CPU matrix type standing in for
the GPU type (`tests/test_fast_paths.py::test_device_code_path`), and GPU assembly is
checked by emulation on the CPU (`tests/test_assembly_kernels.py`). Both have now run
on a real GPU (above).

**Dec 18: faster first assembly.** The symbolic phase and the matrix
creation were the CPU part of the GPU run's first assembly (7.5-8.4 s on the
Colab T4 host). On the dev machine at n = 512 (2.36M unknowns) the first
assembly went from 7.3 s to 3.9 s on the host path and from 7.3-8.5 s to
4.7 s on the emulated device path: the element-to-CSR map is now int32 (it
was int64 and converted for the GPU), the Dirichlet bookkeeping and the
pressure block's pattern are compiled kernels, and serial matrices are
created on DeepEarth's CSR arrays (MatCreateSeqAIJWithArrays) instead of
being copied row by row. A Colab rerun will give the T4 numbers.

**Next: the GPU multigrid setup (4.7 s at n = 512).** The `-log_view` of the
Dec 17 run (`results/gpu/colab_t4_2026-12-17/log_cuda.txt`) shows where it
goes: PCSetUpOnBlocks 4.7 s with 122 host-to-device and 101 device-to-host
copies (0.78 GB and 0.42 GB), the Galerkin MatPtAP symbolic phase 1.1 s (it
copies 0.27 GB back to the host), and MatCreateSubMatrix 0.9 s, which pulls
0.59 GB to the host to extract the velocity block from A. Candidates:
assemble the velocity block directly on the device (as the pressure block
already is) instead of extracting it, re-discretise the coarse levels on the
device instead of forming Galerkin products, and keep the prolongations on
the device. Each needs a GPU to measure, so they wait for the next Colab or
allocated GPU session; then a bigger GPU (A100/H100) and multi-GPU runs.

**Dec 19: host part of the multigrid setup.** The 4.7 s also contain work
on the host that runs before anything reaches the GPU: building the
prolongation matrices, which located every fine-level node in the coarse
mesh with matplotlib's trapezoid map (triangles) or a numpy bucket search
(quadrilaterals). A compiled bucket search (`ckernels.cell_locate`) replaces
both. On the dev machine at n = 512 the prolongations now take 0.95 s
instead of 2.4 s for P2-P1 and 1.3 s instead of 4.2 s for Q2-Q1, and the
CPU run's PCSetUp drops from 7.4 to 5.0 s; building the mesh levels is 4x
faster too (0.74 s instead of 2.95 s for the finest P2 mesh), and the whole
isoviscous n = 512 GMG run goes from 27.9 to 23.4 s with the same error.
How much of the T4 run's 4.7 s this removes needs the next GPU run.
