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

## Results: one T4 node, GPU against all 8 CPU cores (Dec 22 2026)

Raw data and machine info: `results/gpu/t4_node_2026-12-22/`. One cloud VM
with an NVIDIA Tesla T4 and 8 cores of an AMD EPYC 7V12; PETSc 3.25.6
(conda-forge, CUDA 12.4), DeepEarth commit 5fd5cd2, P2-P1, tolerance 1e-8,
best of 2 runs. Figure: `docs/figures/gpu_scaling_t4_node.pdf`.

Stokes solve at 2.36M unknowns (n = 512), seconds, solver / total:

| problem | CPU 1 core | CPU 8 cores | T4 GPU (GMG) |
|---|---:|---:|---:|
| isoviscous | 11.2 / 15.7 | 3.47 / 4.76 | 2.85 / 6.60 |
| T-dependent (1e4) | 13.2 / 17.4 | 4.09 / 5.38 | 3.00 / 6.70 |
| SolCx (1e6 jump) | 13.1 / 17.4 | 4.02 / 5.34 | 3.05 / 6.94 |

- **Against one core** the T4 is 3.9-4.4x faster in the solver and 2.4-2.6x in
  total, a little less than on Colab (4.9-6.2x and 2.6-2.9x), because this
  node's CPU core is 2.4x faster than Colab's. The T4 itself also ran 2.2x
  faster here than on Colab (6.6 against 14.4 s total), mostly from the faster
  host and the Dec 18-19 setup speed-ups (commit 5fd5cd2 against 6daf640).
- **Against the full node (8 cores) the T4 does not win yet.** Its solver is
  only 1.2-1.4x faster, and in total the 8 cores are 1.3-1.4x faster than the
  GPU. The gap is the work outside the Krylov solve (first assembly, 2.4-2.6 s,
  and setup, 1.3 s), partly on one host core: 3.7-3.9 s against 1.3 s on 8 cores. These are the
  targets listed under Status below; a bigger GPU (A100/H100, several times the
  T4's memory bandwidth) is the other half of the answer.
- **CPU strong scaling on one node:** 3.2-3.3x on 8 cores at 2.36M unknowns,
  3.4-3.5x at 592k (1.4-1.5x on 2, 1.9-2.2x on 4). Sparse multigrid is
  bandwidth bound, so the node's memory bandwidth, not its core count, sets
  this; iteration counts stay within one of the serial ones.
- Iteration counts and errors are identical to the Colab runs, and two repeats
  agree within 4.4 %.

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
