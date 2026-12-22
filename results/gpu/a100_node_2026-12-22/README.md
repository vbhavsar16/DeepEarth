# Scaling on A100 GPU nodes (Dec 22 2026)

Strong and weak scaling of the DeepEarth Stokes solver on one node with 8 NVIDIA
A100 GPUs and 64 CPU cores, and on one node with 2 A100 80 GB GPUs. All runs were made
with `benchmarks/scaling/rental/run_all.sh`. Tables and the figure come from
`benchmarks/scaling/plot_a100.py`, which writes `summary.csv` and
`docs/figures/scaling_a100.pdf`.

## Machines

| | node A | node B |
|---|---|---|
| GPUs | 8 x A100-SXM4 40 GB | 2 x A100 80 GB PCIe |
| CPU | 2 x AMD EPYC 7532 (64 cores, 2 NUMA nodes) | 2 x AMD EPYC 9554, 60 vCPU (2 NUMA nodes) |
| memory | 504 GB | 240 GB |
| used in | `run1/`, `run1_diag/`, `rerun_8x40gb/` | `rerun_2x80gb/` |

Software: PETSc 3.25.6 from conda-forge (CUDA 12.6 libraries), Open MPI from conda-forge,
P2-P1 elements, velocity GMG (Galerkin, Chebyshev-Jacobi, 1 sweep) inside a fieldsplit
Schur preconditioner, relative tolerance 1e-8. The "Machine characteristics" line in the
PETSc `-log_view` files describes the conda-forge build machine, not these nodes.

## Runs

- `run1/` (DeepEarth 5534e82): the first full run on node A. 2D GPU and CPU runs,
  1-8 GPUs, 2D and 3D CPU strong and weak scaling. In this version the 2D benchmark driver
  built the whole mesh and multigrid hierarchy on every MPI process, and MPI packed the
  processes onto the first cores (`--bind-to core`). Out of memory: GAMG at n = 1024 on one
  40 GB GPU, n = 2048 on 2 GPUs, and 2D weak scaling at 64 cores (host memory).
- `run1_diag/`: profiles (`lv_*.txt`, `-log_view`) and placement tests after run1.
  `r_8gpu_aware.jsonl` and `r_8gpu_aware_bound.jsonl` failed because of the test set-up
  and are not results; `*_aware_ob1` and `*_aware_ucx` are the valid GPU-aware MPI runs.
- `rerun_8x40gb/` (DeepEarth 5a40089, node A): the 2D multi-GPU and CPU runs again, after
  the fix. With more than one process every process now builds only its own part of the mesh
  and of the multigrid levels (`deepearth_sweep.py mesh=distributed`). Processes are spread
  over both sockets (`--map-by numa`), and GPU ranks are unbound. Every run also times a
  second solve with new viscosity values, which reuses the matrices, the multigrid transfer
  operators and the symbolic products, as a Picard, Newton or time step does (`t_resolve`).
- `rerun_2x80gb/` (5a40089, node B): one GPU at n = 1024 with GMG and GAMG for the
  isoviscous, temperature-dependent and SolCx problems, then 1-2 GPUs at n = 1024 and 2048.
  `failed_cuda122/` holds the first attempt, in which the script installed CUDA 12.2
  libraries to match the driver and every case crashed (fixed in `run_all.sh`).

Single-process runs always use the replicated mesh, which is the only one-process path.

## Results (seconds; "first" = mesh, assembly, setup and solve; "second" = solve with setup reused)

2D isoviscous problem, n = 1024 (9.4M unknowns), node A, rerun:

| | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU cores, first | 63.9 | 51.0 | 28.0 | 17.2 | 8.8 | 4.7 | 3.8 |
| CPU cores, second | 42.7 | 31.8 | 18.6 | 12.2 | 6.2 | 3.4 | 2.7 |
| A100 40 GB GPUs, first | 22.7 | 22.1 | 11.4 | 6.6 | | | |
| A100 40 GB GPUs, second | 4.03 | 3.65 | 1.85 | 1.08 | | | |

n = 2048 (37.8M unknowns): 4 GPUs 47.0 / 7.50 s, 8 GPUs 24.8 / 3.99 s, 64 cores 16.1 / 12.4 s.

2D weak scaling, 256^2 cells (592k unknowns) per core, first / second: 1 core 3.70 / 2.28,
4 cores 5.83 / 3.43, 16 cores 8.66 / 6.24, 64 cores 16.1 / 12.4. Iterations go from 25 to 30.

One A100 80 GB GPU (node B), n = 1024, first / second (iterations):

| problem | GMG | GAMG |
|---|---|---|
| isoviscous | 17.0 / 2.59 (31) | 23.0 / 6.22 (153) |
| T-dependent (1e4) | 16.9 / 2.73 (38) | 23.5 / 6.78 (171) |
| SolCx (1e6 jump) | 17.0 / 2.78 (39) | 24.9 / 8.12 (213) |

3D, Q2-Q1, run1 (packed placement, best of two complete solves including setup):
strong scaling at 48^3 cells (2.9M unknowns) with a 1000x viscosity jump, 8 / 16 / 32 / 64
cores: 31.4 / 18.1 / 12.7 / 7.0 s (34-38 iterations). Weak scaling with 24^3 cells per core,
1 to 64 cores: 18.2 to 51.5 s isoviscous and 23.2 to 61.1 s with the jump.

## What the numbers say

- **The fix.** At n = 1024, 8 GPUs went from 11.2 s (run1) to 6.6 s, and 64 cores from
  9.6 s to 3.8 s. At n = 2048, 4 to 8 GPUs now gives 1.9x (it was 1.17x). 2D weak scaling at
  64 cores now fits in memory.
- **GPUs against the CPU node.** For a single solve, 64 cores are faster than 8 GPUs
  (3.8 against 6.6 s), because the first solve is dominated by setup on the host. Once the
  setup is reused, 8 GPUs are 2.5 times faster than 64 cores at 9.4M unknowns (1.08 against
  2.71 s) and 3.1 times at 37.8M (3.99 against 12.4 s). One GPU is 10.6 times faster than
  one core.
- **GMG against GAMG.** With 80 GB, GAMG fits on one GPU at 9.4M unknowns. It needs 5 times
  more iterations, and GMG is 2.4-2.9 times faster on the second solve.
- **CPU scaling within the node.** 16.7x on 64 cores for the first solve, 15.8x for the
  second, but only 1.2x from 32 to 64 cores. Weak-scaling efficiency (second solve) is 66 %
  at 4 cores, 37 % at 16 and 18 % at 64. The iteration counts hardly change, so the loss
  comes from sharing the node's memory bandwidth, which a sparse solver is bound by. Scaling
  across nodes, with more bandwidth per core, needs a cluster (ACCESS request).
- **One to two GPUs.** At 9.4M unknowns a second GPU helps little: 22.7 against 22.1 s
  (first) and 4.03 against 3.65 s (second) on node A, and the same on node B.

## Not used

- `rerun_2x80gb`, n = 2048 on 2 GPUs: 69.6 s first and 32.7 s second solve. Assembly
  (12.3 s against 1.5 s on 4 GPUs of node A) and the Krylov solve are much slower than the
  4- and 8-GPU runs suggest. The cards were about 80 % full (64 of 80 GB). The cause is not
  known yet, so this point is left out of the paper.
- Times from the two nodes are not mixed in one comparison: their GPUs (SXM4 against PCIe)
  and host CPUs differ. For example, one GPU at n = 1024 took 16.8 s on node B and 22.7 s on
  node A, mostly from the faster host.
