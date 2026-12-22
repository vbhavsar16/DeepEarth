# One NVIDIA Tesla T4 against 1-8 CPU cores of the same node (Dec 22 2026)

Machine: one cloud VM with an NVIDIA Tesla T4 (16 GB, driver 550.163.01,
CUDA 12.4) and 8 cores of an AMD EPYC 7V12 (1 thread per core, 56 GB RAM).
Software: PETSc 3.25.6 from conda-forge (`petsc=3.25.*=cuda12_real*`), public
DeepEarth commit 5fd5cd2, P2-P1, linear tolerance 1e-8, best of 2 runs.
Job scripts: `benchmarks/scaling/azure/gpu_job.sh` (GPU and 1 core) and the
MPI-only variant described in `benchmarks/scaling/README.md`.

| file | contents |
|---|---|
| `gpu_scaling_run2.jsonl` | `benchmarks/gpu/gpu_scaling.sh` rows: CPU 1 core (GMG), T4 GMG with device and with host assembly, T4 GAMG; iso, tdep, SolCx at n = 64-512 |
| `run1_summary.csv` | an identical earlier run (key columns only): same iteration counts, times within 4.4 % at n >= 256 |
| `cpu_mpi.jsonl` | the CPU GMG runs on 2, 4 and 8 MPI ranks (`mpirun --bind-to core`) |

The all-cores rows of `gpu_scaling.sh` are missing from the first two runs:
the GPU image's own Open MPI (HPC-X) set `OPAL_PREFIX` and related variables,
so conda's `mpirun` failed (`prterun-exec-failed`). `gpu_job.sh` now clears
them; `cpu_mpi.jsonl` comes from the rerun.

Stokes solve at 2.36M unknowns (n = 512), seconds (solver = Krylov `t_ksp`,
total = `t_solve`, which includes the first assembly and the multigrid setup):

| problem | 1 core: solver / total | 8 cores: solver / total | T4 GMG: solver / total |
|---|---:|---:|---:|
| isoviscous | 11.2 / 15.7 | 3.47 / 4.76 | 2.85 / 6.60 |
| T-dependent (1e4) | 13.2 / 17.4 | 4.09 / 5.38 | 3.00 / 6.70 |
| SolCx (1e6 jump) | 13.1 / 17.4 | 4.02 / 5.34 | 3.05 / 6.94 |

Strong scaling of the total on the CPU at n = 512: 1.44-1.47x on 2 cores,
1.86-1.96x on 4, 3.23-3.29x on 8 (3.35-3.47x at n = 256); iteration counts
stay within one of the serial ones.
