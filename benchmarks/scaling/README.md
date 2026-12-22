# Scaling runs

Scripts for the strong and weak scaling study of Paper 1 (CPU cores and GPUs).
They print one JSON line per run; `out=<file>` appends it to a file as well.

| script | what it times |
|---|---|
| `stokes3d_scaling.py` | one distributed 3D Q2-Q1 Stokes solve (free-slip box, GMG + Schur), any process count, optional viscosity jump |
| `cpu_scaling.sh` | strong and weak sweeps of the 2D P2 box and the 3D box with `mpirun` on one machine, or on several with `HOSTFILE` |
| `../gpu/gpu_scaling.sh` | the GPU against 1 core and against all cores of the same machine (2D box problems) |
| `rental/run_all.sh` | every run above on one rented multi-GPU machine, unattended, with time limits (`test` mode for a 2-GPU check first; `rerun` mode repeats only the 2D GPU and CPU runs, for 80 GB GPUs; `r3d` mode repeats the 3D CPU runs with processes spread over the sockets) |
| `rental/run_cmp_node.sh` | the DeepEarth / ASPECT / CitcomCU timing comparison (`../paper/run_all.sh`) on one rented Ubuntu 24.04 machine: builds all three codes, makes the reference solutions, runs everything one at a time |

Timings are the result: run nothing else on the machines while a sweep runs.

## One machine (a GPU VM, or a CPU node)

```bash
# environment: conda-forge PETSc (CUDA build on a GPU machine), as in ../gpu/deepearth_gpu_colab.ipynb
micromamba create -y -p ./env -c conda-forge python=3.11 "petsc=3.25.*=cuda12_real*" "cuda-version=12.6" \
    "petsc4py=3.25.*" mpi4py openmpi scipy matplotlib pyyaml h5py
export PATH=$PWD/env/bin:$PATH
git clone https://github.com/vbhavsar16/DeepEarth.git && cd DeepEarth
# GPU against 1 core and against all cores of the machine
DEVICE=cuda NS=64,128,256,512 OUT=results/gpu bash benchmarks/gpu/gpu_scaling.sh
# CPU strong and weak scaling on this machine's cores
NPS="1 2 4 8 16" OUT=results/cpu bash benchmarks/scaling/cpu_scaling.sh
```

Sizes: 2D strong n = 1024 (9.4M unknowns), 3D strong 64^3 cells (6.7M), 2D weak 256^2 cells and
3D weak 32^3 cells per process (`N2S`, `N3S`, `W2`, `W3` change them).
