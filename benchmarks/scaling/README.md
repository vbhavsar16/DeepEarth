# Scaling runs

Scripts for the strong and weak scaling study of Paper 1 (CPU cores and GPUs).
They print one JSON line per run; `out=<file>` appends it to a file as well.

| script | what it times |
|---|---|
| `stokes3d_scaling.py` | one distributed 3D Q2-Q1 Stokes solve (free-slip box, GMG + Schur), any process count, optional viscosity jump |
| `cpu_scaling.sh` | strong and weak sweeps of the 2D P2 box and the 3D box with `mpirun` on one machine, or on several with `HOSTFILE` |
| `../gpu/gpu_scaling.sh` | the GPU against 1 core and against all cores of the same machine (2D box problems) |
| `azure/` | the same runs as Azure Machine Learning jobs |
| `rental/run_all.sh` | every run above on one rented multi-GPU machine, unattended, with time limits (`test` mode for a 2-GPU check first; `rerun` mode repeats only the 2D GPU and CPU runs, for 80 GB GPUs) |

Timings are the result: run nothing else on the machines while a sweep runs.

## One machine (a GPU VM, or a CPU node)

```bash
# environment: conda-forge PETSc (CUDA build on a GPU machine), as in ../gpu/deepearth_gpu_colab.ipynb
micromamba create -y -p ./env -c conda-forge python=3.11 "petsc=3.25.*=cuda12_real*" "cuda-version=12.6" \
    "petsc4py=3.25.*" mpi4py openmpi scipy matplotlib pyyaml h5py
export PATH=$PWD/env/bin:$PATH
git clone https://github.com/vbhavsar16/DeepEarth.git && cd DeepEarth
# GPU against 1 core and all cores (16 on an NC16as_T4_v3)
DEVICE=cuda NS=64,128,256,512 OUT=results/gpu bash benchmarks/gpu/gpu_scaling.sh
# CPU strong and weak scaling on this machine's cores
NPS="1 2 4 8 16" OUT=results/cpu bash benchmarks/scaling/cpu_scaling.sh
```

Sizes: 2D strong n = 1024 (9.4M unknowns), 3D strong 64^3 cells (6.7M), 2D weak 256^2 cells and
3D weak 32^3 cells per process (`N2S`, `N3S`, `W2`, `W3` change them).

## Azure Machine Learning

- **GPU:** an NC16as_T4_v3 compute instance (1 NVIDIA T4, 16 vCPUs) runs the "one machine" steps
  above in its terminal. The GPU and the CPU runs share the VM, so the GPU is compared with a full
  CPU node.
- **CPU, several nodes:** a compute cluster named `deepearth-hc` of Standard_HC44rs nodes
  (44 cores, InfiniBand), 0 to 4 nodes. `azure/submit_cpu_sweep.sh` submits one MPI job per point
  (`azure/job_cpu_point.yml`, environment `azure/environment-cpu.yml`); results land in each job's
  `results` output. Check first that OpenMPI uses InfiniBand (`ompi_info | grep ucx`) with a 2-node
  point against a 1-node point of the same size.
