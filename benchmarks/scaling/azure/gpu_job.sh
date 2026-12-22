#!/bin/bash
# Command of the Azure ML GPU job (one NC*as_T4_v3 node): installs a CUDA build of
# PETSc from conda-forge, clones the public DeepEarth repository and runs
# benchmarks/gpu/gpu_scaling.sh (the GPU against 1 core and all cores of the node).
# Everything lands in ./outputs, which Azure ML keeps with the job.
# In the job form: Docker image mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04,
# no code upload, command = the lines below.
set -ex
O=$PWD/outputs; mkdir -p "$O"
command -v git >/dev/null && command -v curl >/dev/null || { apt-get update -q && apt-get install -yq git curl; }
nvidia-smi | tee "$O/nvidia-smi.txt"; { lscpu; free -g; } > "$O/cpu_info.txt"
CU=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\.[0-9]*\).*/\1/p')
case $CU in 12.[6-9]*|1[3-9]*) CU=12.6 ;; esac     # newest the PETSc 3.25 builds were tested with
curl -sL -o mm https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
chmod +x mm
./mm create -y -q -r "$PWD/mamba" -p "$PWD/env" -c conda-forge python=3.11 "petsc=3.25.*=cuda12_real*" \
    "cuda-version=$CU" "petsc4py=3.25.*" mpi4py openmpi scipy matplotlib pyyaml h5py c-compiler cxx-compiler cuda-nvcc \
    > "$O/install.log" 2>&1 || { tail -50 "$O/install.log"; exit 1; }
# The Azure ML GPU images ship their own Open MPI (HPC-X) and set OPAL_PREFIX & co.;
# conda's mpirun then looks for its helpers there and fails (prterun-exec-failed).
for v in $(env | sed -n 's/^\(\(OMPI\|OPAL\|PMIX\|PRTE\)_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done
export PATH=$PWD/env/bin:$PATH OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMP_NUM_THREADS=1
mpirun --oversubscribe -np 2 python -c "from mpi4py import MPI; print('MPI rank', MPI.COMM_WORLD.rank)"
echo "-use_gpu_aware_mpi 0" > ~/.petscrc
python -c "from petsc4py import PETSc; m = PETSc.Mat().create(); m.setType('aijcusparse'); print('PETSc', PETSc.Sys.getVersion(), 'CUDA OK')"
git clone -q https://github.com/vbhavsar16/DeepEarth.git de
cd de; git log --oneline -1 | tee "$O/commit.txt"
mkdir -p /tmp/aspect/benchmarks/solcx
if curl -sfL https://raw.githubusercontent.com/geodynamics/aspect/main/benchmarks/solcx/solcx.h \
     -o /tmp/aspect/benchmarks/solcx/solcx.h && ASPECT_DIR=/tmp/aspect bash benchmarks/solcx/build_solcx_lib.sh /tmp; then
  export DEEPEARTH_SOLCX_LIB=/tmp/libsolcx.so
fi
PY=python DEVICE=cuda NP=$(OMP_NUM_THREADS= nproc) NS=64,128,256,512 OUT="$O/gpu" bash benchmarks/gpu/gpu_scaling.sh
python benchmarks/gpu/plot_gpu.py "$O/gpu/gpu_scaling.jsonl" "$O/gpu/gpu_scaling.png" "$O/gpu/gpu_scaling.pdf" || true
