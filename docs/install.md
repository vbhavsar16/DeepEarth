# Installation

DeepEarth needs PETSc with petsc4py (MUMPS and hypre recommended), numpy, scipy,
matplotlib, gmsh (Python API), PyYAML and, for XDMF output, h5py. A C
compiler is optional: with one, DeepEarth compiles its assembly kernels on first
use (cached in `~/.cache/deepearth`); without one it falls back to numpy.

## Docker: one command, any machine

:::{note}
The image is published for every release (`:latest`, or a version such as
`:1.0.0`). To build it yourself instead, for example from an unreleased
commit, use the local name `deepearth` in place of
`ghcr.io/vbhavsar16/deepearth:latest` in the commands below:

```bash
git clone https://github.com/vbhavsar16/DeepEarth && cd DeepEarth
docker build -t deepearth .        # about 5 minutes
```
:::

```bash
docker run --rm -it -u $(id -u):$(id -g) -v "$PWD":/work \
    ghcr.io/vbhavsar16/deepearth:latest deepearth run model.yaml
```

The image (about 830 MB to download) holds PETSc with MUMPS and hypre, Open MPI,
gmsh and deepearth. It runs in the current directory, so input files are found and
output is written there. To run in parallel inside the container:

```bash
docker run --rm -it -u $(id -u):$(id -g) -v "$PWD":/work \
    ghcr.io/vbhavsar16/deepearth:latest mpirun -np 4 deepearth run model.yaml
```

On HPC systems that use Apptainer (Singularity) instead of Docker:

```bash
apptainer run docker://ghcr.io/vbhavsar16/deepearth:latest deepearth run model.yaml
```

## conda-forge (Linux, macOS)

```bash
conda install -c conda-forge deepearth       # once the conda-forge package is published
```

Until then, from a clone of the repository:

```bash
git clone https://github.com/vbhavsar16/DeepEarth
cd DeepEarth
mamba env create -f environment.yml && mamba activate deepearth
pip install -e .
```

## pip

DeepEarth itself is pure Python, but PETSc is not. With PETSc and petsc4py
already installed (from your system, a module on a cluster, or conda):

```bash
pip install git+https://github.com/vbhavsar16/DeepEarth
```

`pip install petsc petsc4py` also works but builds PETSc from source, which
takes 20-40 minutes.

## Debian and Ubuntu

```bash
sudo apt install python3-petsc4py python3-yaml python3-h5py python3-scipy python3-matplotlib
pip install gmsh
pip install git+https://github.com/vbhavsar16/DeepEarth
```

Ubuntu 24.04 ships PETSc 3.19, the oldest version DeepEarth supports and tests.
Debian's petsc4py may need `export PETSC_DIR=/usr/lib/petscdir/petsc3.19/x86_64-linux-gnu-real`.

## GPUs

GPU runs need a PETSc built with CUDA, HIP or Kokkos. conda-forge provides
CUDA builds of PETSc; see [GPUs](gpu.md) for the exact commands and a ready
Google Colab notebook.

## Check the installation

```bash
deepearth template box_isoviscous > box.yaml
deepearth run box.yaml          # prints the L2 velocity error against the exact solution
pytest -q                # from a clone of the repository (a few minutes)
```
