# DeepEarth with PETSc (MUMPS, hypre), MPI and gmsh from conda-forge.
#
#   docker build -t DeepEarth .
#   docker run --rm -it -u $(id -u):$(id -g) -v "$PWD":/work DeepEarth deepearth run model.yaml
# The C assembly kernels are compiled for the CPU they run on, at the first
# solve of each container (about a second; DEEPEARTH_CACHE keeps them).
#   docker run --rm -it -u $(id -u):$(id -g) -v "$PWD":/work DeepEarth mpirun -np 4 deepearth run model.yaml
FROM mambaorg/micromamba:2-ubuntu24.04

COPY --chown=$MAMBA_USER:$MAMBA_USER docker/environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml && \
    micromamba clean --all --yes

ARG MAMBA_DOCKERFILE_ACTIVATE=1
COPY --chown=$MAMBA_USER:$MAMBA_USER . /opt/deepearth
RUN pip install --no-deps --no-cache-dir /opt/deepearth && \
    rm -rf /opt/deepearth/.git && \
    python -c "import deepearth, petsc4py; from petsc4py import PETSc; print('deepearth', deepearth.__version__, 'PETSc', PETSc.Sys.getVersion())"

ENV OMPI_MCA_rmaps_base_oversubscribe=1 \
    PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
    OMPI_MCA_pml=ob1 \
    UCX_TLS=self,sm,tcp \
    MPLBACKEND=Agg \
    DEEPEARTH_CACHE=/tmp/deepearth-cache
WORKDIR /work
CMD ["deepearth", "--help"]
