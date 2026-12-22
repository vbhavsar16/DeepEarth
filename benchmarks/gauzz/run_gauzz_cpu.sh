#!/bin/bash
# The GAUZZ side of the CPU comparison (results/gauzz/solcx_cpu, results/gauzz/blankenbach_3d_cpu).
# GAUZZ 1.0.0 (github.com/kmlee-geo/gauzz, GPL, commit bae2167) is not vendored: this script
# works on a copy of a clone.
#   1. Builds a CPU image from GAUZZ's own Dockerfile with these edits: base ubuntu:22.04 instead
#      of nvidia/cuda, no --with-cuda* PETSc options, system BLAS/LAPACK instead of
#      --download-f2cblaslapack, no CuPy/Jupyter/NVML, no GPU PETSC_OPTIONS; proxy CA added when
#      PROXY_CA is set (cloud containers). Same PETSc 3.24.0, DOLFIN commit and ghost-vector patch.
#   2. Adds to a copy of codes/2_solcx/solcx.py a few lines that save the P2 velocity and its dof
#      coordinates (GZ_EXPORT), so that benchmarks/gauzz/gauzz_error.py can measure its error the
#      same way as for the other codes (GAUZZ ships no analytic SolCx files).
#   3. Runs SolCx (serial 32^2 ... 512^2, 4 ranks 128^2 ... 1024^2; each twice) and the 3D
#      convection case (20 x 8 x 20 and 30 x 12 x 30 MINI cells, 400 steps of 0.001, 4 ranks).
# usage: DEEPEARTH_SOLCX_LIB=... PYTHONPATH=<deepearth>:<deepearth>/benchmarks/common \
#        [PROXY_CA=<ca file> HTTPS_PROXY=...] benchmarks/gauzz/run_gauzz_cpu.sh <gauzz-clone> <work-dir>
set -eu
src=$(cd "$1" && pwd); W=$2; mkdir -p "$W"/log "$W"/out "$W"/cache "$W"/image; W=$(cd "$W" && pwd)
here=$(cd "$(dirname "$0")" && pwd)

# 1. CPU image
cp "$src"/Dockerfile "$src"/gpu_ghost_full.patch "$W"/image/
cd "$W"/image
python3 - <<'EOF'
import os
s = open('Dockerfile').read()
ca = os.environ.get('PROXY_CA')
head = 'FROM ubuntu:22.04\n'
if ca:
    head += ('COPY ca-bundle.crt /usr/local/share/ca-certificates/proxy-ca.crt\n'
             'ARG HTTPS_PROXY\nARG HTTP_PROXY\n'
             'ENV REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt '
             'PIP_CERT=/etc/ssl/certs/ca-certificates.crt GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt\n')
s = s.replace('FROM nvidia/cuda:12.5.1-devel-ubuntu22.04\n', head)
s = s.replace('ENV LD_LIBRARY_PATH=/usr/local/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64', 'ENV LD_LIBRARY_PATH=/usr/local/lib')
s = s.replace('ENV PETSC_OPTIONS="-mat_type aijcusparse -vec_type cuda -use_gpu_aware_mpi 0"\n', '')
s = s.replace('ENV CUDA_VISIBLE_DEVICES=0,1\n', '')
apt = 'RUN apt-get update && apt-get install -y --no-install-recommends \\\n'
pre = ("RUN sed -i 's#http://#https://#' /etc/apt/sources.list && echo 'Acquire::https::CAInfo "
       "\"/usr/local/share/ca-certificates/proxy-ca.crt\";' > /etc/apt/apt.conf.d/99proxyca && \\\n    ") if ca else 'RUN '
s = s.replace(apt, pre + 'apt-get update && apt-get install -y --no-install-recommends ca-certificates && '
              'update-ca-certificates && apt-get install -y --no-install-recommends \\\n', 1)
s = s.replace('        libeigen3-dev \\\n', '        libeigen3-dev \\\n        liblapack-dev \\\n        libblas-dev \\\n')
for o in ('--with-cuda=1', '--with-cuda-dir=/usr/local/cuda', '--with-cudac=/usr/local/cuda/bin/nvcc', '--with-cuda-arch=89'):
    s = '\n'.join(l for l in s.split('\n') if o not in l)
s = s.replace('--download-f2cblaslapack=1', '--with-blaslapack-lib="-llapack -lblas"')
for o in ('cupy-cuda12x', 'jupyterlab', 'notebook', 'nvidia-ml-py'):
    s = '\n'.join(l for l in s.split('\n') if o not in l)
s = s.replace('matplotlib==3.10.8 \\\n', 'matplotlib==3.10.8\n')
s = s[:s.index('# ---- Step 9')] + 'WORKDIR /home/work\nCMD ["/bin/bash"]\n'
open('Dockerfile', 'w').write(s)
EOF
if [ -n "${PROXY_CA:-}" ]; then
  cp "$PROXY_CA" ca-bundle.crt
  docker build --network host --build-arg HTTPS_PROXY="$HTTPS_PROXY" --build-arg HTTP_PROXY="$HTTPS_PROXY" \
    --build-arg https_proxy="$HTTPS_PROXY" --build-arg http_proxy="$HTTPS_PROXY" -t gauzz-cpu:1.0.0 .
else
  docker build -t gauzz-cpu:1.0.0 .
fi

# 2. copies of the cases, with the export lines in solcx.py
cp -r "$src"/codes "$W"/
python3 - "$W"/codes/2_solcx/solcx.py <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
hook = '''    import os as _os
    if _os.environ.get("GZ_EXPORT"):
        np.savez(f"{_os.environ['GZ_EXPORT']}_{comm.Get_rank()}.npz",
                 cellx=mesh.coordinates()[mesh.cells()], xdof=V.tabulate_dof_coordinates().reshape(-1, 2),
                 udof=u_.vector().get_local(), off=V.dofmap().ownership_range()[0],
                 d0=np.array(V.sub(0).dofmap().dofs()), d1=np.array(V.sub(1).dofmap().dofs()),
                 t_total=t_total, t_loop=t_loop, its=converged_at)

'''
key = "    if not args.no_output:\n        if rank == 0:\n"
assert s.count(key) == 1
open(p, 'w').write(s.replace(key, hook + key))
EOF

# 3. runs (one at a time: the timings must not overlap)
run() { # case-dir np args...
  local d=$1 np=$2; shift 2
  docker run --rm --network none --ipc=host -v "$W":/home/work -v "$W"/cache:/root/.cache -w /home/work/codes/$d \
    -e OMP_NUM_THREADS=1 ${EXPORT:+-e GZ_EXPORT=$EXPORT} gauzz-cpu:1.0.0 mpirun -np $np python3 "$@" 2>&1 | sed 's/\x1b\[[0-9;]*m//g'
}
for r in 5 6 7 8 9; do for k in 1 2; do
  EXPORT=/home/work/out/solcx_$r run 2_solcx 1 solcx.py --res $r --no-output --quiet > "$W"/log/solcx_np1_res$r.txt
  echo "np=1 res=$r $(grep -E 'Assembly done|Initial solve done|Converged|Loop' "$W"/log/solcx_np1_res$r.txt | tr -s ' ' | tr '\n' ' ')"
done; done | tee "$W"/gauzz_sweep.txt
for r in 7 8 9 10; do for k in 1 2; do
  run 2_solcx 4 solcx.py --res $r --no-output --quiet > "$W"/log/solcx_np4_res$r.txt || true
  echo "np=4 res=$r $(grep -E 'Assembly done|Initial solve done|Converged|Loop' "$W"/log/solcx_np4_res$r.txt | tr -s ' ' | tr '\n' ' ')"
done; done | tee -a "$W"/gauzz_sweep.txt
for r in 5 6 7 8 9; do echo "$r $(python3 "$here"/gauzz_error.py "$W"/out/solcx_${r}_0.npz)"; done > "$W"/gauzz_errors.txt
for m in "20 8 20" "30 12 30"; do set -- $m
  run 3_blankenbach_1989 4 blanken.py --nx $1 --ny $2 --nz $3 --steps 400 --no-output > "$W"/log/blanken_np4_$1x$2x$3.txt
done
