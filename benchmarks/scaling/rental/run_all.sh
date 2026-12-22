#!/bin/bash
# All Paper 1 scaling runs on ONE rented GPU machine, unattended, in as little
# machine time as possible (the machine is paid by the hour).
#
#   bash run_all.sh test    # ~10 min on a 2-GPU machine: install, 1 and 2 GPUs, small CPU MPI runs
#   bash run_all.sh full    # ~45-60 min expected on an 8-GPU machine: everything below
#   bash run_all.sh rerun   # ~35-45 min on an 8-GPU machine: only what the first full run
#                           # could not do (out of memory) or did badly (see "rerun" below)
#   bash run_all.sh r3d     # ~40 min: 3D CPU strong and weak scaling again, processes spread
#                           # over the sockets (the first full run packed them on the first cores)
#
# Run it detached so a dropped SSH connection does not stop it:
#   nohup bash run_all.sh full > run.log 2>&1 &      (then: tail -f run.log)
#
# Phases of "full", each with a generous time limit (a guard against a hang, not a budget);
# results are written as they come:
#   gpu1    one GPU against one CPU core: 2D iso/tdep/SolCx, n = 64..1024 (GMG, GAMG)
#   mgpu    strong scaling on 1, 2, 4, ... GPUs (2D iso, n = 1024 and 2048) and weak (n = 1024 sqrt(g))
#   cpu2d   2D strong (n = 1024) and weak (256^2 cells per core) scaling, 1 core .. all physical cores
#   cpu3d   3D strong (48^3 cells, 1000x viscosity jump, 8 cores .. all) and weak (24^3 cells per core)
# The CPU phases run with the GPUs idle, so "all cores" is the full-node baseline for the GPU.
#
# Phases of "rerun" (after the Dec 22 2026 run on 8 x 40 GB GPUs; best on 80 GB GPUs):
#   r_gpu1  one GPU, n = 1024: GMG for iso/tdep/SolCx, and GAMG, which ran out of memory on 40 GB
#   r_mgpu  1, 2, 4, 8 GPUs at n = 1024 and 2048 (2048 ran out of memory on 1-2 GPUs of 40 GB)
#   r_cpu2d 2D strong (n = 1024) and weak scaling up to all cores (weak 64 ran out of host memory)
# PHASES="r_mgpu r_cpu2d" runs only those phases (e.g. on 40 GB GPUs, where r_gpu1's GAMG
# runs out of memory; PHASES="r_gpu1 r_mgpu" on a small 80 GB machine without many cores).
# Since then every MPI process builds only its own part of the mesh and multigrid levels
# (deepearth_sweep.py mesh=distributed), processes are spread over the sockets/NUMA domains
# instead of packed on the first cores, and every run also times a second solve with new
# viscosity values (t_resolve), which reuses the setup as Picard/Newton/time steps do.
#
# At the end everything is in ~/deepearth_results.tar.gz: copy it to your computer
#   scp <user>@<machine>:deepearth_results.tar.gz .
# and then TERMINATE the instance in the provider's console (billing runs until then).
#
# Needs: a Linux GPU image with the NVIDIA driver (nvidia-smi works), curl, git, internet.
# Installs PETSc 3.25 (CUDA) from conda-forge into ./env with micromamba; no root needed.
set -u
MODE=${1:-full}
LIMIT_MIN=${LIMIT_MIN:-$([ "$MODE" = test ] && echo 40 || echo 300)}   # only a guard against a hang
T0=$(date +%s)
W=$PWD; O=$W/deepearth_results; mkdir -p "$O"
log() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T0) / 60 ))min] $*" | tee -a "$O/progress.txt"; }
left() { echo $(( LIMIT_MIN * 60 - ($(date +%s) - T0) )); }          # seconds left
phase() {   # phase <name> <max minutes> <command...>: skipped when out of time, killed at its limit
  local name=$1 max=$(( $2 * 60 )); shift 2
  case " ${PHASES:-$name} " in *" $name "*) ;; *) log "SKIP $name (not in PHASES)"; return ;; esac
  local l; l=$(left)
  [ "$l" -lt 120 ] && { log "SKIP $name (time limit)"; return; }
  [ "$max" -gt "$l" ] && max=$l
  log "START $name (max $((max / 60)) min)"
  timeout --signal=TERM --kill-after=30 "$max" bash -c "$*" >> "$O/$name.log" 2>&1
  log "END $name (exit $?)"
}

# ---------------------------------------------------------------- machine info
nvidia-smi > "$O/nvidia-smi.txt" 2>&1 || { echo "nvidia-smi failed: pick an image with the NVIDIA driver"; exit 1; }
nvidia-smi topo -m > "$O/gpu_topology.txt" 2>&1
{ lscpu; free -g; uname -a; cat /etc/os-release; } > "$O/cpu_info.txt" 2>&1
NGPU=$(nvidia-smi -L | grep -c '^GPU')
NCORE=$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)     # physical cores
log "mode $MODE: $NGPU GPUs, $NCORE physical cores, limit $LIMIT_MIN min"

# ---------------------------------------------------------------- install (~5 min)
CU=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\.[0-9]*\).*/\1/p')
# conda-forge's CUDA PETSc needs CUDA 12.6 libraries; a 12.x driver runs them (CUDA minor-version
# compatibility). Asking for the driver's own 12.2 gave a PETSc that crashed on every run (Dec 22).
case $CU in 12.*|1[3-9]*) CU=12.6 ;; esac
if [ ! -x "$W/env/bin/python" ]; then
  log "installing PETSc 3.25 (CUDA $CU)"
  curl -fsSL -o "$W/micromamba" https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
  chmod +x "$W/micromamba"
  "$W/micromamba" create -y -q -r "$W/mamba" -p "$W/env" -c conda-forge python=3.11 "petsc=3.25.*=cuda12_real*" \
      "cuda-version=$CU" "petsc4py=3.25.*" mpi4py openmpi scipy matplotlib pyyaml h5py \
      c-compiler cxx-compiler cuda-nvcc > "$O/install.log" 2>&1 || { tail -40 "$O/install.log"; exit 1; }
fi
# a GPU image's own MPI (HPC-X etc.) must not leak into conda's Open MPI
for v in $(env | sed -n 's/^\(\(OMPI\|OPAL\|PMIX\|PRTE\)_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done
export PATH=$W/env/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
echo "-use_gpu_aware_mpi 0" > ~/.petscrc
# stop here if PETSc cannot really compute on the GPU (a vector on the device, not only a type name)
CHK=$(python -c "from petsc4py import PETSc; v = PETSc.Vec().create(); v.setSizes(1000); v.setType('cuda'); v.set(2.0)
m = PETSc.Mat().create(); m.setType('aijcusparse'); print('PETSc', PETSc.Sys.getVersion(), 'CUDA OK', v.norm())" 2>&1) \
    && echo "$CHK" | tee -a "$O/progress.txt" || { echo "PETSc CUDA check failed: $CHK" | tee -a "$O/progress.txt"; exit 1; }
[ -d "$W/DeepEarth" ] || git clone -q https://github.com/vbhavsar16/DeepEarth.git "$W/DeepEarth"
cd "$W/DeepEarth"; git log --oneline -1 > "$O/commit.txt"; export PYTHONPATH=$PWD
mkdir -p /tmp/aspect/benchmarks/solcx
curl -fsSL https://raw.githubusercontent.com/geodynamics/aspect/main/benchmarks/solcx/solcx.h \
    -o /tmp/aspect/benchmarks/solcx/solcx.h && ASPECT_DIR=/tmp/aspect bash benchmarks/solcx/build_solcx_lib.sh /tmp \
    >> "$O/install.log" 2>&1 && export DEEPEARTH_SOLCX_LIB=/tmp/libsolcx.so
log "installed: $(cat "$O/commit.txt")"

SW=benchmarks/common/deepearth_sweep.py
MPI="mpirun --oversubscribe --bind-to core"
case $MODE in rerun|r3d) MPI="mpirun --oversubscribe --map-by numa --bind-to core" ;; esac   # spread over sockets
# one GPU per MPI rank: rank i sees only GPU i
cat > "$W/gpu_bind.sh" <<'EOF'
#!/bin/bash
export CUDA_VISIBLE_DEVICES=${OMPI_COMM_WORLD_LOCAL_RANK:-0}
exec "$@"
EOF
chmod +x "$W/gpu_bind.sh"
GB=$W/gpu_bind.sh
pow2_upto() { local p=1 out=""; while [ "$p" -le "$1" ]; do out="$out $p"; p=$((p * 2)); done
              [ $((p / 2)) -ne "$1" ] && out="$out $1"; echo $out; }
GPUS=$(pow2_upto "$NGPU"); CORES=$(pow2_upto "$NCORE")
export O SW MPI GB GPUS CORES NCORE NGPU

if [ "$MODE" = test ]; then
  # does everything work at all? small sizes, 1 and 2 GPUs, CPU MPI in 2D and 3D
  phase t_gpu1 5 'python $SW iso 64,256 element=p2 velocity_pc=gmg solver=iterative device=cuda schur_pc=jacobi repeat=1 | tee -a $O/gpu1.jsonl'
  phase t_mgpu 5 'for g in $GPUS; do $MPI -np $g $GB python $SW iso 256,512 element=p2 velocity_pc=gmg solver=iterative device=cuda schur_pc=jacobi repeat=1 | tee -a $O/mgpu.jsonl; done'
  phase t_cpu 5 '$MPI -np 2 python $SW iso 256 element=p2 velocity_pc=gmg solver=iterative repeat=1 | tee -a $O/cpu.jsonl;
                 $MPI -np 2 python benchmarks/scaling/stokes3d_scaling.py 12,12,12 contrast=1000 repeat=1 out=$O/cpu.jsonl'
elif [ "$MODE" = rerun ]; then
  # GPU runs: no core binding (an 8-rank GPU run was 10 % faster unbound on Dec 22)
  MPIG="mpirun --oversubscribe --map-by numa --bind-to none"; export MPIG
  phase r_gpu1 25 'for c in iso tdep solcx; do
                     echo "== $c gpu gmg"; python $SW $c 1024 element=p2 velocity_pc=gmg solver=iterative device=cuda schur_pc=jacobi repeat=1 | tee -a $O/gpu1.jsonl
                     echo "== $c gpu gamg"; python $SW $c 1024 element=p2 velocity_pc=gamg solver=iterative device=cuda schur_pc=jacobi repeat=1 | tee -a $O/gpu1.jsonl
                   done
                   PETSC_OPTIONS="-log_view -log_view_gpu_time" python $SW iso 1024 element=p2 velocity_pc=gmg solver=iterative device=cuda schur_pc=jacobi repeat=1 > $O/log_1gpu.txt 2>&1'
  GMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); export GMEM   # MiB
  phase r_mgpu 40 'for n in 1024 2048; do for g in $GPUS; do
                     # n = 2048 (37.8M unknowns) ran out of memory on 2 x 40 GB and ran on 4 x 40 GB: skip what cannot fit
                     [ $n = 2048 ] && [ $((g * GMEM)) -lt 150000 ] && { echo "== skip n=$n gpus=$g (GPU memory)"; continue; }
                     echo "== strong n=$n gpus=$g"
                     $MPIG -np $g $GB python $SW iso $n element=p2 velocity_pc=gmg solver=iterative device=cuda schur_pc=jacobi repeat=1 | tee -a $O/mgpu.jsonl
                   done; done
                   PETSC_OPTIONS="-log_view -log_view_gpu_time" $MPIG -np $NGPU $GB python $SW iso 1024 element=p2 velocity_pc=gmg solver=iterative device=cuda schur_pc=jacobi repeat=1 > $O/log_${NGPU}gpu.txt 2>&1'
  phase r_cpu2d 50 'MPIRUN="mpirun --allow-run-as-root $(echo $MPI | cut -d" " -f2-)" REP2=1 NPS="$CORES" KINDS="strong2d weak2d" \
                    N2S=1024 W2=256 OUT=$O/cpu bash benchmarks/scaling/cpu_scaling.sh'
elif [ "$MODE" = r3d ]; then
  # 3D strong: 48^3 cells (2.9M unknowns), 1000x viscosity jump, 1 core .. all cores;
  # 3D weak: 24^3 cells per process, isoviscous and 1000x jump. Same node type as the 2D runs.
  phase r_cpu3d 90 'MPIRUN="mpirun --allow-run-as-root $(echo $MPI | cut -d" " -f2-)" NPS="$CORES" KINDS="strong3d weak3d" \
                    N3S=48 C3=1000 W3=24 REP3=2 OUT=$O/cpu3d bash benchmarks/scaling/cpu_scaling.sh'
else
  phase gpu1 40 'DEVICE=cuda NP=1 NS=64,128,256,512,1024 STEPS="cpu1 gmg gamg logs" OUT=$O/gpu1 bash benchmarks/gpu/gpu_scaling.sh'
  phase mgpu 45 'for n in 1024 2048; do for g in $GPUS; do
                   [ $n = 2048 ] && [ $g = 1 ] && continue     # 37.7M unknowns: needs 2+ GPUs
                   echo "== strong n=$n gpus=$g"
                   $MPI -np $g $GB python $SW iso $n element=p2 velocity_pc=gmg solver=iterative device=cuda schur_pc=jacobi repeat=2 | tee -a $O/mgpu.jsonl
                 done; done
                 for g in 4; do [ $g -le $NGPU ] || continue
                   echo "== weak n=2048 gpus=$g"; $MPI -np $g $GB python $SW iso 2048 element=p2 velocity_pc=gmg solver=iterative device=cuda schur_pc=jacobi repeat=2 | tee -a $O/mgpu.jsonl
                 done'
  phase cpu2d 60 'NPS="$CORES" KINDS="strong2d weak2d" N2S=1024 W2=256 OUT=$O/cpu bash benchmarks/scaling/cpu_scaling.sh'
  NPS3=$(for p in $CORES; do [ "$p" -ge 8 ] && echo -n "$p "; done); export NPS3
  phase cpu3d 90 'for p in $NPS3; do $MPI -np $p python benchmarks/scaling/stokes3d_scaling.py 48,48,48 contrast=1000 repeat=2 out=$O/cpu/scaling.jsonl; done
                  NPS="$CORES" KINDS="weak3d" W3=24 OUT=$O/cpu3dweak bash benchmarks/scaling/cpu_scaling.sh'
fi

if [ "$MODE" = test ]; then   # show what happened, for the check before the big machine
  for f in "$O"/t_*.log; do echo "---- $(basename "$f")"; grep -E '^\{|rror|Traceback|failed' "$f" | cut -c1-300 | tail -12; done
fi
cd "$W"; tar czf deepearth_results.tar.gz deepearth_results
log "DONE in $(( ($(date +%s) - T0) / 60 )) min. Copy ~/deepearth_results.tar.gz, then TERMINATE the instance."
