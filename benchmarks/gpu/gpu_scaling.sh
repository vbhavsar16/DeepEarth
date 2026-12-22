#!/bin/bash
# CPU vs GPU scaling of the DeepEarth Stokes solver (PETSc CUDA/HIP/Kokkos back end).
#
# Same problems as the code comparison (iso, tdep, solcx free-slip box), solved
# with FGMRES + Schur fieldsplit on
#   cpu : velocity GMG (Chebyshev/Jacobi, Galerkin), Schur Mp/eta with BoomerAMG,
#         on 1 and on all CPU cores (MPI)
#   gpu : the same GMG with every level matrix aijcusparse (smoothers, Galerkin
#         products, Krylov all on the GPU), Schur Mp/eta with Jacobi;
#         also GAMG on the velocity block (algebraic, GPU setup)
# On the GPU the element matrices are formed on the device (deepearth.device; needs
# nvcc or hipcc), and once more on the CPU for comparison (assembly=host).
# Assembly time is reported separately (t_assemble).
#
#   DEVICE=cuda NS=64,128,256,512 [NS_MPI=64,128,256] OUT=gpu_results ./gpu_scaling.sh
# Needs a GPU-enabled PETSc with petsc4py (e.g. conda-forge "petsc=*=cuda12_real*").
set -u
here=$(cd "$(dirname "$0")" && pwd); root=$here/../..
export PYTHONPATH=$root
export MPLBACKEND=Agg     # Colab sets an inline backend the env's matplotlib does not know
PY=${PY:-python}; SW=$root/benchmarks/common/deepearth_sweep.py
DEVICE=${DEVICE:-cuda}; NS=${NS:-64,128,256,512}; OUT=${OUT:-gpu_results}
NS_MPI=${NS_MPI:-$NS}     # sizes for the all-cores MPI run (Colab: its 12 GB RAM holds 512 for one process only)
NP=${NP:-$(OMP_NUM_THREADS= nproc)}; CASES=${CASES:-iso tdep solcx}   # GNU nproc obeys OMP_NUM_THREADS
# STEPS picks parts of the sweep (e.g. STEPS=cpun to redo only the all-cores MPI runs)
STEPS=${STEPS:-cpu1 cpun gmg host gamg logs}
want() { case " $STEPS " in *" $1 "*) return 0 ;; esac; return 1; }
mkdir -p $OUT; J=$OUT/gpu_scaling.jsonl
# Runs already in $J are skipped, so a sweep that stopped (a lost Colab runtime)
# carries on where it was; delete $OUT to start over.
touch $J; [ -n "$(tail -c1 $J)" ] && echo >> $J    # a line cut off by a crash ends here
[ -n "${DEEPEARTH_SOLCX_LIB:-}" ] || CASES=${CASES/solcx/}
for c in $CASES; do
  common="$c $NS element=p2 velocity_pc=gmg solver=iterative repeat=2 skip=$J"
  want cpu1 && { echo "== $c cpu np=1"; $PY $SW $common | tee -a $J; }
  if [ "$NP" -gt 1 ] && want cpun; then
    echo "== $c cpu np=$NP"; mpirun --allow-run-as-root --oversubscribe -np $NP $PY $SW ${common/$NS/$NS_MPI} | tee -a $J
  fi
  want gmg && { echo "== $c $DEVICE gmg"; $PY $SW $common device=$DEVICE schur_pc=jacobi | tee -a $J; }
  want host && { echo "== $c $DEVICE gmg, CPU assembly"; $PY $SW $common device=$DEVICE schur_pc=jacobi assembly=host | tee -a $J; }
  want gamg && { echo "== $c $DEVICE gamg"; $PY $SW ${common/velocity_pc=gmg/velocity_pc=gamg} device=$DEVICE schur_pc=jacobi | tee -a $J; }
done
want logs || { echo "results in $J"; exit 0; }
# one -log_view per device at the largest size, for the GPU/CPU copy counts
n=${NS##*,}
logged() { grep -q "Performance Summary" "$1" 2>/dev/null; }
logged $OUT/log_cpu.txt || PETSC_OPTIONS=-log_view $PY $SW iso $n element=p2 velocity_pc=gmg solver=iterative \
  > $OUT/log_cpu.txt 2>&1
logged $OUT/log_$DEVICE.txt || PETSC_OPTIONS="-log_view -log_view_gpu_time" $PY $SW iso $n element=p2 \
  velocity_pc=gmg solver=iterative device=$DEVICE schur_pc=jacobi > $OUT/log_$DEVICE.txt 2>&1
echo "results in $J"
