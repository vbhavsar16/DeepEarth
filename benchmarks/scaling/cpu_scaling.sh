#!/bin/bash
# Strong and weak CPU scaling of the DeepEarth Stokes solvers, with MPI.
#
#   2D: P2-P1 free-slip box (the isoviscous problem of the code comparison),
#       velocity GMG + Schur Mp/eta (BoomerAMG), benchmarks/common/deepearth_sweep.py
#   3D: Q2-Q1 free-slip box, velocity GMG + Schur Mp/eta, benchmarks/scaling/stokes3d_scaling.py
#       (isoviscous and a 1000x viscosity jump)
#
# strong: one problem size on every process count in NPS
#         (2D n = N2S cells per side, 3D N3S^3 cells)
# weak:   the same work per process: 2D n = W2 sqrt(np) (np = 1, 4, 16, 64, ...),
#         3D W3^3 cubic cells per process, the box doubled in x, y, z in turn (np a power of 2)
#
#   NPS="1 2 4 8 16 32 44 88 176" [HOSTFILE=hosts] [KINDS="strong2d strong3d weak2d weak3d"] \
#       OUT=scaling_results ./cpu_scaling.sh
#
# Results: $OUT/scaling.jsonl (one JSON line per run). A point already done (listed in
# $OUT/done.txt) is skipped, so a stopped sweep carries on; delete $OUT to start over.
# Run nothing else on the machines meanwhile: the timings are the result.
set -u
here=$(cd "$(dirname "$0")" && pwd); root=$here/../..
export PYTHONPATH=$root OMP_NUM_THREADS=1 MPLBACKEND=Agg
PY=${PY:-python}
NPS=${NPS:-"1 2 4"}
KINDS=${KINDS:-"strong2d strong3d weak2d weak3d"}
OUT=${OUT:-scaling_results}
N2S=${N2S:-1024}      # 2D strong: 9.4M unknowns
N3S=${N3S:-64}        # 3D strong: 64^3 cells, 6.7M unknowns
W2=${W2:-256}         # 2D weak: 256^2 cells (592k unknowns) per process
W3=${W3:-32}          # 3D weak: 32^3 cells (0.85M unknowns) per process
C3=${C3:-"1 1000"}    # 3D strong: viscosity jumps to run
REP3=${REP3:-2}       # 3D: best of REP3 complete solves (the first is t_first)
REP2=${REP2:-2}       # 2D: best of REP2 solves (each run also times a second solve, t_resolve)
MPIRUN=${MPIRUN:-"mpirun --allow-run-as-root --oversubscribe --bind-to core"}
[ -n "${HOSTFILE:-}" ] && MPIRUN="$MPIRUN --hostfile $HOSTFILE"
mkdir -p "$OUT"; J=$OUT/scaling.jsonl; D=$OUT/done.txt; touch "$J" "$D"
SW2=$root/benchmarks/common/deepearth_sweep.py
SW3=$here/stokes3d_scaling.py

run() {   # run <tag> <np> <args...>
  local tag=$1 p=$2; shift 2
  grep -qx "$tag" "$D" && { echo "== $tag (done)"; return; }
  echo "== $tag"
  if $MPIRUN -np "$p" $PY "$@" out="$J"; then echo "$tag" >> "$D"; else echo "!! $tag failed" >&2; fi
}

is_pow2() { local p=$1; [ "$p" -gt 0 ] && [ $((p & (p - 1))) -eq 0 ]; }
isqrt() { $PY -c "import math, sys; r = math.isqrt($1); sys.exit(0 if r * r == $1 else 1)" && \
          $PY -c "import math; print(math.isqrt($1))"; }

for k in $KINDS; do
  for p in $NPS; do
    case $k in
      strong2d) run "strong2d n=$N2S np=$p" "$p" "$SW2" iso "$N2S" element=p2 velocity_pc=gmg \
                    solver=iterative repeat=$REP2 ;;
      strong3d) for c in $C3; do
                  run "strong3d n=$N3S contrast=$c np=$p" "$p" "$SW3" "$N3S,$N3S,$N3S" contrast=$c repeat=$REP3
                done ;;
      weak2d)   r=$(isqrt "$p") || continue
                n=$((W2 * r)); run "weak2d n=$n np=$p" "$p" "$SW2" iso "$n" element=p2 velocity_pc=gmg \
                    solver=iterative repeat=$REP2 ;;
      weak3d)   is_pow2 "$p" || continue
                nx=$W3 ny=$W3 nz=$W3 q=$p d=0
                while [ "$q" -gt 1 ]; do
                  case $d in 0) nx=$((nx * 2)) ;; 1) ny=$((ny * 2)) ;; 2) nz=$((nz * 2)) ;; esac
                  q=$((q / 2)); d=$(((d + 1) % 3))
                done
                for c in 1 1000; do
                  run "weak3d n=$nx,$ny,$nz contrast=$c np=$p" "$p" "$SW3" "$nx,$ny,$nz" contrast=$c repeat=$REP3 \
                      a=$($PY -c "print($nx / $nz)") b=$($PY -c "print($ny / $nz)")
                done ;;
    esac
  done
done
echo "results in $J"
