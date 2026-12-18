#!/bin/bash
# Every DeepEarth / CitcomCU / ASPECT run behind docs/code_comparison.md, one at a time
# (nothing else running, so timings are clean).  Output: $OUT/*.txt|jsonl.
#   CITCOM=... ASPECT=... PLUGIN=... SOLCX_PLUGIN=... DEEPEARTH_SOLCX_LIB=... \
#   REF_TDEP=ref_tdep512.npz REF_SDEPV=ref_sdepv.npz OUT=results ./run_all.sh
set -u
here=$(cd "$(dirname "$0")" && pwd); root=$here/../..
export PYTHONPATH=$root
OUT=${OUT:-results}; mkdir -p $OUT; OUT=$(cd $OUT && pwd)
PY=/usr/bin/python3.12; SW=$root/benchmarks/common/deepearth_sweep.py
CC=$root/benchmarks/citcomcu/run_citcomcu.sh; AS=$root/benchmarks/aspect/run_aspect.sh
mpi() { mpirun --allow-run-as-root -np "$@"; }
ref() { case $1 in tdep) echo $REF_TDEP;; sdepv) echo $REF_SDEPV;; *) echo none;; esac; }

# ---- DeepEarth, 1 core (auto solver: MUMPS below 60k unknowns, else FGMRES + Schur
#      with the geometric-multigrid velocity block), P2-P1 triangles and Q2-Q1
#      quads, then iterative on 1/2/4 cores.  ltol = ASPECT's linear tolerance.
# T-dep reference (P2, n=512, rtol 1e-12):
#   DEEPEARTH_REF=$REF_TDEP $PY $SW tdep ref512 velocity_pc=gmg solver=iterative ltol=1e-12
for c in iso tdep solcx; do for e in p2 q2; do
  DEEPEARTH_REF=$(ref $c) $PY $SW $c 8,16,32,64,128,256 element=$e velocity_pc=gmg ltol=1e-7 repeat=2 >> $OUT/deepearth.jsonl
  for np in 1 2 4; do DEEPEARTH_REF=$(ref $c) mpi $np $PY $SW $c 64,128,256 element=$e velocity_pc=gmg solver=iterative ltol=1e-7 repeat=2 >> $OUT/deepearth_parallel.jsonl; done
done; done
for m in newton picard-newton; do DEEPEARTH_REF=$REF_SDEPV $PY $SW sdepv 8,16,32,64 method=$m >> $OUT/deepearth.jsonl; done
DEEPEARTH_REF=$REF_SDEPV $PY $SW sdepv 16,32,64 method=newton rtol=1e-5 >> $OUT/deepearth.jsonl

# ---- ASPECT (block AMG), 1 core, then 2/4 cores at the large sizes
cd $OUT; mkdir -p aspect; cd aspect
for c in iso tdep solcx; do for r in 3 4 5 6 7 8; do DEEPEARTH_REF=$(ref $c) $AS $c $r >> $OUT/aspect.txt; done; done
for t in 1e-3 1e-4 1e-5; do for r in 3 4 5 6; do DEEPEARTH_REF=$REF_SDEPV NLTOL_NL=$t $AS sdepv $r | sed "s/^/nltol=$t /" >> $OUT/aspect.txt; done; done
for np in 2 4; do for c in iso solcx; do for r in 7 8; do DEEPEARTH_REF=$(ref $c) $AS $c $r "block AMG" 1e-7 $np >> $OUT/aspect_parallel.txt; done; done; done

# ---- CitcomCU (y-invariant 3D), 1 core, then 2/4 cores
cd $OUT; mkdir -p citcom; cd citcom
for c in isoviscous tdep solcx; do for L in 4 5 6 7; do DEEPEARTH_REF=$(ref ${c/isoviscous/iso}) $CC $c $L 1e-4 >> $OUT/citcom.txt; done; done
for L in 4 5 6 7; do DEEPEARTH_REF=$REF_SDEPV $CC sdepv $L 1e-4 1e-3 >> $OUT/citcom.txt; done
for np in 2 4; do for c in isoviscous solcx; do for L in 6 7; do DEEPEARTH_REF=$(ref ${c/isoviscous/iso}) $CC $c $L 1e-4 1e-3 $np >> $OUT/citcom_parallel.txt; done; done
  DEEPEARTH_REF=$REF_SDEPV $CC sdepv 6 1e-4 1e-3 $np >> $OUT/citcom_parallel.txt; done
echo ALL_DONE >> $OUT/citcom_parallel.txt
