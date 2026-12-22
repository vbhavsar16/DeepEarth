#!/bin/bash
# The DeepEarth side of the comparison with GAUZZ (Lee, Jang, Thieulot & So 2026, GMD 19, 9781):
# the same problems, solved by DeepEarth, at the paper's resolutions, for time-to-solution and accuracy.
#  1. SolCx (1e6 viscosity jump, free slip, unit square): P2-P1 at 256 ... 2048 cells per side
#     (GAUZZ reports 1024^2 = 9.4M unknowns: 17.8 s on 32 CPU cores, 2.25 s on one RTX 6000 Ada).
#     Needs DEEPEARTH_SOLCX_LIB (benchmarks/solcx/build_solcx_lib.sh) for the error.
#  2. Their 3D convection case: Blankenbach 1a rolls in a 1 x 0.4 x 1 box (template blankenbach_3d),
#     steady state at 10 ... 40 cells across the depth (GAUZZ: 100 x 40 x 100 MINI cells, 8.9M unknowns,
#     time stepping; Nu 4.881, Vrms 42.848 against 4.884409, 42.864947).
# Needs a node with >= 64 GB for the largest runs (ACCESS).  Usage:
#   NP="1 32 128" OUT=results/gauzz benchmarks/gauzz/run_gauzz_cases.sh [solcx|convection]
set -eu
here=$(cd "$(dirname "$0")" && pwd); root=$here/../..
OUT=${OUT:-$root/results/gauzz}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
PY=${PY:-python3}; NP=${NP:-1}
export PYTHONPATH=$root
mpi() { if [ "$1" = 1 ]; then shift; "$@"; else mpirun -np "$@"; fi; }
what=${1:-solcx convection}
for w in $what; do
  if [ "$w" = solcx ]; then
    for np in $NP; do
      mpi $np $PY $root/benchmarks/common/deepearth_sweep.py solcx 256,512,1024,2048 element=p2 \
        velocity_pc=gmg solver=iterative ltol=1e-8 repeat=2 | sed "s/^/{\"np\": $np, \"run\": /; s/$/}/" >> $OUT/solcx.jsonl
    done
  else
    for np in $NP; do for n in 10 20 30 40; do
      mpi $np $PY -m deepearth run $root/deepearth/templates/blankenbach_3d.yaml -q \
        -s name=blankenbach_3d_${n}_np$np -s mesh.cells=$n -s mesh.cells_x=$n -s mesh.cells_y=$((2 * n / 5)) \
        -s output.directory=$OUT -s output.format=none
    done; done
  fi
done
