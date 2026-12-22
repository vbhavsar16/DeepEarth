#!/bin/bash
# Busse et al. (1994) 3D convection benchmark, cases 1a and 2, at three resolutions,
# with the deepearth command and the busse_1a / busse_2 templates (one core each).
# Output: $OUT/busse_<case>_<nx>x<ny>x<nz>{_diagnostics.json,_input.yaml} (fields are not kept).
#   OUT=results/busse1994 benchmarks/busse/run_busse.sh [1a|2]
set -eu
here=$(cd "$(dirname "$0")" && pwd); root=$here/../..
OUT=${OUT:-$root/results/busse1994}; mkdir -p "$OUT"
PY=${PY:-python3}
run() {  # case nx ny nz
  local name=busse_$1_$2x$3x$4
  PYTHONPATH=$root $PY -m deepearth run "$root/deepearth/templates/busse_$1.yaml" -q \
    -s name=$name -s mesh.cells=$4 -s mesh.cells_x=$2 -s mesh.cells_y=$3 \
    -s output.directory="$OUT" -s output.format=none
}
for c in ${1:-1a 2}; do
  if [ "$c" = 1a ]; then for n in 8 16 24; do run 1a $n $((n / 2)) $n; done
  else for n in 8 16 24; do run 2 $n $n $n; done; fi
done
