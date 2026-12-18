#!/bin/bash
# Build the SolCx analytic solution (Zhong 1996; Underworld/ASPECT implementation)
# as a small shared library for the DeepEarth SolCx benchmark.
#
# The analytic-solution source is GPL (Underworld 1.7 via ASPECT), so it is NOT
# vendored in DeepEarth (MIT). This script extracts it from an ASPECT checkout:
#   ASPECT_DIR=/path/to/aspect ./build_solcx_lib.sh [outdir]
set -euo pipefail
ASPECT_DIR=${ASPECT_DIR:?set ASPECT_DIR to an ASPECT source checkout}
OUT=${1:-$(dirname "$0")}
H="$ASPECT_DIR/benchmarks/solcx/solcx.h"
start=$(grep -n 'void _Velic_solCx(' "$H" | head -1 | cut -d: -f1)
end=$(awk -v s="$start" 'NR>s && /^      }$/ {print NR; exit}' "$H")
src=$(mktemp -d)/solcx.c
{
  echo '#include <math.h>'
  echo '#include <stddef.h>'
  echo '#include <assert.h>'
  sed -n "${start},${end}p" "$H" | sed -e 's/numbers::PI/M_PI/' -e 's/nullptr/NULL/g' -e 's/assert(0);/;/'
} > "$src"
cc -O2 -shared -fPIC -o "$OUT/libsolcx.so" "$src" -lm
echo "built $OUT/libsolcx.so"
