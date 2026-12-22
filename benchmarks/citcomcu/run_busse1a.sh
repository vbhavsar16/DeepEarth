#!/bin/bash
# CitcomCU on Busse et al. (1994) case 1a, one core.
# usage: CITCOM=<citcomcu binary> benchmarks/citcomcu/run_busse1a.sh LEVELS STEPS SPACING [PERTURBMAG] [OUTDIR]
#   LEVELS 4 -> 16 x 8 x 16 elements, 5 -> 32 x 16 x 32; PERTURBMAG "x,y" (default 0.05,0.05)
# The binary needs citcomcu_sum_perturbations.patch. Writes OUTDIR/series.jsonl (citcom_busse.py).
set -e
here=$(cd "$(dirname "$0")" && pwd)
L=$1; STEPS=$2; SP=$3; PM=${4:-0.05,0.05}; d=${5:-/tmp/citcom_busse_L$L}
: "${CITCOM:?set CITCOM to the CitcomCU binary}"
rm -rf "$d"; mkdir -p "$d/out"; cd "$d"
N=$((2**L+1)); NY=$((2**(L-1)+1))
sed "s/@L@/$L/; s/@N@/$N/g; s/@NY@/$NY/; s/@ACC@/1e-5/; s/@NPX@/1/; s/@NPZ@/1/; s/@STEPS@/$STEPS/; s/@SP@/$SP/" \
    "$here/input_busse1a.template" > input
sed -i "s/^perturbmag=.*/perturbmag=$PM/" input
mpirun --allow-run-as-root -np 1 "$CITCOM" input > log 2>&1
${PY:-python3} "$here/citcom_busse.py" out/caseA > series.jsonl
