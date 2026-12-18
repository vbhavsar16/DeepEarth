#!/bin/bash
# Run CitcomCU on the y-invariant free-slip box.
# usage: CITCOM=/path/to/citcomcu.mpi ./run_citcomcu.sh <isoviscous|tdep|sdepv|...> <levels> <accuracy> [sdepv_misfit] [nprocs]
# levels L gives (2^L) x (2^L) x 2^(L-1) Q1 elements (mgunitx = mgunitz = 2, mgunity = 1).
# Reported: CitcomCU's own "cpu time for velocity step" (solve), wall time of the
# whole run, nonlinear iterations, and the velocity error (analytic for
# isoviscous, else against the DeepEarth reference in $DEEPEARTH_REF).
case=$1; L=$2; ACC=$3; MIS=${4:-1e-3}; NP=${5:-1}; here=$(cd "$(dirname "$0")" && pwd)
N=$((2*2**(L-1)+1)); NY=$((2**(L-1)+1))
d=runs/${case}_L${L}_a${ACC}_m${MIS}_np${NP}; rm -rf $d; mkdir -p $d/out; cd $d
case $NP in 1) NPX=1; NPZ=1;; 2) NPX=2; NPZ=1;; 4) NPX=2; NPZ=2;; 8) NPX=4; NPZ=2;; *) echo "NP must be 1,2,4,8"; exit 1;; esac
sed "s/@L@/$L/; s/@N@/$N/g; s/@NY@/$NY/; s/@ACC@/$ACC/; s/@MIS@/$MIS/; s/@NPX@/$NPX/; s/@NPZ@/$NPZ/" $here/input_${case}.template > input
s=$(date +%s.%N)
[ "$case" = solcx ] && export DEEPEARTH_XJUMP=0.5   # needs citcomcu_solcx_xjump.patch
mpirun --allow-run-as-root -np $NP "$CITCOM" input > log 2>&1 || true   # CitcomCU exits non-zero after a normal stokes_flow_only run
e=$(date +%s.%N)
T=$(grep -o "velocity step = [0-9.e+-]*" log | head -1 | awk '{print $4}')
NIT=$(grep -c "starting the do loop" log)
c=$case; [ "$case" = isoviscous ] && c=iso
err=$(/usr/bin/python3.12 $here/citcom_l2.py $c out/caseA)      # integrated L2 error, all ranks
echo "citcomcu $case L=$L nel=$((N-1))x$((N-1))x$((NY-1)) np=$NP accuracy=$ACC misfit=$MIS nl_its=$NIT solve=${T}s wall=$(echo "$e - $s" | bc)s $err"
