#!/bin/bash
# usage: ASPECT=/path/aspect.exe PLUGIN=libdeepearth_box.so SOLCX_PLUGIN=libsolcx.so \
#        ./run_aspect.sh <iso|tdep|sdepv|solcx> <refinement> [stokes solver type] [linear tol] [np]
# Prints ASPECT's own "Solve Stokes system" wall time and total wall time.
case=$1; R=$2; ST=${3:-"block AMG"}; LT=${4:-1e-7}; NP=${5:-1}; here=$(cd "$(dirname "$0")" && pwd)
d=runs/${case}_r${R}_$(echo $ST | tr ' ' _)_np${NP}; rm -rf $d; mkdir -p $d
SCHEME="no Advection, single Stokes"; NLTOL=1e-8; MODEL="deepearth box"; LAW=constant; RA=1e4; A=1; LIB="$PLUGIN, $SOLCX_PLUGIN"
POST="deepearth velocity dump"; CHEAP=200
case $case in
  tdep) LAW=tdep; A=0.1 ;;
  sdepv) LAW=sdepv; SCHEME=${SCHEME_NL:-"no Advection, iterated defect correction Stokes"}; NLTOL=${NLTOL_NL:-1e-8} ;;
  solcx) MODEL=SolCxMaterial; POST="SolCxPostprocessor, DeepEarth velocity dump" ;;
esac
sed -e "s|@LIB@|$LIB|" -e "s|@OUT@|$d/out|" -e "s|@SCHEME@|$SCHEME|" -e "s|@NLTOL@|$NLTOL|" \
    -e "s|@MODEL@|$MODEL|" -e "s|@LAW@|$LAW|" -e "s|@RA@|$RA|" -e "s|@A@|$A|" -e "s|@STOKES@|$ST|" \
    -e "s|@LTOL@|$LT|" -e "s|@CHEAP@|$CHEAP|" -e "s|@R@|$R|" -e "s|@POST@|$POST|" \
    $here/box.prm.template > $d/box.prm
s=$(date +%s.%N)
mpirun --allow-run-as-root -np $NP $ASPECT $d/box.prm > $d/log 2>&1
rc=$?; e=$(date +%s.%N)
# Stokes cost = assemble + build preconditioner + solve (final timer table), like DeepEarth's t_solve
ts=$(tac $d/log | grep -m3 -E "^\| (Assemble Stokes system|Build Stokes preconditioner|Solve Stokes system)" | awk -F'|' '{gsub(/[ s]/,"",$4); t+=$4} END {print t}')
nl=$(grep -c "Solving Stokes system" $d/log)
echo "aspect $case r=$R np=$NP stokes='$ST' ltol=$LT rc=$rc stokes_solves=$nl stokes=${ts}s $(PYTHONPATH=$here/../.. /usr/bin/python3.12 $here/aspect_err.py $case $d/out/velocity_dump.txt) wall=$(echo "$e - $s" | bc)s"
