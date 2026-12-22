#!/bin/bash
# The DeepEarth / ASPECT / CitcomCU timing comparison (benchmarks/paper/run_all.sh) on ONE
# rented machine, all three codes built and timed there in one session, one run at a time.
# Everything comes from Ubuntu 24.04 packages, as in docs/code_comparison.md: PETSc 3.19
# (python3-petsc4py), deal.II 9.5.1 (for ASPECT 3.0.0) and Open MPI.
#
#   nohup bash run_cmp_node.sh > run.log 2>&1 &      (then: tail -f run.log)
#
# Steps: install packages (~5 min), build ASPECT 3.0.0 and its two plugins, CitcomCU
# (doi:10.6084/m9.figshare.25686465 with the two harness patches) and the SolCx library,
# make the two DeepEarth reference solutions, then run the comparison and the
# assembly timings. At the end everything is in ~/cmp_results.tar.gz: copy it to your
# computer and TERMINATE the instance.
#
# Needs: Ubuntu 24.04, root or sudo, internet. Run nothing else on the machine meanwhile.
# The machine powers itself off SHUTDOWN_MIN minutes (default 30) after the end, failed or
# not. This does NOT stop the billing: the provider may still show it as running, at the full
# price, until you stop or delete it in the console. SHUTDOWN_MIN=0 disables the power-off.
set -u
T0=$(date +%s)
W=$PWD; O=$W/cmp_results; mkdir -p "$O"
log() { echo "[$(date -u +%H:%M:%S) +$(( ($(date +%s) - T0) / 60 ))min] $*" | tee -a "$O/progress.txt"; }
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
SHUTDOWN_MIN=${SHUTDOWN_MIN:-30}
finish() { cd "$W"; tar czf cmp_results.tar.gz cmp_results; touch cmp_results.done
           [ "$SHUTDOWN_MIN" -gt 0 ] && $SUDO shutdown -h +"$SHUTDOWN_MIN" "cmp run finished"; }
die() { log "FAILED: $*"; finish; exit 1; }
. /etc/os-release
[ "$VERSION_ID" = 24.04 ] || die "needs Ubuntu 24.04 (this is $PRETTY_NAME)"
{ lscpu; free -g; uname -a; cat /etc/os-release; } > "$O/cpu_info.txt" 2>&1
NCORE=$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)
log "$NCORE physical cores, $(nproc) logical"

# ---------------------------------------------------------------- packages
log "installing packages"
export DEBIAN_FRONTEND=noninteractive
# Ubuntu's automatic updates would run during the timings (they did on Dec 22 2026)
$SUDO systemctl disable --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service > /dev/null 2>&1
$SUDO apt-get update -q > "$O/apt.log" 2>&1
$SUDO apt-get install -y -q --no-install-recommends build-essential gfortran cmake git curl unzip bc \
    ca-certificates libdeal.ii-dev petsc-dev python3-petsc4py python3-mpi4py python3-dev python3-numpy python3-scipy \
    python3-matplotlib python3-yaml python3-h5py python3-pip openmpi-bin libopenmpi-dev \
    libglu1-mesa libxcursor1 libxft2 libxinerama1 >> "$O/apt.log" 2>&1 || die "apt-get (see apt.log)"
/usr/bin/python3.12 -m pip install -q --break-system-packages gmsh >> "$O/apt.log" 2>&1 || die "pip gmsh"
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
/usr/bin/python3.12 -c "from mpi4py import MPI" || die "mpi4py (needed by the 2- and 4-core runs)"
/usr/bin/python3.12 -c "from petsc4py import PETSc; print('PETSc', PETSc.Sys.getVersion())" >> "$O/progress.txt" 2>&1 \
  || export PETSC_DIR=/usr/lib/petscdir/petsc3.19/x86_64-linux-gnu-real
dpkg -l libdeal.ii-dev petsc-dev python3-petsc4py openmpi-bin | grep '^ii' > "$O/versions.txt"

# ---------------------------------------------------------------- codes
[ -d "$W/DeepEarth" ] || git clone -q https://github.com/vbhavsar16/DeepEarth.git "$W/DeepEarth"
R=$W/DeepEarth; git -C "$R" log --oneline -1 > "$O/commit.txt"; export PYTHONPATH=$R
log "DeepEarth $(cat "$O/commit.txt")"

log "building ASPECT 3.0.0"
[ -d "$W/aspect" ] || git clone -q --depth 1 --branch v3.0.0 https://github.com/geodynamics/aspect.git "$W/aspect"
mkdir -p "$W/aspect-build"; cd "$W/aspect-build"
J=$(( $(free -g | awk '/^Mem/ {print $2}') / 6 )); N=$(nproc --all)   # ~5.5 GB per compile; plain nproc would obey OMP_NUM_THREADS=1
[ "$J" -lt 1 ] && J=1; [ "$J" -gt "$N" ] && J=$N
cmake -DCMAKE_BUILD_TYPE=Release "$W/aspect" > "$O/aspect_build.log" 2>&1 && make -j"$J" >> "$O/aspect_build.log" 2>&1 \
  || die "ASPECT build (see aspect_build.log)"
ASPECT=$(ls "$W"/aspect-build/aspect-release "$W"/aspect-build/aspect 2>/dev/null | head -1)
[ -x "$ASPECT" ] || die "no ASPECT executable"
for pl in deepearth:"$R/benchmarks/aspect" solcx:"$W/aspect/benchmarks/solcx"; do
  d=$W/plugin_${pl%%:*}; mkdir -p "$d"; cd "$d"
  { cmake -DCMAKE_BUILD_TYPE=Release -DAspect_DIR="$W/aspect-build" "${pl#*:}" && make -j8; } >> "$O/aspect_build.log" 2>&1 \
    || die "ASPECT plugin ${pl%%:*}"
done
PLUGIN=$(ls "$W"/plugin_deepearth/lib*.so | head -1); SOLCX_PLUGIN=$(ls "$W"/plugin_solcx/lib*.so | head -1)
ASPECT_DIR=$W/aspect bash "$R/benchmarks/solcx/build_solcx_lib.sh" "$W" >> "$O/aspect_build.log" 2>&1 || die "SolCx library"
export DEEPEARTH_SOLCX_LIB=$W/libsolcx.so
log "ASPECT: $ASPECT, plugins $PLUGIN $SOLCX_PLUGIN"

log "building CitcomCU"
mkdir -p "$W/citcomcu"; cd "$W/citcomcu"
[ -f Source.zip ] || curl -fsSL -o Source.zip https://ndownloader.figshare.com/files/50101554 || die "CitcomCU download"
rm -rf src; mkdir src; cd src; unzip -q ../Source.zip
patch -s Convection.c < "$R/benchmarks/citcomcu/citcomcu_y_invariant_perturbation.patch" || die "CitcomCU patch 1"
patch -s -p0 < "$R/benchmarks/citcomcu/citcomcu_solcx_xjump.patch" || die "CitcomCU patch 2"
rm -f ./*.o; make CC=mpicc LinuxOPTIM="-O2 -fcommon -w" > "$O/citcom_build.log" 2>&1   # its final mv to the author's bin dir fails: harmless
CITCOM=$W/citcomcu/src/citcomcuARI70708N.mpi
[ -x "$CITCOM" ] || die "CitcomCU build (see citcom_build.log)"

# ---------------------------------------------------------------- references
cd "$R"; SW=$R/benchmarks/common/deepearth_sweep.py
log "reference solutions"
REF_TDEP=$W/ref_tdep512.npz REF_SDEPV=$W/ref_sdepv.npz
[ -f "$REF_TDEP" ] || DEEPEARTH_REF=$REF_TDEP /usr/bin/python3.12 "$SW" tdep ref512 velocity_pc=gmg solver=iterative ltol=1e-12 \
  >> "$O/refs.log" 2>&1 || die "tdep reference"
[ -f "$REF_SDEPV" ] || DEEPEARTH_REF=$REF_SDEPV /usr/bin/python3.12 benchmarks/citcomcu/deepearth_sdepv.py ref 128 \
  >> "$O/refs.log" 2>&1 || die "sdepv reference"

# ---------------------------------------------------------------- runs
log "START assembly timings (1 core, P2-P1 n=512, 2.36M unknowns)"
/usr/bin/python3.12 "$SW" iso 512 element=p2 velocity_pc=gmg solver=iterative repeat=2 >> "$O/assembly.jsonl" 2>> "$O/assembly.log"
log "START comparison"
export CITCOM ASPECT PLUGIN SOLCX_PLUGIN REF_TDEP REF_SDEPV
OUT=$O/comparison bash benchmarks/paper/run_all.sh > "$O/comparison.log" 2>&1
log "END comparison (exit $?)"
log "DONE in $(( ($(date +%s) - T0) / 60 )) min. Copy ~/cmp_results.tar.gz, then TERMINATE the instance."
finish
