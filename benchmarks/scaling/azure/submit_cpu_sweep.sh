#!/bin/bash
# Submit the CPU scaling sweep to Azure ML, one MPI job per point (needs the Azure CLI
# with the ml extension, signed in, and defaults for the workspace:
#   az configure --defaults group=<resource group> workspace=<workspace>).
# Each job gets whole nodes to itself, so jobs that run side by side on different nodes
# do not disturb each other's timings (only the shared network for multi-node points).
#   PPN=44 NODES="1 2 3 4" ./submit_cpu_sweep.sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
PPN=${PPN:-44}; NODES=${NODES:-"1 2 3 4"}; LOW=${LOW:-"1 2 4 8 16 32"}
N2S=${N2S:-1024}; N3S=${N3S:-64}; W3=${W3:-32}
submit() {   # submit <nodes> <ppn> <name> <command>
  az ml job create -f "$here/job_cpu_point.yml" \
    --set resources.instance_count="$1" distribution.process_count_per_instance="$2" \
    --set display_name="$3" --set command="$4 out=\${{outputs.results}}/scaling.jsonl" \
    --query name -o tsv
}
S2="python benchmarks/common/deepearth_sweep.py iso $N2S element=p2 velocity_pc=gmg solver=iterative repeat=2"
S3="python benchmarks/scaling/stokes3d_scaling.py $N3S,$N3S,$N3S repeat=2"
# within one node: 1 .. 32 processes
for p in $LOW; do
  submit 1 "$p" "strong2d-np$p" "$S2"
  for c in 1 1000; do submit 1 "$p" "strong3d-c$c-np$p" "$S3 contrast=$c"; done
done
# whole nodes
for n in $NODES; do
  p=$((n * PPN))
  submit "$n" "$PPN" "strong2d-np$p" "$S2"
  for c in 1 1000; do submit "$n" "$PPN" "strong3d-c$c-np$p" "$S3 contrast=$c"; done
done
echo "submitted; collect with: az ml job download -n <job> --output-name results"
