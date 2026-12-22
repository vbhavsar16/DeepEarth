while pgrep -f "[b]ash /root/diag.sh" >/dev/null; do sleep 1; done
cd /root/DeepEarth
export PATH=/root/env/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONPATH=/root/DeepEarth OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
D=/root/diag; SW=benchmarks/common/deepearth_sweep.py
A="iso 1024 element=p2 velocity_pc=gmg solver=iterative device=cuda schur_pc=jacobi repeat=1"
echo "$(date -u +%T) 8gpu_aware_bound"
PETSC_OPTIONS="-use_gpu_aware_mpi 1 -log_view :$D/lv_8gpu_aware_bound.txt -log_view_gpu_time" timeout -k 10 90 mpirun --oversubscribe --bind-to core -np 8 /root/gpu_bind.sh python $SW $A > $D/r_8gpu_aware_bound.jsonl 2> $D/e_8gpu_aware_bound.txt; echo "exit $?"
cp /root/diag.log /root/diag2.sh $D/; cd /root && tar czf diag_all.tar.gz diag && echo "$(date -u +%T) DIAG2 DONE"
