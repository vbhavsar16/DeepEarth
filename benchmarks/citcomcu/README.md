# CitcomCU vs DeepEarth timing harness

Scripts used for `docs/citcomcu_comparison.md`.

1. Get CitcomCU (the version used: doi:10.6084/m9.figshare.25686465), apply
   `citcomcu_y_invariant_perturbation.patch` (makes the initial temperature
   mode independent of y when `perturbm=0`; CitcomCU has no 2D mode), and
   build it, e.g. `make CC=mpicc LinuxOPTIM="-O2 -fcommon -w"`.
2. Isoviscous box (analytic solution):
   `CITCOM=... ./run_citcomcu.sh isoviscous 5 1e-4` and
   `python deepearth_isoviscous.py 8,16,32,64` (from the repo root, with PYTHONPATH=.).
3. Temperature-dependent box (viscosity contrast 1e4): make the reference once
   with `python deepearth_tdep.py ref 256` (writes `ref_tdep.npz`, or `$DEEPEARTH_REF`), then
   `python deepearth_tdep.py sweep 8,16,32,64,128` and
   `CITCOM=... ./run_citcomcu.sh tdep 6 1e-4`.
