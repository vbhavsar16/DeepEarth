# DeepEarth, ASPECT and CitcomCU: timings of Dec 22 2026

All three codes were run one after the other on one machine, one job at a time, with
`benchmarks/scaling/rental/run_cmp_node.sh` (which builds the codes and calls
`benchmarks/paper/run_all.sh`).

- **Machine:** cloud virtual machine with 16 physical cores of Intel Xeon Gold 6230R (2.1 GHz) and
  64 GB of memory, Ubuntu 24.04.
- **Codes:** DeepEarth commit 306029a (public repository) on PETSc 3.19.6; ASPECT 3.0.0 (Release build) on
  deal.II 9.5.1 and Trilinos 13.2; CitcomCU from figshare (10.6084/m9.figshare.25686465) with the
  two patches in `benchmarks/citcomcu/`. PETSc, deal.II and Trilinos are Ubuntu's packages.
- **Files:** `deepearth.jsonl`, `aspect.txt`, `citcom.txt` (1 core); `*_parallel.*` (1, 2 and 4 cores);
  `assembly.jsonl` (DeepEarth at 2.4 million unknowns, 1 core); `tables.md` (from `make_tables.py`).
- `second_machine_n256.txt`: ASPECT and DeepEarth at 592 thousand unknowns on a second machine (4-core virtual
  machine, Intel Xeon at 2.1 GHz), one run of ASPECT and the faster of two of DeepEarth, one core.
- An automatic system update ran during part of the first pass. Every run it could have touched was
  repeated after it had finished, and only the repeats are kept here. The disturbed runs had differed
  by about 4 %.

`dev_vm_2026-12/` holds the earlier timings from a 4-core development machine (Dec 11 to 18). They used
older DeepEarth versions, and the three codes were not run in the same week. The paper does not use them.
