# Reproducing the published results

The scripts, inputs and raw results behind every benchmark, comparison and
figure in this manual are in this repository, so each can be rerun and
rebuilt. The comparison with ASPECT and CitcomCU also needs those two codes
built locally (below).

## Where everything lives

GitHub repository
: the code, the input files, the scripts that run every benchmark and
  comparison (`benchmarks/`, `examples/`), the raw results of those runs
  (`results/`, JSON and JSON Lines) and the scripts that turn them into the
  tables and figures (`benchmarks/paper/`).

Zenodo (from the first release, v1.0)
: an archived, citable copy of each release of the code (a DOI per
  version), and, with each paper, a separate dataset with the large outputs
  of its runs that are too big for the repository (fields, checkpoints,
  logs). Neither exists yet; their DOIs will be listed on
  [Citing DeepEarth](citing.md) and in the papers.

## Rerunning the benchmarks

```bash
pytest -q                                               # every verification test (minutes)
deepearth template blankenbach_2a > b2a.yaml && deepearth run b2a.yaml  # any single benchmark
OUT=results/comparison bash benchmarks/paper/run_all.sh     # the comparison with ASPECT and CitcomCU
python benchmarks/paper/make_tables.py results/comparison > tables.md
python benchmarks/paper/plot_comparison.py results/comparison comparison.pdf
```

The comparison needs ASPECT and CitcomCU built locally. `run_all.sh` lists
the environment variables that point to them; `benchmarks/aspect` holds the
ASPECT plugin and parameter file, and `benchmarks/citcomcu` the CitcomCU
patches and inputs (see its README). Runs record the DeepEarth version and git
commit, the PETSc version, the machine and the full input in every output
file, so a result can always be traced to the code that produced it.
