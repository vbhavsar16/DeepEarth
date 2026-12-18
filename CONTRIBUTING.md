# Contributing to DeepEarth

Thank you for helping. DeepEarth is meant for the geodynamics community, so every
change has to keep the code verified: a new feature comes with a test, and new
physics comes with a benchmark.

## Set up

```bash
git clone https://github.com/vbhavsar16/DeepEarth
cd DeepEarth
mamba env create -f environment.yml      # or conda; PETSc with MUMPS and hypre
mamba activate deepearth
pip install -e .
pytest -q                                # about 30 s
```

Debian/Ubuntu also work with the system PETSc:
`apt install python3-petsc4py python3-yaml python3-h5py` and `pip install gmsh`.

## Making a change

1. Open an issue first for anything larger than a fix, so the design can be
   agreed before the work.
2. Work on a branch and open a pull request. Continuous integration runs the
   full test suite (Linux, conda-forge PETSc and Ubuntu's PETSc 3.19, plus an
   MPI run); it must pass.
3. Add tests:
   - a unit test for new code paths,
   - a convergence or benchmark test for new physics or numerics (analytic or
     manufactured solution, or a published community benchmark with its
     reference values and tolerance in the test's docstring),
   - a serial-versus-MPI check for anything that runs in parallel.
4. Update `CHANGES.md` under "unreleased".

## Adding an input parameter

Parameters are defined only in `deepearth/params.py` (type, default, units,
documentation, which models use it). After changing the schema, regenerate the
reference and commit it:

```bash
deepearth params --markdown > docs/parameters.md
```

A test fails if the two differ. Never break existing input files in a MINOR
release: add a new key with a default that keeps the old behaviour.

## Style

- Python, vectorised with numpy; C only where performance needs it
  (`deepearth/_c`, with a numpy fallback).
- Every solver choice stays user-selectable; defaults are adaptive (`auto`).
- Docstrings say what a function computes, its units and the reference it
  follows.
- Keep functions short and readable; prefer clear names over comments.

## Reporting problems

Open a GitHub issue with the input file, the full command, the output of
`deepearth check model.yaml`, and the PETSc version (printed in every
`*_diagnostics.json`).

## Licence

DeepEarth is MIT-licensed. Contributions are accepted under the same licence. Do
not add code under incompatible licences (e.g. GPL); the SolCx analytic
solution, for example, is built separately and not shipped.
