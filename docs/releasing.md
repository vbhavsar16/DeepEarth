# Releasing (maintainers)

How a version of DeepEarth goes out: the code on GitHub, a citable archive on
Zenodo, the manual on GitHub Pages, the Docker image on the GitHub Container
Registry and the conda-forge package. Steps marked *once* are done only
for the first release.

## Before the first release (once)

1. **Make the repository public** (Settings > General > Danger zone >
   Change visibility). Journals require the code to be public at submission.
2. **Manual:** Settings > Pages > Build and deployment > Source:
   *GitHub Actions*. The `docs` workflow then publishes the manual on every
   merge to `main`, at `https://<owner>.github.io/<repo>/`.
3. **Zenodo:** sign in at [zenodo.org](https://zenodo.org) with GitHub,
   open *GitHub* in the account menu and switch the repository on. From then
   on every GitHub release is archived with its own DOI, using the metadata
   in `.zenodo.json` (keep it in step with `CITATION.cff`), plus a concept DOI that always points to the latest
   version.
4. **Container registry:** after the first image is pushed, open the
   package on GitHub (Packages) and set its visibility to public.

## Each release

1. Set the version in `deepearth/__init__.py`, `CITATION.cff` and
   `.zenodo.json` (for example `1.0.0`), move the "unreleased" entries of `CHANGES.md` under it, and merge.
2. Create a GitHub release with the tag `v1.0.0` from `main`, with the
   `CHANGES.md` entry as its notes. This
   - archives the code on Zenodo (a new DOI),
   - builds and pushes `ghcr.io/<owner>/<repo>:1.0.0` and `:latest`.
   After the first push only, make the image public: on GitHub, open the
   `deepearth` package, Package settings, Change visibility, Public.
3. Add the new version DOI to `README.md`, `CITATION.cff` (`identifiers`) and
   `docs/citing.md`, and to the paper's code-availability section. The
   concept ("all versions") DOI stays the same.
4. **conda-forge**, first release only: fork
   [conda-forge/staged-recipes](https://github.com/conda-forge/staged-recipes),
   copy `packaging/conda-forge/recipe.yaml` (the v1 recipe format that
   staged-recipes now asks for) to `recipes/deepearth/recipe.yaml`, and open a
   pull request (done for v1.0.0 on Dec 19 2026). After it is merged,
   conda-forge creates the `deepearth-feedstock` repository with you as
   maintainer, and its bot opens the update pull request for each later
   release on its own (the version and the tarball's sha256:
   `curl -sL https://github.com/vbhavsar16/DeepEarth/archive/refs/tags/v<version>.tar.gz | sha256sum`).

## Benchmark data for a paper

The scripts and the small results (JSON) live in the repository, under
`benchmarks/` and `results/`. Large outputs (fields, checkpoints, logs) go
into a separate Zenodo *dataset* record, one per paper, linked to the code
record ("is supplemented by") and cited in the paper's data-availability
statement. See [Reproducing the published results](reproducibility.md).

## Commit identity

Commits and tags are made as the maintainer:

```bash
git config user.name  "Vivek Bhavsar"
git config user.email "55766114+vbhavsar16@users.noreply.github.com"
```
