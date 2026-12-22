# Citing DeepEarth

If you use DeepEarth in published work, please cite the software and, once
published, the methods paper. The repository's `CITATION.cff` holds the
details, and GitHub's "Cite this repository" button turns it into BibTeX or
APA.

Every release is archived on Zenodo with its own DOI. Cite the version you
used (`deepearth --version`, or `deepearth.__version__`):

- Bhavsar, V. (2026). DeepEarth: PETSc-based modelling of subduction zones
  and mantle convection (version 1.1.0) [software]. Zenodo.
  <https://doi.org/10.5281/zenodo.25403092>

That DOI covers all versions and always resolves to the latest release. The
Zenodo page lists the DOI of each version, for example
<https://doi.org/10.5281/zenodo.25403093> for version 1.0.0.

DeepEarth builds on earlier work; please cite it too where relevant:

- Bhavsar, V., Jadamec, M., & Knepley, M. (2025). Influence of initial slab
  dip, plate interface coupling, and nonlinear rheology on dynamic weakening
  at the lithosphere-asthenosphere boundary. *Journal of Geophysical
  Research: Solid Earth*, 130(1), e2023JB028423.
  <https://doi.org/10.1029/2023JB028423>
- Bhavsar, V. *Two-Dimensional Modeling of the Dynamics of Non-linear Flow in
  Subduction Zones* (PhD dissertation).
  [ProQuest](https://www.proquest.com/openview/6908ade40047163cba3d310cc35dc073/1)
- Bhavsar, V., Jadamec, M., & Knepley, M. (2024). CitcomCUvbh23 (version 5)
  [software]. figshare. <https://doi.org/10.6084/m9.figshare.25686465>

DeepEarth is built on PETSc and petsc4py; please also cite them
(<https://petsc.org/release/#citing-petsc>), and MUMPS, hypre and gmsh where
your runs use them.
