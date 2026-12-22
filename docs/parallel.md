# Parallel runs (MPI) and distributed meshes

```bash
mpirun -np 4 deepearth run case2.yaml
```

Every model (kinematic slab, box, SolCx) runs on any number of MPI processes.
3D boxes (model `convection3d`) are split into blocks of cells instead of
going through DMPlex; see [3D models](three_d.md#mpi).
The answer is the serial answer to round-off: the tests check this for each
solver and model (`tests/test_distributed.py`).

## How the mesh is shared

`mesh.partitioning` chooses one of two layouts:

| value | what each process stores | when |
|---|---|---|
| `distributed` | only its part of the mesh, plus one layer of neighbouring cells | default (`auto`) on more than one process |
| `replicated` | the whole mesh; assembly and solves are still split | default (`auto`) on one process |

A distributed mesh is made like this (`deepearth/distributed.py`):

1. Process 0 builds a coarse mesh: gmsh for the subduction model, a
   structured mesh for the boxes. It has the region tags and named
   boundaries.
2. PETSc DMPlex partitions it and sends each process its cells
   (`DMPlexDistribute`), keeping the tags and boundaries as DMPlex labels.
3. Every process refines its own part `mesh.refinements` times (box: as many
   times as needed to reach `mesh.cells`). Uniform refinement keeps the coarse
   mesh's grading, so the fine mesh equals the serially refined one, and it
   never exists on one process. All levels are kept for geometric multigrid.
4. One layer of neighbouring cells is added (`DMPlexDistributeOverlap`), so
   each process has every cell around the nodes it owns.

Triangles (P2-P1) and quadrilaterals (Q2-Q1) both work: DMPlex refines
either, and a Q2 cell-centre node is numbered like any other mesh point. The
subduction model makes its quadrilaterals with gmsh (Blossom recombination,
then one subdivision, so no triangle is left at any resolution).

A replicated mesh is shared the same way once it exists:
`DistributedMesh.from_replicated(levels)` splits the cells by recursive
coordinate bisection, every finer level follows its coarse parent cells (so
the levels nest for multigrid), and each process keeps its cells plus the
cells around the nodes it owns. From then on the solvers are the same as for
a distributed mesh, so `replicated` differs only in memory.

Each node (vertex, edge midpoint, Q2 cell centre) is owned by exactly one process: the
DMPlex star forest decides. Owned nodes get global numbers that are
contiguous per process; neighbours' nodes get their owner's number through
one PETSc scatter. Only PETSc is used for communication (no mpi4py needed).

## Solvers

All solvers assemble "owner computes": a process forms the element matrices
of its local cells and keeps the rows of the dofs it owns, so assembly needs
no communication. Unknowns are numbered `[velocity | pressure]` (Stokes) or
`[velocity | pressure | temperature]` (coupled) contiguously per process, so
every PETSc solver and preconditioner applies unchanged: MUMPS, the Schur
complement with BoomerAMG, block Gauss-Seidel field splits, and geometric
multigrid. Multigrid prolongations are built on the distributed levels: each
process evaluates its coarse cells at the fine nodes it owns.

Sub-meshes such as the mantle wedge get their own global numbering
(`DistributedMesh.submesh(mask)`), so the segregated `picard-split` loop runs
distributed too: Stokes on the distributed wedge (with multigrid on the wedge
views of every level) and heat (`HeatProblem(mesh, dist=d)`) on the whole
mesh.

The coupled solver's iterative presets (`solver.coupled: block-iterative` or
`iterative`) precondition the velocity block with geometric multigrid when
the mesh has refinement levels (`mesh.refinements` for the subduction model,
`solver.velocity_preconditioner: gmg` for the boxes), with BoomerAMG
otherwise. `solver.device` puts the coupled solver on a GPU as well
(docs/gpu.md).

The pressure of a closed box is fixed at a location (`pin_pressure(point)`),
not at a vertex number, because vertex numbers depend on the partition.

## Output

With a distributed mesh no process gathers the solution. Each process writes
its own cells: `<name>_p0000.h5`, `<name>_p0001.h5`, ... (or
`<name>_<grid>_p0000.vtu`, ...), and process 0 writes the index that joins
them: `<name>.xdmf` (one spatial collection per grid) or `<name>_<grid>.pvtu`.
Open the index in ParaView or VisIt. Nodes on piece boundaries appear in both
neighbouring pieces. Diagnostics are global sums and are written once.

## Python API

```python
from deepearth.distributed import DistributedMesh
from deepearth.parallel import ParallelStokesProblem

d = DistributedMesh.from_tagged(tagged_mesh if rank == 0 else None, nref=3)
st = ParallelStokesProblem(d, hierarchy=d.levels)         # GMG on the levels
st.set_velocity_component_bc(d.tm.boundary_nodes('left'), 0, 0.0)
st.pin_pressure((0.0, 0.0))
u, p = st.solve(eta_q, f_q, solver='iterative', velocity_pc='gmg')
vrms2 = d.integrate((d.mesh.at_quad(u) ** 2).sum(-1))     # global integral
```

`d.mesh` is the local P2 or Q2 mesh (own and neighbour cells), `d.tm` its boundaries
and regions, `d.gnode`/`d.owned_node` the global numbers and ownership,
`d.integrate`, `d.sum_owned_nodes` and `d.evaluate` give global results.
`SteadyCoupledProblem(..., dist=d)` takes and returns local arrays.

## Timings (4-core cloud container, Dec 2026)

| problem | unknowns | 1 process | 2 | 4 |
|---|---|---|---|---|
| Wilson & van Keken 2023 case 2, 1 km, coupled Newton (24 its), block-direct | 51k T nodes | 27.1 s | 20.8 s | 13.9 s |
| isoviscous box 256x256, Schur + BoomerAMG | 592k | 14.4 s | 10.0 s | 5.5 s |
| same, Schur + geometric multigrid | 592k | 13.3 s | 9.8 s | 5.3 s |

Times are whole runs (mesh, assembly, solve). The 1-process box runs use the
replicated mesh, which is the `auto` choice there. Strong scaling on many
nodes, and comparisons at scale with CitcomCU and ASPECT, need a cluster
(planned: rented cores, ACCESS).

## Current limits

- 2D only (3D comes after all 2D tests).
- The coarse mesh is made on process 0, so it must fit there (in 2D it
  always does; refinement makes the fine mesh in parallel).
- The subduction model's slab is a rigid translation and is solved on every
  process (it is exact, so nothing is lost).

Every element, solver and nonlinear method runs on every layout: the test
suite runs each one on 1 and 3 processes and requires the same answer.
