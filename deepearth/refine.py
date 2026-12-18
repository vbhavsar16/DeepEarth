"""Nested mesh hierarchies for geometric multigrid on *unstructured* meshes,
built by PETSc DMPlex regular refinement.

A coarse gmsh mesh (a TaggedMesh) is turned into a DMPlex with labels for its
regions and named boundaries; DMPlex refines it uniformly (every triangle into
four), carrying the labels to every level; each level comes back as a
TaggedMesh, so models, boundary conditions and the multigrid prolongations
(deepearth.gmg) work unchanged.  The finest level is the mesh the model runs on.

    levels = refine_hierarchy(coarse_tagged_mesh, nref=3)
    st = ParallelStokesProblem(levels[-1].mesh, hierarchy=[l.mesh for l in levels])

Uniform refinement keeps the coarse mesh's grading (local refinement near a
subduction corner survives) and puts new boundary vertices on the coarse
boundary edges.  Piecewise-linear geometry (polygonal slabs, boxes) is
therefore reproduced exactly; for curved boundaries pass ``project``, a
function (boundary_name, points) -> points that moves new boundary vertices
onto the true curve (the levels then are not exactly nested, which the
prolongation in deepearth.gmg tolerates).
"""
import numpy as np
from petsc4py import PETSc

from .fem import P2Mesh
from .meshing import TaggedMesh

_REGION = 'deepearth_region'


def _bname(name):
    return 'deepearth_bnd_' + name


def cell_cycles(dm, x):
    """Vertex indices (from 0) of every cell of an interpolated 2D DMPlex, in
    counter-clockwise cyclic order (triangles or quadrilaterals): v_k is the
    vertex that edge k of the cell cone shares with edge k+1."""
    vs, _ = dm.getDepthStratum(0)
    es, ee = dm.getDepthStratum(1)
    cs, ce = dm.getHeightStratum(0)
    nc = ce - cs
    ev = np.empty((ee - es, 2), np.int64)
    for e in range(es, ee):
        ev[e - es] = dm.getCone(e)
    ev -= vs
    nce = len(dm.getCone(cs)) if nc else 3
    cedge = np.empty((nc, nce), np.int64)
    for c in range(cs, ce):
        cedge[c - cs] = dm.getCone(c)
    cedge -= es
    cyc = np.empty((nc, nce), np.int64)
    for k in range(nce):
        e0, e1 = ev[cedge[:, k]], ev[cedge[:, (k + 1) % nce]]
        shared = np.where((e0[:, 0] == e1[:, 0]) | (e0[:, 0] == e1[:, 1]), e0[:, 0], e0[:, 1])
        cyc[:, (k + 1) % nce] = shared
    X = x[cyc]
    area = np.sum(X[:, :, 0] * np.roll(X[:, :, 1], -1, 1) - np.roll(X[:, :, 0], -1, 1) * X[:, :, 1], 1)
    cyc[area < 0] = cyc[area < 0][:, ::-1]
    return cyc


def to_plex(tm, comm=None):
    """DMPlex (interpolated, serial) of a TaggedMesh's linear cells (triangles
    of a P2 mesh or quadrilaterals of a Q2 mesh), with a region label on cells
    and one label per named boundary on edges."""
    m = tm.mesh
    npl = getattr(m, 'npl', 3)
    tri = np.ascontiguousarray(m.cells[:, :npl], dtype=PETSc.IntType)
    dm = PETSc.DMPlex().createFromCellList(2, tri, np.ascontiguousarray(m.x[:m.nv]),
                                           comm=comm or PETSc.COMM_SELF)
    vs, _ = dm.getDepthStratum(0)
    dm.createLabel(_REGION)
    for c, t in enumerate(m.cell_tag):
        dm.setLabelValue(_REGION, c, int(t))
    for name, edges in tm.boundaries.items():
        dm.createLabel(_bname(name))
        for a, b in np.asarray(edges, np.int64):
            j = dm.getJoin([vs + int(a), vs + int(b)])
            if len(j) != 1:
                raise ValueError(f'boundary {name!r}: ({a}, {b}) is not a mesh edge')
            dm.setLabelValue(_bname(name), int(j[0]), 1)
    return dm


def from_plex(dm, regions, boundary_names, project=None):
    """TaggedMesh of a (refined) DMPlex made by to_plex."""
    vs, ve = dm.getDepthStratum(0)
    es, ee = dm.getDepthStratum(1)
    cs, ce = dm.getHeightStratum(0)
    x = dm.getCoordinatesLocal().getArray().reshape(-1, 2).copy()
    tri = cell_cycles(dm, x)
    tag = np.zeros(ce - cs, int)
    for t in dm.getLabelIdIS(_REGION).getIndices():
        pts = dm.getStratumIS(_REGION, int(t)).getIndices()
        pts = pts[(pts >= cs) & (pts < ce)]
        tag[pts - cs] = t
    bnd = {}
    for name in boundary_names:
        ln = _bname(name)
        pts = dm.getStratumIS(ln, 1).getIndices() if dm.getStratumSize(ln, 1) else np.zeros(0, int)
        edges = [dm.getCone(int(p)) - vs for p in pts if es <= p < ee]
        bnd[name] = np.array(edges, np.int64).reshape(-1, 2)
        if project is not None and len(bnd[name]):
            nodes = np.unique(bnd[name])
            x[nodes] = project(name, x[nodes])
    if tri.shape[1] == 4:
        from .quad import Q2Mesh
        return TaggedMesh(Q2Mesh(x, tri, tag), dict(regions), bnd)
    return TaggedMesh(P2Mesh(x, tri, tag), dict(regions), bnd)


def refine_hierarchy(tm, nref, project=None):
    """[coarse, refined once, ..., refined nref times] as TaggedMeshes."""
    dm = to_plex(tm)
    levels = [dm] + (list(dm.refineHierarchy(nref)) if nref > 0 else [])
    out = [from_plex(d, tm.regions, list(tm.boundaries), project) for d in levels]
    out[0] = tm
    for d in levels:
        d.destroy()
    return out
