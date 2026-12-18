"""Mesh generation with the gmsh Python API and conversion to deepearth.fem.P2Mesh.

gmsh is used only as a triangulator: geometry is defined by points/lines with
physical tags; after meshing we pull out vertices, triangles (with their
physical surface tag) and boundary edges (with their physical curve tag).
"""
import numpy as np
from .fem import P2Mesh


class TaggedMesh:
    """P2Mesh plus named boundary edge sets and region tags."""

    def __init__(self, mesh, regions, boundaries):
        self.mesh = mesh
        self.regions = regions          # name -> tag
        self.boundaries = boundaries    # name -> (nedges,2) vertex pairs

    def boundary_nodes(self, *names):
        """All P2 nodes (vertices + midnodes) on the named boundaries."""
        nodes = []
        for n in names:
            e = self.boundaries[n]
            nodes.append(e.ravel())
            nodes.append([self.mesh.midnode(a, b) for a, b in e])
        return np.unique(np.concatenate(nodes).astype(np.int64))

    def region_mask(self, *names):
        tags = [self.regions[n] for n in names]
        return np.isin(self.mesh.cell_tag, tags)


def from_gmsh(gmsh, region_names, boundary_names):
    """Convert the current gmsh model (already meshed, order 1).

    region_names: dict name -> physical surface tag
    boundary_names: dict name -> physical curve tag
    """
    tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = coords.reshape(-1, 3)[:, :2]
    tag2idx = {int(t): i for i, t in enumerate(tags)}
    # gmsh may number nodes non-contiguously; compact to vertices actually used
    tris, ctag = [], []
    nper = {2: 3, 3: 4}                      # gmsh 3-node triangle, 4-node quadrangle
    for name, ptag in region_names.items():
        for ent in gmsh.model.getEntitiesForPhysicalGroup(2, ptag):
            etypes, _, enodes = gmsh.model.mesh.getElements(2, ent)
            for et, en in zip(etypes, enodes):
                if et not in nper:
                    raise ValueError(f'gmsh element type {et}: expected first-order triangles or quads')
                t = np.array([tag2idx[int(n)] for n in en]).reshape(-1, nper[et])
                tris.append(t)
                ctag.append(np.full(len(t), ptag))
    if len({t.shape[1] for t in tris}) > 1:
        raise ValueError('mixed triangle/quadrilateral meshes are not supported')
    tris = np.vstack(tris)
    ctag = np.concatenate(ctag)
    used = np.unique(tris)
    remap = -np.ones(len(coords), np.int64)
    remap[used] = np.arange(len(used))
    cells = remap[tris]
    if cells.shape[1] == 4:
        from .quad import Q2Mesh
        X = coords[used][cells]                 # orient counter-clockwise
        area = np.sum(X[:, :, 0] * np.roll(X[:, :, 1], -1, 1) - np.roll(X[:, :, 0], -1, 1) * X[:, :, 1], 1)
        cells[area < 0] = cells[area < 0][:, ::-1]
        mesh = Q2Mesh(coords[used], cells, ctag)
    else:
        mesh = P2Mesh(coords[used], cells, ctag)
    bnd = {}
    for name, ptag in boundary_names.items():
        edges = []
        for ent in gmsh.model.getEntitiesForPhysicalGroup(1, ptag):
            etypes, _, enodes = gmsh.model.mesh.getElements(1, ent)
            for et, en in zip(etypes, enodes):
                assert et == 1
                edges.append(np.array([remap[tag2idx[int(n)]] for n in en]).reshape(-1, 2))
        bnd[name] = np.vstack(edges)
    return TaggedMesh(mesh, region_names, bnd)


def polygon_mesh(points, h, boundary_names=None):
    """Simple helper used in tests: mesh a single convex polygon with size h.

    points: list of (x,z); boundary edge i goes from point i to i+1.
    Returns a TaggedMesh with region 'domain' and boundaries 'b0', 'b1', ...
    """
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.add('poly')
    geo = gmsh.model.geo
    pts = [geo.addPoint(x, z, 0, h) for x, z in points]
    lines = [geo.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    loop = geo.addCurveLoop(lines)
    surf = geo.addPlaneSurface([loop])
    geo.synchronize()
    gmsh.model.addPhysicalGroup(2, [surf], 1)
    bn = {}
    for i, l in enumerate(lines):
        gmsh.model.addPhysicalGroup(1, [l], 10 + i)
        bn[f'b{i}'] = 10 + i
    gmsh.option.setNumber('Mesh.Algorithm', 6)
    gmsh.model.mesh.generate(2)
    tm = from_gmsh(gmsh, {'domain': 1}, bn)
    gmsh.finalize()
    return tm
