"""Distributed meshes: each MPI process stores only its part of the mesh.

The mesh is built (gmsh, or a structured generator) on process 0, usually at a
coarse resolution, turned into a PETSc DMPlex, partitioned and sent to the
processes (DMPlexDistribute, ParMETIS/PT-Scotch/simple partitioner), then
refined in parallel (DMPlex regular refinement), so the fine mesh never
exists on a single process.  Every level of the refinement is kept for
geometric multigrid.

On each level a process holds its own cells plus one layer of neighbouring
cells (the overlap).  That makes assembly "owner computes" with no
communication: the rows of the nodes a process owns only involve cells it
has.  Nodes (P2: vertices and edge midpoints) are owned by exactly one
process (the DMPlex point star forest decides) and get global numbers that
are contiguous per process.

    dm = DistributedMesh.from_tagged(tm, nref=2)      # tm: TaggedMesh on rank 0
    dm.mesh           local P2Mesh (own + overlap cells), local numbering
    dm.tm             TaggedMesh view: boundary_nodes(), region_mask() work locally
    dm.gnode, dm.gvert   global node / vertex number of every local node / vertex
    dm.owned_node     which local nodes this process owns
    dm.levels         [coarsest, ..., self] for multigrid (when nref > 0)

``layout`` turns node/vertex numbers into the unknown numbering of a
problem, e.g. Stokes [ux uz (per node) | p (per vertex)] contiguous per
process.  Only PETSc is needed (no mpi4py).
"""
import numpy as np
from petsc4py import PETSc

from .fem import P2Mesh
from .meshing import TaggedMesh
from .refine import _REGION, _bname, cell_cycles


# ---------------------------------------------------------------------------
# small collective helpers (PETSc only)

def ownership_ranges(n_owned, comm):
    """Exclusive prefix sums of ``n_owned`` over processes: array (size+1,)."""
    v = PETSc.Vec().createMPI((int(n_owned), PETSc.DECIDE), comm=comm)
    r = np.asarray(v.getOwnershipRanges(), np.int64)
    v.destroy()
    return r


def allreduce_sum(values, comm):
    """Sum of a small float array over all processes, returned on every process."""
    a = np.atleast_1d(np.asarray(values, float))
    k = len(a)
    if comm.getSize() == 1:
        return a.copy()
    v = PETSc.Vec().createMPI((k if comm.getRank() == 0 else 0, k), comm=comm)
    v.setValues(np.arange(k, dtype=PETSc.IntType), a, addv=PETSc.InsertMode.ADD_VALUES)
    v.assemble()
    sc, full = PETSc.Scatter.toAll(v)
    sc.scatter(v, full)
    out = full.getArray().copy()
    for o in (sc, full, v):
        o.destroy()
    return out


def allreduce_max(values, comm):
    a = np.atleast_1d(np.asarray(values, float))
    if comm.getSize() == 1:
        return a.copy()
    k, size = len(a), comm.getSize()
    v = PETSc.Vec().createMPI((k, k * size), comm=comm)
    v.setArray(a)
    sc, full = PETSc.Scatter.toAll(v)
    sc.scatter(v, full)
    out = full.getArray().reshape(size, k).max(axis=0)
    for o in (sc, full, v):
        o.destroy()
    return out


def bcast_json(obj, comm, root=0):
    """Send a small JSON-able object from ``root`` to every process."""
    import json
    if comm.getSize() == 1:
        return obj
    rank = comm.getRank()
    raw = np.frombuffer(json.dumps(obj).encode(), np.uint8) if rank == root else np.zeros(0, np.uint8)
    n = int(allreduce_sum([len(raw)], comm)[0])
    buf = np.zeros(n)
    if rank == root:
        buf[:] = raw
    data = np.rint(allreduce_sum(buf, comm)).astype(np.uint8)
    return json.loads(data.tobytes().decode())


# ---------------------------------------------------------------------------
def _plex_from_tagged(tm, comm, regions=None, boundary_names=None):
    """Serial-on-rank-0 DMPlex with region / boundary labels (empty elsewhere)."""
    rank = comm.getRank()
    # names and the cell type come from process 0
    names = bcast_json([dict(tm.regions), list(tm.boundaries), getattr(tm.mesh, 'npl', 3) == 4]
                       if rank == 0 else None, comm)
    regions = names[0] if regions is None else regions
    boundary_names = names[1] if boundary_names is None else boundary_names
    quads = names[2]
    if rank == 0:
        m = tm.mesh
        tri = np.ascontiguousarray(m.cells[:, :getattr(m, 'npl', 3)], dtype=PETSc.IntType)
        X = np.ascontiguousarray(m.x[:m.nv])
    else:
        tri = np.zeros((0, 4 if quads else 3), PETSc.IntType)
        X = np.zeros((0, 2))
    dm = PETSc.DMPlex().createFromCellList(2, tri, X, comm=comm)
    bnames = list(boundary_names)
    dm.createLabel(_REGION)
    for name in bnames:
        dm.createLabel(_bname(name))
    if rank == 0:
        vs, _ = dm.getDepthStratum(0)
        for c, t in enumerate(m.cell_tag):
            dm.setLabelValue(_REGION, c, int(t))
        for name, edges in tm.boundaries.items():
            for a, b in np.asarray(edges, np.int64):
                j = dm.getJoin([vs + int(a), vs + int(b)])
                if len(j) != 1:
                    raise ValueError(f'boundary {name!r}: ({a}, {b}) is not a mesh edge')
                dm.setLabelValue(_bname(name), int(j[0]), 1)
    return dm, dict(regions), bnames


def _global_ids(dm, num_dof, comm):
    """Global number of every local DMPlex point carrying a dof (per depth:
    num_dof; -1 for the others), indexed by point, and the ownership ranges.  Owned points (not leaves
    of the point star forest) are numbered in point order, contiguously per
    process; ghosts get their owner's number through one scatter."""
    pend = dm.getChart()[1]
    has = np.zeros(pend, bool)
    for depth, k in enumerate(num_dof):
        if k:
            has[slice(*dm.getDepthStratum(depth))] = True
    leaf = np.zeros(pend, bool)
    size, rank = comm.getSize(), comm.getRank()
    if size > 1:
        _, ilocal, iremote = dm.getPointSF().getGraph()
        ilocal = (np.arange(len(iremote)) if ilocal is None
                  else np.asarray(ilocal, np.int64))
        iremote = np.asarray(iremote, np.int64).reshape(-1, 2)
        leaf[ilocal] = True
    owned = has & ~leaf
    ranges = ownership_ranges(owned.sum(), comm)
    gid = np.full(pend, -1, np.int64)
    gid[owned] = ranges[rank] + np.arange(owned.sum())
    if size > 1:
        # a vector over every process's chart holds the owned numbers; each
        # process reads its leaves' roots (remote rank, remote point) from it
        cranges = ownership_ranges(pend, comm)
        v = PETSc.Vec().createMPI((pend, PETSc.DECIDE), comm=comm)
        v.setArray(gid.astype(PETSc.ScalarType))
        sel = has[ilocal]
        leaves, roots = ilocal[sel], iremote[sel]
        idx = (cranges[roots[:, 0]] + roots[:, 1]).astype(PETSc.IntType)
        w = PETSc.Vec().createSeq(len(idx), comm=PETSc.COMM_SELF)
        isx = PETSc.IS().createGeneral(idx, comm=PETSc.COMM_SELF)
        sct = PETSc.Scatter().create(v, isx, w, None)
        sct.scatter(v, w, addv=PETSc.InsertMode.INSERT_VALUES)
        gid[leaves] = np.rint(w.getArray()).astype(np.int64)
        for o in (sct, isx, w, v):
            o.destroy()
    if (gid[has] < 0).any():
        raise RuntimeError('a ghost point has no owner number')
    return gid, ranges


def _edge_set(mesh):
    if not hasattr(mesh, '_deepearth_edge_set'):
        mesh._deepearth_edge_set = {(int(a), int(b)) for a, b in np.sort(mesh.edges, axis=1)}
    return mesh._deepearth_edge_set


class OwnedRows:
    """The rows of a distributed linear system that this process owns.

    Every process numbers its local dofs (own and overlap) 0..n-1 and
    assembles all its local cells into a local CSR pattern
    (deepearth.assembly.CSRPattern); ``l2g`` gives the global number of each local
    dof.  This keeps the rows this process owns (complete, because every
    cell around an owned dof is local), in global order, with global
    columns, and moves vectors between local arrays and global PETSc Vecs.
    With l2g = arange(n) on one process it is the plain serial system."""

    def __init__(self, l2g, rstart, rend, N, pattern, comm):
        self.l2g, self.rstart, self.rend, self.N, self.comm = l2g, rstart, rend, N, comm
        self.size = comm.getSize()
        self.n = len(l2g)
        self.nloc = rend - rstart
        # identity only on one process: to_local must stay collective (a process whose local
        # numbering happens to match the global one still needs its overlap values)
        self.identity = self.size == 1 and bool(np.array_equal(l2g, np.arange(self.n)))
        idx = np.nonzero((l2g >= rstart) & (l2g < rend))[0]
        self.row_order = idx[np.argsort(l2g[idx], kind='stable')]
        if not np.array_equal(l2g[self.row_order], np.arange(rstart, rend)):
            raise RuntimeError('my rows are not all stored here')
        P = pattern
        st = P.indptr[self.row_order]
        cnt = P.indptr[self.row_order + 1] - st
        off = np.cumsum(cnt) - cnt
        sel = np.arange(cnt.sum()) - np.repeat(off, cnt) + np.repeat(st, cnt)
        cols = l2g[P.cols[sel]]
        o = np.lexsort((cols, np.repeat(np.arange(self.nloc), cnt)))
        self.sel = sel[o]
        self.sel_identity = bool(np.array_equal(self.sel, np.arange(len(self.sel))))
        self.csr = (np.concatenate([[0], np.cumsum(cnt)]).astype(PETSc.IntType), cols[o].astype(PETSc.IntType))
        self._sct = None

    def create_mat(self, data=None):
        I, J = self.csr
        V = np.zeros(len(J)) if data is None else data[self.sel]
        A = PETSc.Mat().createAIJ(size=((self.nloc, self.N), (self.nloc, self.N)),
                                  csr=(I, J, V.astype(PETSc.ScalarType)), comm=self.comm)
        A.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, True)
        A.assemble()
        return A

    def update_mat(self, A, data):
        from .linalg import CSRWriter
        I, J = self.csr
        ws = self.__dict__.setdefault('_writers', {})
        w = ws.get(A.handle)
        if w is None or w.M is not A:
            w = ws[A.handle] = CSRWriter(A, I, J)
        w.write(data if self.sel_identity else data[self.sel])

    def create_vec(self, local=None):
        v = PETSc.Vec().createMPI((self.nloc, self.N), comm=self.comm)
        if local is not None:
            v.setArray(np.asarray(local)[self.row_order])
        return v

    def to_local(self, X):
        """Values of a global vector at the local dofs."""
        if self.identity:
            return X.getArray(readonly=True).copy()
        if self._sct is None:
            self._w = PETSc.Vec().createSeq(self.n, comm=PETSc.COMM_SELF)
            isx = PETSc.IS().createGeneral(self.l2g.astype(PETSc.IntType), comm=PETSc.COMM_SELF)
            self._sct = PETSc.Scatter().create(X, isx, self._w, None)
            isx.destroy()
        self._sct.scatter(X, self._w, addv=PETSc.InsertMode.INSERT_VALUES)
        return self._w.getArray().copy()

    def norm(self, R):
        """Global 2-norm of a local array (my rows only)."""
        s = float(np.sum(np.asarray(R)[self.row_order] ** 2))
        if self.size > 1:
            s = allreduce_sum([s], self.comm)[0]
        return np.sqrt(s)

    def destroy(self):
        if self._sct is not None:
            self._sct.destroy()
            self._w.destroy()
            self._sct = None


class DistributedMesh:
    """The local part (own cells + one overlap layer) of a distributed P2
    (triangles) or Q2 (quadrilaterals) mesh."""

    def __init__(self, dm, regions, boundary_names, comm=None):
        """``dm``: a distributed, interpolated 2D DMPlex with the labels of
        deepearth.refine (overlap 0); one overlap layer is added here."""
        self.comm = comm or dm.getComm()
        self.rank, self.size = self.comm.getRank(), self.comm.getSize()
        if self.size > 1:
            dm.distributeOverlap(1)
        self.dm = dm
        vs, ve = dm.getDepthStratum(0)
        es, ee = dm.getDepthStratum(1)
        cs, ce = dm.getHeightStratum(0)
        nv, ned, nc = ve - vs, ee - es, ce - cs
        x = dm.getCoordinatesLocal().getArray().reshape(-1, 2).copy()
        ev = np.empty((ned, 2), np.int64)                   # edge -> its two vertices
        for e in range(es, ee):
            ev[e - es] = dm.getCone(e)
        ev -= vs
        tri = cell_cycles(dm, x)                            # CCW vertex cycle per cell
        nce = tri.shape[1]
        # region tag of every local cell
        tag = np.zeros(nc, int)
        for t in dm.getLabelIdIS(_REGION).getIndices():
            pts = dm.getStratumIS(_REGION, int(t)).getIndices()
            pts = pts[(pts >= cs) & (pts < ce)]
            tag[pts - cs] = t
        self.quads = nce == 4
        if self.quads:
            from .quad import Q2Mesh
            mesh = Q2Mesh(x, tri, tag)
        else:
            mesh = P2Mesh(x, tri, tag)
        # midnode k <-> DMPlex edge: match sorted vertex pairs
        key = lambda p: np.sort(p, axis=1) @ np.array([nv, 1], np.int64)
        order = np.argsort(key(ev))
        edge_of_mid = order[np.searchsorted(key(ev)[order], key(mesh.edges))]
        # boundaries (edges as local vertex pairs)
        bnd = {}
        for name in boundary_names:
            ln = _bname(name)
            if dm.getStratumSize(ln, 1):
                pts = dm.getStratumIS(ln, 1).getIndices()
                pts = pts[(pts >= es) & (pts < ee)]
            else:
                pts = np.zeros(0, np.int64)
            bnd[name] = ev[pts - es].reshape(-1, 2)
        self.mesh = mesh
        self.tm = TaggedMesh(mesh, dict(regions), bnd)
        self.regions, self.boundary_names = dict(regions), list(boundary_names)
        # global numbers: nodes (vertices then edges, point order) and vertices
        # (Q2: the cell centres are nodes too)
        nid, self.node_ranges = _global_ids(dm, [1, 1, 1 if self.quads else 0], self.comm)
        vid, self.vert_ranges = _global_ids(dm, [1, 0, 0], self.comm)
        self.gnode = np.empty(mesh.nn, np.int64)
        self.gnode[:nv] = nid[vs:ve]
        self.gnode[nv:nv + len(edge_of_mid)] = nid[es + edge_of_mid]
        if self.quads:
            self.gnode[nv + len(edge_of_mid):] = nid[cs:ce]
        self.gvert = vid[vs:ve]
        lo, hi = self.node_ranges[self.rank], self.node_ranges[self.rank + 1]
        self.owned_node = (self.gnode >= lo) & (self.gnode < hi)
        self.owner = np.searchsorted(self.node_ranges, self.gnode, side='right') - 1
        self.nn_global = int(self.node_ranges[-1])
        self.nv_global = int(self.vert_ranges[-1])
        # cells this process "owns" for integrals (each cell counted once):
        # non-overlap cells are roots of the point star forest
        ghost = np.zeros(dm.getChart()[1], bool)
        if self.size > 1:
            _, ilocal, _ = dm.getPointSF().getGraph()
            if ilocal is not None and len(ilocal):
                ghost[np.asarray(ilocal)] = True
        self.owned_cell = ~ghost[cs:ce]
        self.levels = None

    # ---- construction -------------------------------------------------------
    @classmethod
    def from_tagged(cls, tm, nref=0, comm=None, regions=None, boundary_names=None):
        """Distribute a TaggedMesh given on process 0 (``tm`` may be None on
        the others, then pass ``regions`` and ``boundary_names``), refine it
        ``nref`` times in parallel; returns the finest level, with
        ``.levels`` = all levels (coarsest first) when nref > 0."""
        comm = comm or PETSc.COMM_WORLD
        dm, regions, bnames = _plex_from_tagged(tm, comm, regions, boundary_names)
        if comm.getSize() > 1:
            dm.distribute(overlap=0)
        plexes = [dm]
        for _ in range(nref):                 # (refineHierarchy corrupts memory in petsc4py 3.19)
            plexes.append(plexes[-1].refine())
        levels = [cls(d, regions, bnames, comm) for d in plexes]
        fine = levels[-1]
        fine.levels = levels if nref > 0 else None
        return fine

    @classmethod
    def from_replicated(cls, tms, comm=None):
        """Partition a mesh that every process holds (``tms``: a TaggedMesh,
        or a list of nested levels [coarsest, ..., finest] for multigrid).

        Cells are split by recursive coordinate bisection (fine cells follow
        the part of the coarse cell around them, so levels nest); each
        process keeps its cells plus every cell around the nodes it owns, so
        every solver of a distributed mesh applies unchanged.  Returns the
        finest level, with ``.levels`` when several were given."""
        from .parallel import rcb_partition
        comm = comm or PETSc.COMM_WORLD
        tms = list(tms) if isinstance(tms, (list, tuple)) else [tms]
        size = comm.getSize()
        out, cpart = [], None
        for i, tm in enumerate(tms):
            m = tm.mesh
            npl = getattr(m, 'npl', 3)
            cen = m.x[m.cells[:, :npl]].mean(1)
            if i == 0:
                cpart = rcb_partition(cen, size)
            else:
                prev = tms[i - 1].mesh
                c = prev.locate(cen)[0]
                if np.any(c < 0):
                    raise ValueError('mesh levels are not nested')
                cpart = cpart[c]
            out.append(cls._from_partition(tm, cpart, comm))
        fine = out[-1]
        fine.levels = out if len(out) > 1 else None
        return fine

    @classmethod
    def _from_partition(cls, tm, cpart, comm):
        m = tm.mesh
        rank, size = comm.getRank(), comm.getSize()
        owner = np.full(m.nn, size, np.int64)
        np.minimum.at(owner, m.cells.ravel(), np.repeat(cpart, m.cells.shape[1]))
        node_ranges = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=size))])
        gnode = np.empty(m.nn, np.int64)
        gnode[np.argsort(owner, kind='stable')] = np.arange(m.nn)
        vowner = owner[:m.nv]
        vert_ranges = np.concatenate([[0], np.cumsum(np.bincount(vowner, minlength=size))])
        gvert = np.empty(m.nv, np.int64)
        gvert[np.argsort(vowner, kind='stable')] = np.arange(m.nv)
        keep = (cpart == rank) | (owner[m.cells] == rank).any(axis=1)
        local, nm = m.submesh(keep)
        self = cls.__new__(cls)
        self.comm, self.rank, self.size = comm, rank, size
        self.quads = getattr(m, 'npl', 3) == 4
        self.dm, self.levels = None, None
        self.mesh = local
        self.regions, self.boundary_names = dict(tm.regions), list(tm.boundaries)
        vmap = np.full(m.nv, -1, np.int64)
        vmap[nm[:local.nv]] = np.arange(local.nv)
        bnd = {}
        for name, e in tm.boundaries.items():
            le = vmap[np.asarray(e, np.int64).reshape(-1, 2)]
            le = le[(le >= 0).all(axis=1)]
            ok = np.array([(min(a, b), max(a, b)) in _edge_set(local) for a, b in le], bool)
            bnd[name] = le[ok] if len(le) else le
        self.tm = TaggedMesh(local, dict(tm.regions), bnd)
        self.gnode, self.gvert = gnode[nm], gvert[nm[:local.nv]]
        self.node_ranges, self.vert_ranges = node_ranges, vert_ranges
        self.owner = owner[nm]
        self.owned_node = self.owner == rank
        self.nn_global, self.nv_global = m.nn, m.nv
        self.owned_cell = cpart[keep] == rank
        return self

    # ---- numbering ----------------------------------------------------------
    def layout(self, node_comps=0, vert_comps=0, node_after=0):
        """Global numbers for a problem with ``node_comps`` unknowns per P2
        node (interleaved) followed by ``vert_comps`` per vertex, contiguous
        per process: [node unknowns | vertex unknowns] on each process.

        Returns (node_index (nn,), vert_index (nv,), rstart, nloc, n_global):
        node_index[i] is the first unknown of node i (component c at +c)."""
        N, V = self.node_ranges, self.vert_ranges
        r = self.owner
        rv = r[:self.mesh.nv]
        start = node_comps * N[:-1] + vert_comps * V[:-1]                  # per process
        node_index = start[r] + node_comps * (self.gnode - N[r])
        vert_index = (start[rv] + node_comps * (N[rv + 1] - N[rv])
                      + vert_comps * (self.gvert - V[rv]))
        nloc_all = node_comps * np.diff(N) + vert_comps * np.diff(V)
        return (node_index, vert_index, int(start[self.rank]), int(nloc_all[self.rank]),
                int(nloc_all.sum()))

    def subset_ids(self, member, kind='node'):
        """Global numbering of a subset of the nodes (or vertices), e.g. the
        nodes of a sub-mesh such as the mantle wedge.

        ``member`` (bool, local nodes or vertices) must be right on the nodes
        this process owns (it is: an owned node has all its cells here);
        ghosts get their number from the owner.  Returns (ids, ranges): ids
        is -1 for local items not in the subset (as seen locally)."""
        if kind == 'node':
            gid, rng = self.gnode, self.node_ranges
            owned = self.owned_node
        else:
            gid, rng = self.gvert, self.vert_ranges
            owned = self.owned_node[:self.mesh.nv]
        member = np.asarray(member, bool)
        own_in = member & owned
        ranges = ownership_ranges(own_in.sum(), self.comm)
        lo = int(rng[self.rank])
        vals = np.full(int(rng[self.rank + 1]) - lo, -1.0)
        order = np.nonzero(own_in)[0]
        order = order[np.argsort(gid[order], kind='stable')]        # number in global order
        vals[gid[order] - lo] = ranges[self.rank] + np.arange(len(order))
        v = PETSc.Vec().createMPI((len(vals), PETSc.DECIDE), comm=self.comm)
        v.setArray(vals)
        want = np.nonzero(member)[0]
        w = PETSc.Vec().createSeq(len(want), comm=PETSc.COMM_SELF)
        isx = PETSc.IS().createGeneral(gid[want].astype(PETSc.IntType), comm=PETSc.COMM_SELF)
        sct = PETSc.Scatter().create(v, isx, w, None)
        sct.scatter(v, w, addv=PETSc.InsertMode.INSERT_VALUES)
        ids = np.full(len(member), -1, np.int64)
        ids[want] = np.rint(w.getArray()).astype(np.int64)
        for o in (sct, isx, w, v):
            o.destroy()
        if (ids[want] < 0).any():
            raise RuntimeError('subset_ids: a local subset item is not in the subset on its owner')
        return ids, ranges

    def submesh(self, mask):
        """Distributed view of the cells with ``mask`` (local cells), e.g. the
        mantle wedge: (sub, node_map) where ``sub`` is a DistributedMesh whose
        mesh is the local sub-mesh (``mesh.submesh``), with its own global
        numbering, so solvers and multigrid run on it like on any
        distributed mesh; node_map[i_sub] = parent local node."""
        m, nm = self.mesh.submesh(mask)
        sub = DistributedMesh.__new__(DistributedMesh)
        sub.comm, sub.rank, sub.size, sub.quads = self.comm, self.rank, self.size, self.quads
        sub.dm, sub.levels = None, None
        sub.mesh = m
        sub.regions, sub.boundary_names = dict(self.regions), []
        sub.tm = TaggedMesh(m, dict(self.regions), {})
        in_n = np.zeros(self.mesh.nn, bool)
        in_n[nm] = True
        gn, sub.node_ranges = self.subset_ids(in_n, 'node')
        in_v = np.zeros(self.mesh.nv, bool)
        in_v[nm[:m.nv]] = True
        gv, sub.vert_ranges = self.subset_ids(in_v, 'vertex')
        sub.gnode, sub.gvert = gn[nm], gv[nm[:m.nv]]
        sub.owned_node = self.owned_node[nm]
        sub.owner = self.owner[nm]
        sub.nn_global, sub.nv_global = int(sub.node_ranges[-1]), int(sub.vert_ranges[-1])
        sub.owned_cell = self.owned_cell[np.asarray(mask, bool)]
        return sub, nm

    # ---- reductions -----------------------------------------------------------
    def integrate(self, f_q, mask=None):
        """Integral over the whole (global) domain of a quadrature field."""
        own = self.owned_cell if mask is None else (self.owned_cell & mask)
        return float(allreduce_sum([self.mesh.integrate(f_q, own)], self.comm)[0])

    def sum_owned_nodes(self, values):
        """Sum over all nodes of the global mesh (each node counted once)."""
        v = np.asarray(values)[self.owned_node]
        return allreduce_sum(v.sum(axis=0), self.comm)

    def evaluate(self, u, pts):
        """Values of a local P2 field at points (collective): each point is
        evaluated in a cell this process owns and summed over processes."""
        from .fem import p2_basis
        m = self.mesh
        pts = np.atleast_2d(np.asarray(pts, float))
        u = np.asarray(u, float)
        shape = u.shape[1:]
        val = np.zeros((len(pts),) + shape)
        cnt = np.zeros(len(pts))
        own = np.nonzero(self.owned_cell)[0]
        if self.quads:                     # search my own cells only
            from .quad import q2_basis
            c, ss, tt = m.locate(pts, cells=own)
            for i in range(len(pts)):
                if c[i] >= 0 and self.owned_cell[c[i]]:
                    N, _ = q2_basis(ss[i:i + 1], tt[i:i + 1])
                    val[i] = np.einsum('a,a...->...', N[0], u[m.cells[c[i]]])
                    cnt[i] = 1.0
            own = own[:0]
        X0 = m.x[m.cells[own, 0]]
        for i, x in enumerate(pts if not self.quads else []):
            ref = np.einsum('eij,ej->ei', m.invJ[own], x - X0)
            tol = 1e-10
            inside = np.nonzero((ref[:, 0] >= -tol) & (ref[:, 1] >= -tol) & (ref.sum(1) <= 1 + tol))[0]
            if len(inside):
                k = inside[0]
                N, _ = p2_basis(ref[k:k + 1, 0], ref[k:k + 1, 1])
                val[i] = np.einsum('a,a...->...', N[0], u[m.cells[own[k]]])
                cnt[i] = 1.0
        tot = allreduce_sum(np.concatenate([val.ravel(), cnt]), self.comm)
        k = val.size
        cnt = tot[k:]
        if np.any(cnt == 0):
            raise ValueError('point outside mesh')
        return (tot[:k].reshape(val.shape).T / cnt).T

    def global_vertex_local_index(self, g):
        """Local index of global vertex ``g`` here, or -1 if not present."""
        i = np.nonzero(self.gvert == g)[0]
        return int(i[0]) if len(i) else -1
