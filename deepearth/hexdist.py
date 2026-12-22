"""Distributed 3D boxes: a block partition of a rectilinear HexMesh over MPI
processes.

The nx x ny x nz cells are split into px x py x pz blocks of nearly equal
size (the process grid with the smallest interface area).  A process stores
its block plus one layer of overlap cells, so the rows of the nodes it owns
are complete and assembly needs no communication ("owner computes", as for
the 2D distributed meshes in deepearth.distributed, whose OwnedRows class
does the bookkeeping here too).

Ownership, per direction: block k (cells [c_k, c_k+1)) owns the Q2 node
indices [2 c_k, 2 c_k+1) and the vertices [c_k, c_k+1); the last block also
owns the end node and vertex.  Global numbers are contiguous per process
(rank-major), within a process lexicographic (x fastest):

    scalar node numbers   (temperature):      node_off[r] + local
    velocity numbers      (velocity block):   3 (node_off[r] + local) + component
    Stokes numbers        [3 x owned nodes | owned vertices] from dof_off[r]
    vertex numbers        (pressure block):   vert_off[r] + local

On one process every numbering is the serial one.  Coarser multigrid levels
reuse the fine split halved (c_k // 2^l), so a process may own nothing on a
coarse level; only the prolongations are needed there (the coarse operators
are Galerkin products), no meshes.
"""
import numpy as np
from petsc4py import PETSc

from . import hex as hx


def allreduce_max(x, comm):
    """Largest value of a float over all processes (PETSc only, no mpi4py)."""
    if comm.getSize() == 1:
        return float(x)
    v = PETSc.Vec().createMPI((1, comm.getSize()), comm=comm)
    v.setValue(comm.getRank(), float(x))
    v.assemble()
    out = v.max()[1]
    v.destroy()
    return float(out)


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def process_grid(size, n):
    """(px, py, pz), px py pz = size, p_d <= n_d, with the smallest interface area."""
    best = None
    for px in _divisors(size):
        for py in _divisors(size // px):
            p = (px, py, size // (px * py))
            if any(p[d] > n[d] for d in range(3)):
                continue
            area = sum((p[d] - 1) * n[(d + 1) % 3] * n[(d + 2) % 3] for d in range(3))
            if best is None or area < best[0]:
                best = (area, p)
    if best is None:
        raise ValueError(f'{size} processes cannot share {n[0]} x {n[1]} x {n[2]} cells '
                         '(each needs at least one cell in every direction)')
    return best[1]


def split(n, p):
    """Cell boundaries of p nearly equal blocks of n cells."""
    return np.array([(k * n) // p for k in range(p + 1)], np.int64)


class _Axis:
    """Ownership along one direction: node / vertex index -> block, local index."""

    def __init__(self, cs, n):
        self.cs, self.n, self.p = cs, n, len(cs) - 1
        self.nstart = 2 * cs[:-1]
        self.ncount = 2 * np.diff(cs)
        self.ncount[-1] += 1
        self.vstart = cs[:-1].copy()
        self.vcount = np.diff(cs)
        self.vcount[-1] += 1

    def node_block(self, I):
        return np.searchsorted(self.nstart, I, side='right') - 1

    def vert_block(self, i):
        return np.searchsorted(self.vstart, i, side='right') - 1


class BoxLayout:
    """Ownership and global numbers of one level of a distributed box.

    ``g``: the three global vertex coordinate arrays of this level; ``cs``:
    the three cell-boundary arrays (one block per process along each
    direction); ``pgrid``: (px, py, pz)."""

    def __init__(self, g, cs, pgrid, comm):
        self.g = [np.asarray(a, float) for a in g]
        self.n = tuple(len(a) - 1 for a in self.g)
        self.pgrid, self.comm = tuple(pgrid), comm
        self.rank, self.size = comm.getRank(), comm.getSize()
        px, py, pz = self.pgrid
        if px * py * pz != self.size:
            raise ValueError(f'process grid {pgrid} does not match {self.size} processes')
        self.ax = [_Axis(np.asarray(c, np.int64), m) for c, m in zip(cs, self.n)]
        r = np.arange(self.size)
        self.block_of_rank = np.stack([r % px, (r // px) % py, r // (px * py)], 1)
        b = self.block_of_rank
        nodes = np.prod([self.ax[d].ncount[b[:, d]] for d in range(3)], axis=0)
        verts = np.prod([self.ax[d].vcount[b[:, d]] for d in range(3)], axis=0)
        self.node_count, self.vert_count = nodes, verts
        self.node_off = np.concatenate([[0], np.cumsum(nodes)])
        self.vert_off = np.concatenate([[0], np.cumsum(verts)])
        self.dof_off = 3 * self.node_off + self.vert_off
        self.block = tuple(int(v) for v in b[self.rank])
        self.N = tuple(2 * m + 1 for m in self.n)
        self.nn, self.nv = int(self.node_off[-1]), int(self.vert_off[-1])

    # ---- global numbers -----------------------------------------------------------
    def _rank(self, bx, by, bz):
        px, py, _ = self.pgrid
        return bx + px * (by + py * bz)

    def node_numbers(self, I, J, K):
        """(scalar node number, owner rank) of Q2 node indices (I, J, K)."""
        bs = [self.ax[d].node_block(a) for d, a in enumerate((I, J, K))]
        loc = [a - self.ax[d].nstart[bs[d]] for d, a in enumerate((I, J, K))]
        lx, ly = self.ax[0].ncount[bs[0]], self.ax[1].ncount[bs[1]]
        r = self._rank(*bs)
        return self.node_off[r] + loc[0] + lx * (loc[1] + ly * loc[2]), r

    def vertex_numbers(self, i, j, k):
        bs = [self.ax[d].vert_block(a) for d, a in enumerate((i, j, k))]
        loc = [a - self.ax[d].vstart[bs[d]] for d, a in enumerate((i, j, k))]
        lx, ly = self.ax[0].vcount[bs[0]], self.ax[1].vcount[bs[1]]
        r = self._rank(*bs)
        return self.vert_off[r] + loc[0] + lx * (loc[1] + ly * loc[2]), r

    def stokes_numbers_of_nodes(self, gid, r):
        """Stokes numbers of the x components of nodes (scalar number, owner)."""
        return self.dof_off[r] + 3 * (gid - self.node_off[r])

    def stokes_numbers_of_vertices(self, vid, r):
        return self.dof_off[r] + 3 * self.node_count[r] + (vid - self.vert_off[r])

    # ---- this process's part --------------------------------------------------
    def local_mesh(self):
        """This process's cells plus one overlap layer, as a HexMesh with
        ``own_cell`` (cells of the block), ``on_boundary`` (the box faces it
        touches), node / vertex numbers (``gnode``, ``gvert`` and their owners)
        and ``layout``."""
        lo, hi = [], []
        for d in range(3):
            cs, b = self.ax[d].cs, self.block[d]
            lo.append(max(int(cs[b]) - 1, 0))
            hi.append(min(int(cs[b + 1]) + 1, self.n[d]))
        m = hx.HexMesh(*(self.g[d][lo[d]:hi[d] + 1] for d in range(3)))
        m.offset = tuple(lo)
        own = []
        for d in range(3):
            cs, b = self.ax[d].cs, self.block[d]
            c = np.arange(lo[d], hi[d])
            own.append((c >= cs[b]) & (c < cs[b + 1]))
        ci, cj, ck = np.meshgrid(*own, indexing='ij')
        m.own_cell = (ci & cj & ck).ravel(order='F')
        m.on_boundary = {f'{"xyz"[d]}{s}' for d in range(3) for s in '01'
                         if (s == '0' and lo[d] == 0) or (s == '1' and hi[d] == self.n[d])}
        I, J, K = (a + 2 * o for a, o in zip(np.unravel_index(np.arange(m.nn), m.N, order='F'), lo))
        m.gnode, m.node_owner = self.node_numbers(I, J, K)
        i, j, k = (a + o for a, o in zip(np.unravel_index(np.arange(m.nv), tuple(c + 1 for c in m.n), order='F'),
                                          lo))
        m.gvert, m.vert_owner = self.vertex_numbers(i, j, k)
        m.owned_node = m.node_owner == self.rank
        m.owned_vert = m.vert_owner == self.rank
        m.layout = self
        return m

    def owned_node_box(self, rank=None):
        """Q2 node index ranges [(I0, I1), (J0, J1), (K0, K1)] owned by ``rank``."""
        b = self.block_of_rank[self.rank if rank is None else rank]
        return [(int(self.ax[d].nstart[b[d]]), int(self.ax[d].nstart[b[d]] + self.ax[d].ncount[b[d]]))
                for d in range(3)]

    def coarsen(self):
        """The layout of the next coarser level (every direction halved)."""
        return BoxLayout([a[::2] for a in self.g], [ax.cs // 2 for ax in self.ax], self.pgrid, self.comm)


def distribute(n, lengths=(1.0, 1.0, 1.0), comm=None, coarsest=2, pgrid=None):
    """Distributed uniform box with n = (nx, ny, nz) cells: the multigrid
    hierarchy of layouts [coarsest, ..., fine] and this process's fine HexMesh."""
    comm = comm or PETSc.COMM_WORLD
    n = tuple(int(v) for v in n)
    pgrid = pgrid or process_grid(comm.getSize(), n)
    g = [np.linspace(0.0, L, m + 1) for m, L in zip(n, lengths)]
    fine = BoxLayout(g, [split(m, p) for m, p in zip(n, pgrid)], pgrid, comm)
    levels = [fine]
    while all(m % 2 == 0 and m // 2 >= coarsest for m in levels[-1].n):
        levels.append(levels[-1].coarsen())
    return list(reversed(levels)), fine.local_mesh()


def serial_layout(mesh):
    """The one-process layout of a whole HexMesh."""
    return BoxLayout(mesh.g, [np.array([0, m], np.int64) for m in mesh.n], (1, 1, 1), PETSc.COMM_SELF)


def prolongation(fine, coarse, ncomp=3):
    """Interpolation (rows: this process's fine velocity numbers; columns:
    coarse velocity numbers) between nested layouts, as a PETSc AIJ matrix."""
    import scipy.sparse as sps
    (I0, I1), (J0, J1), (K0, K1) = fine.owned_node_box()
    P1 = [hx.prolongation_1d(hx.refine_coords(f), hx.refine_coords(c)).tocsr()
          for f, c in zip(fine.g, coarse.g)]
    Px, Py, Pz = P1[0][I0:I1], P1[1][J0:J1], P1[2][K0:K1]
    S = sps.kron(Pz, sps.kron(Py, Px, format='csr'), format='coo')   # local fine rows, natural coarse columns
    Ncx, Ncy, _ = coarse.N
    ci, cj, ck = S.col % Ncx, (S.col // Ncx) % Ncy, S.col // (Ncx * Ncy)
    cg, _ = coarse.node_numbers(ci, cj, ck)
    nf = int(fine.node_count[fine.rank])
    nc = int(coarse.node_count[coarse.rank])
    rows = (ncomp * S.row[:, None] + np.arange(ncomp)[None]).ravel()
    cols = (ncomp * cg[:, None] + np.arange(ncomp)[None]).ravel()
    vals = np.repeat(S.data, ncomp)
    T = sps.csr_matrix((vals, (rows, cols)), shape=(ncomp * nf, ncomp * coarse.nn))
    T.sort_indices()
    comm = fine.comm
    P = PETSc.Mat().createAIJ(size=((ncomp * nf, ncomp * fine.nn), (ncomp * nc, ncomp * coarse.nn)),
                              csr=(T.indptr.astype(PETSc.IntType), T.indices.astype(PETSc.IntType),
                                   T.data.astype(PETSc.ScalarType)), comm=comm)
    P.assemble()
    return P


def prolongations(layouts):
    return [prolongation(f, c) for c, f in zip(layouts[:-1], layouts[1:])]
