"""Q2-Q1 (Taylor-Hood) hexahedra on rectilinear 3D boxes.

A ``HexMesh`` is the tensor product of three 1D vertex coordinate arrays
(any spacing), so every cell is an axis-aligned brick and its Jacobian is
the constant diagonal matrix diag(h)/2.  That keeps the geometry per cell to
three numbers (no per-quadrature-point gradient arrays, which would not fit
in memory for 3D Q2 meshes) and gives exactly nested meshes for geometric
multigrid, whose prolongations are Kronecker products of 1D ones.

Numbering
---------
- velocity nodes: the full tensor grid of vertices and midpoints,
  (2 nx + 1) x (2 ny + 1) x (2 nz + 1), lexicographic with x fastest;
- pressure: the vertices, (nx + 1) x (ny + 1) x (nz + 1), x fastest;
- local nodes of a cell: a = i + 3 j + 9 k (i, j, k = 0, 1, 2 along x, y, z);
  local vertices: i' + 2 j' + 4 k' (i', j', k' = 0, 1);
- quadrature: 3 x 3 x 3 Gauss points, q = qi + 3 qj + 9 qk.
"""
import numpy as np

_GP = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
_GW = np.array([5.0, 8.0, 5.0]) / 9.0


def _l2(s):
    """1D quadratic Lagrange basis on nodes -1, 0, 1 and its derivative."""
    s = np.asarray(s, float)
    N = np.stack([0.5 * s * (s - 1), 1 - s * s, 0.5 * s * (s + 1)], -1)
    dN = np.stack([s - 0.5, -2 * s, s + 0.5], -1)
    return N, dN


def _l1(s):
    s = np.asarray(s, float)
    return np.stack([0.5 * (1 - s), 0.5 * (1 + s)], -1)


def _tensor_tables():
    N1, dN1 = _l2(_GP)                     # (3 points, 3 nodes)
    L1 = _l1(_GP)
    nq = 27
    NQ = np.empty((nq, 27))
    DNQ = np.empty((nq, 27, 3))
    LQ = np.empty((nq, 8))
    W = np.empty(nq)
    for qk in range(3):
        for qj in range(3):
            for qi in range(3):
                q = qi + 3 * qj + 9 * qk
                W[q] = _GW[qi] * _GW[qj] * _GW[qk]
                for k in range(3):
                    for j in range(3):
                        for i in range(3):
                            a = i + 3 * j + 9 * k
                            NQ[q, a] = N1[qi, i] * N1[qj, j] * N1[qk, k]
                            DNQ[q, a] = (dN1[qi, i] * N1[qj, j] * N1[qk, k],
                                         N1[qi, i] * dN1[qj, j] * N1[qk, k],
                                         N1[qi, i] * N1[qj, j] * dN1[qk, k])
                for k in range(2):
                    for j in range(2):
                        for i in range(2):
                            LQ[q, i + 2 * j + 4 * k] = L1[qi, i] * L1[qj, j] * L1[qk, k]
    return NQ, DNQ, LQ, W


NQ, DNQ, LQ, WQ = _tensor_tables()        # reference basis (on [-1, 1]^3) at the quadrature points


def refine_coords(g):
    """Vertices and cell midpoints of a 1D vertex array (the Q2 node coordinates)."""
    g = np.asarray(g, float)
    c = np.empty(2 * len(g) - 1)
    c[0::2], c[1::2] = g, 0.5 * (g[:-1] + g[1:])
    return c


class HexMesh:
    """Q2-Q1 mesh of the box gx x gy x gz (1D vertex coordinates, increasing)."""
    npl = 8
    dim = 3

    def __init__(self, gx, gy, gz):
        self.g = [np.asarray(a, float) for a in (gx, gy, gz)]
        self.n = tuple(len(a) - 1 for a in self.g)                  # cells per direction
        nx, ny, nz = self.n
        self.c = [refine_coords(a) for a in self.g]                 # node coordinates per direction
        Nx, Ny, Nz = (2 * m + 1 for m in self.n)
        self.N = (Nx, Ny, Nz)
        X, Y, Z = np.meshgrid(*self.c, indexing='ij')
        self.x = np.column_stack([X.ravel(order='F'), Y.ravel(order='F'), Z.ravel(order='F')])
        self.nv = (nx + 1) * (ny + 1) * (nz + 1)
        ci, cj, ck = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
        ci, cj, ck = (a.ravel(order='F') for a in (ci, cj, ck))     # cell e = ci + nx (cj + ny ck)
        li, lj, lk = np.meshgrid(np.arange(3), np.arange(3), np.arange(3), indexing='ij')
        li, lj, lk = (a.ravel(order='F') for a in (li, lj, lk))     # local a = i + 3 j + 9 k
        I = 2 * ci[:, None] + li[None]
        J = 2 * cj[:, None] + lj[None]
        K = 2 * ck[:, None] + lk[None]
        self.cells = I + Nx * (J + Ny * K)
        vi, vj, vk = (a[[0, 2, 6, 8, 18, 20, 24, 26]] for a in (li, lj, lk))
        self.pcells = ((ci[:, None] + vi[None] // 2) + (nx + 1) * ((cj[:, None] + vj[None] // 2)
                                                                  + (ny + 1) * (ck[:, None] + vk[None] // 2)))
        hx, hy, hz = (np.diff(a) for a in self.g)
        self.h = np.column_stack([hx[ci], hy[cj], hz[ck]])          # cell sizes (ne, 3)
        self.det = self.h.prod(1) / 8.0
        self.wdet = self.det[:, None] * WQ[None]
        self.Nv, self.Np = NQ, LQ
        self.on_boundary = {'x0', 'x1', 'y0', 'y1', 'z0', 'z1'}   # box faces this mesh touches (deepearth.hexdist)

    @property
    def nn(self):
        return len(self.x)

    @property
    def ne(self):
        return len(self.cells)

    def vertex_coords(self):
        X, Y, Z = np.meshgrid(*self.g, indexing='ij')
        return np.column_stack([X.ravel(order='F'), Y.ravel(order='F'), Z.ravel(order='F')])

    def node_of_vertex(self):
        """Velocity-node number of every pressure vertex."""
        nx, ny, nz = self.n
        i, j, k = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing='ij')
        i, j, k = (a.ravel(order='F') for a in (i, j, k))
        Nx, Ny, _ = self.N
        return 2 * i + Nx * (2 * j + Ny * 2 * k)

    @property
    def xq(self):
        """Quadrature points (ne, 27, 3)."""
        x0 = np.column_stack([self.x[self.cells[:, 0], d] for d in range(3)])
        s = np.stack(np.meshgrid(_GP, _GP, _GP, indexing='ij'), -1).transpose(2, 1, 0, 3).reshape(27, 3)
        return x0[:, None, :] + 0.5 * (s[None] + 1.0) * self.h[:, None, :]

    def boundary_nodes(self, face):
        """Velocity nodes on a face of the box: 'x0', 'x1', 'y0', 'y1', 'z0', 'z1'
        (none when this process's part of a distributed box does not touch it)."""
        if face not in self.on_boundary:
            return np.zeros(0, np.int64)
        d = 'xyz'.index(face[0])
        idx = np.unravel_index(np.arange(self.nn), self.N, order='F')[d]
        return np.nonzero(idx == (0 if face[1] == '0' else self.N[d] - 1))[0]

    def vis_mesh(self):
        """The mesh for output: every Q2 cell split into 8 linear hexahedra over
        its 27 nodes (VTK/XDMF corner order), so ParaView shows all node values.
        Cell data must be repeated 8 times per cell (np.repeat(v, 8))."""
        corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
        sub = []
        for k in range(2):
            for j in range(2):
                for i in range(2):
                    sub.append([(i + di) + 3 * (j + dj) + 9 * (k + dk) for di, dj, dk in corners])
        cells = self.cells[:, np.array(sub)].reshape(-1, 8)

        class _Vis:
            pass
        v = _Vis()
        v.x, v.cells, v.nn = self.x, cells, self.nn
        return v

    def vertex_to_nodes(self, pv):
        """Trilinear (Q1) field on the vertices -> its values at every Q2 node
        (the midside nodes sit at the cell midpoints, so it is an average)."""
        nx, ny, nz = self.n
        P = np.zeros(self.N[::-1])                                  # (Nz, Ny, Nx): x fastest
        P[::2, ::2, ::2] = np.asarray(pv, float).reshape(nz + 1, ny + 1, nx + 1)
        P[:, :, 1::2] = 0.5 * (P[:, :, :-1:2] + P[:, :, 2::2])
        P[:, 1::2, :] = 0.5 * (P[:, :-1:2, :] + P[:, 2::2, :])
        P[1::2, :, :] = 0.5 * (P[:-1:2, :, :] + P[2::2, :, :])
        return P.ravel()

    def at_quad(self, u):
        return np.einsum('qa,ea...->eq...', NQ, u[self.cells])

    def grad_at_quad(self, u):
        return np.einsum('qak,ea->eqk', DNQ, u[self.cells]) * (2.0 / self.h)[:, None, :]

    def integrate(self, f_q):
        return float(np.sum(self.wdet * f_q))


def prolongation_1d(cf, cc):
    """Interpolation from the 1D Q2 node coordinates cc (coarse) to cf (fine):
    each fine node takes the coarse quadratic of the coarse cell around it."""
    import scipy.sparse as sps
    gc = cc[0::2]
    e = np.clip(np.searchsorted(gc, cf, side='right') - 1, 0, len(gc) - 2)
    s = 2.0 * (cf - 0.5 * (gc[e] + gc[e + 1])) / (gc[e + 1] - gc[e])
    N, _ = _l2(s)
    rows = np.repeat(np.arange(len(cf)), 3)
    cols = (2 * e[:, None] + np.arange(3)[None]).ravel()
    P = sps.csr_matrix((N.ravel(), (rows, cols)), shape=(len(cf), len(cc)))
    P.data[np.abs(P.data) < 1e-14] = 0.0
    P.eliminate_zeros()
    return P


def prolongation(fine, coarse, ncomp=3):
    """Velocity prolongation (interleaved components) between nested HexMeshes."""
    import scipy.sparse as sps
    Px, Py, Pz = (prolongation_1d(f, c) for f, c in zip(fine.c, coarse.c))
    P = sps.kron(Pz, sps.kron(Py, Px, format='csr'), format='csr')    # x fastest
    return sps.kron(P, sps.identity(ncomp, format='csr'), format='csr')


def box_mesh(n, lengths=(1.0, 1.0, 1.0)):
    """Uniform HexMesh with n = (nx, ny, nz) cells on [0, Lx] x [0, Ly] x [0, Lz]."""
    return HexMesh(*(np.linspace(0.0, L, m + 1) for m, L in zip(n, lengths)))


def hierarchy(n, lengths=(1.0, 1.0, 1.0), coarsest=2):
    """Uniform meshes [coarsest, ..., n] by halving every direction while all stay even and >= coarsest."""
    ns = [tuple(n)]
    while all(m % 2 == 0 and m // 2 >= coarsest for m in ns[-1]):
        ns.append(tuple(m // 2 for m in ns[-1]))
    return [box_mesh(m, lengths) for m in reversed(ns)]
