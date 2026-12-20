"""P2/P1 triangle finite-element kernels, vectorized over elements with numpy.

All element loops are expressed as numpy array operations (einsum), so the
inner arithmetic runs in compiled code while the driver stays in Python.
Global matrices are handed to PETSc in COO form (Mat.setValuesCOO).

Conventions
-----------
* Coordinates are (x, z) with z = depth, positive downwards.
* P2 local node order: 3 vertices, then midpoints of edges (0,1), (1,2), (2,0).
* P1 basis on the same element uses the first three (vertex) nodes.
"""
import numpy as np

# --------------------------------------------------------------------------
# Quadrature: 7-point Dunavant rule, exact for degree 5 polynomials.
# Points are barycentric (l1, l2) = (xi, eta); weights sum to 1 (area-normalised).
_a1, _b1 = 0.059715871789770, 0.470142064105115
_a2, _b2 = 0.797426985353087, 0.101286507323456
QPTS = np.array([
    [1 / 3, 1 / 3],
    [_b1, _b1], [_a1, _b1], [_b1, _a1],
    [_b2, _b2], [_a2, _b2], [_b2, _a2],
])
QWTS = np.array([0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3)


def p2_basis(xi, eta):
    """P2 shape functions and reference gradients at points (xi, eta).

    Returns N (npts, 6) and dN (npts, 6, 2)."""
    xi = np.atleast_1d(xi).astype(float)
    eta = np.atleast_1d(eta).astype(float)
    l0, l1, l2 = 1.0 - xi - eta, xi, eta
    N = np.stack([l0 * (2 * l0 - 1), l1 * (2 * l1 - 1), l2 * (2 * l2 - 1),
                  4 * l0 * l1, 4 * l1 * l2, 4 * l2 * l0], axis=-1)
    d0, d1, d2 = np.array([-1.0, -1.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0])
    L = [l0, l1, l2]
    D = [d0, d1, d2]
    dN = np.empty(xi.shape + (6, 2))
    for i in range(3):
        dN[..., i, :] = (4 * L[i] - 1)[..., None] * D[i]
    for k, (i, j) in enumerate([(0, 1), (1, 2), (2, 0)]):
        dN[..., 3 + k, :] = 4 * (L[i][..., None] * D[j] + L[j][..., None] * D[i])
    return N, dN


def p1_basis(xi, eta):
    xi = np.atleast_1d(xi).astype(float)
    eta = np.atleast_1d(eta).astype(float)
    return np.stack([1.0 - xi - eta, xi, eta], axis=-1)


NQ, DNQ = p2_basis(QPTS[:, 0], QPTS[:, 1])      # (nq,6), (nq,6,2)
LQ = p1_basis(QPTS[:, 0], QPTS[:, 1])            # (nq,3)


class P2Mesh:
    """A P2 triangle mesh built from a P1 (vertex) triangulation.

    Attributes
    ----------
    x : (nn, 2) coordinates of all P2 nodes; vertices come first (0..nv-1).
    cells : (ne, 6) P2 connectivity.
    nv : number of vertices (= number of P1 pressure dofs).
    cell_tag : (ne,) integer region tag per cell.
    """

    def __init__(self, vx, tri, cell_tag=None):
        vx = np.asarray(vx, float)
        tri = np.asarray(tri, np.int64)
        # make all triangles counter-clockwise in (x, z)
        a = _signed_area(vx[tri])
        tri = tri.copy()
        neg = a < 0
        tri[neg] = tri[neg][:, [0, 2, 1]]
        self.nv = len(vx)
        edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        es = np.sort(edges, axis=1)
        # unique edges in lexicographic order, through a scalar key (much
        # faster than np.unique(..., axis=0) on rows)
        nvk = max(self.nv, 1)
        ukey, inv = np.unique(es[:, 0] * nvk + es[:, 1], return_inverse=True)
        uniq = np.stack([ukey // nvk, ukey % nvk], axis=1)
        inv = inv.ravel()
        ne = len(tri)
        mid = self.nv + inv.reshape(3, ne).T
        self.cells = np.hstack([tri, mid])
        self.edges = uniq                         # vertex pairs, midnode = nv + index
        self.x = np.vstack([vx, 0.5 * (vx[uniq[:, 0]] + vx[uniq[:, 1]])])
        self.cell_tag = np.zeros(ne, int) if cell_tag is None else np.asarray(cell_tag)
        self._geom()

    @property
    def nn(self):
        return len(self.x)

    @property
    def ne(self):
        return len(self.cells)

    def _geom(self):
        X = self.x[self.cells[:, :3]]                       # (ne,3,2)
        J = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]], axis=-1)  # (ne,2,2): columns
        self.detJ = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        self.invJ = np.linalg.inv(J)
        # physical gradients at quadrature points: (ne,nq,6,2)
        nq, na = DNQ.shape[:2]
        self.dNx = np.matmul(DNQ.reshape(nq * na, 2), self.invJ).reshape(len(X), nq, na, 2)
        self.wdet = QWTS[None, :] * 0.5 * self.detJ[:, None]   # (ne,nq)
        self.xq = np.matmul(LQ, X)                               # (ne,nq,2)

    def midnode(self, a, b):
        if not hasattr(self, '_edge_lookup'):         # built on first use (large meshes rarely need it)
            self._edge_lookup = {(int(p), int(q)): self.nv + k for k, (p, q) in enumerate(self.edges)}
        return self._edge_lookup[(min(a, b), max(a, b))]

    def submesh(self, mask):
        """Extract the cells with mask==True as a new P2Mesh.

        Returns (sub, node_map) where node_map[i_sub] = i_parent for every
        P2 node of the submesh."""
        cells = self.cells[mask]
        verts = np.unique(cells[:, :3])
        vmap = -np.ones(self.nv, np.int64)
        vmap[verts] = np.arange(len(verts))
        sub = P2Mesh(self.x[verts], vmap[cells[:, :3]], self.cell_tag[mask])
        # map sub P2 nodes to parent P2 nodes
        node_map = np.empty(sub.nn, np.int64)
        node_map[:sub.nv] = verts
        for k, (a, b) in enumerate(sub.edges):
            node_map[sub.nv + k] = self.midnode(verts[a], verts[b])
        sub.parent_cells = np.nonzero(mask)[0]
        return sub, node_map

    # ---- interpolation helpers -------------------------------------------
    def at_quad(self, u):
        """Values of a P2 nodal field u (nn,) or (nn,c) at quadrature points."""
        return np.einsum('qa,ea...->eq...', NQ, u[self.cells])

    def grad_at_quad(self, u):
        """Gradient of scalar P2 field: (ne,nq,2)."""
        return np.einsum('eqak,ea->eqk', self.dNx, u[self.cells])

    def locate(self, pts):
        """Return (cell index, xi, eta) for points; cell=-1 if not found.
        Compiled bucket search when available (about 20x faster than
        matplotlib's trapezoid map, which is the fallback)."""
        from . import ckernels
        pts = np.atleast_2d(pts)
        fast = ckernels.cell_locate(self.x, self.cells[:, :3], pts)
        if fast is not None:
            return fast
        from matplotlib.tri import Triangulation
        if not hasattr(self, '_finder'):
            self._tri = Triangulation(self.x[:self.nv, 0], self.x[:self.nv, 1], self.cells[:, :3])
            self._finder = self._tri.get_trifinder()
        pts = np.atleast_2d(pts)
        c = self._finder(pts[:, 0], pts[:, 1])
        X0 = self.x[self.cells[c, 0]]
        ref = np.einsum('eij,ej->ei', self.invJ[c], pts - X0)
        return c, ref[:, 0], ref[:, 1]

    def evaluate(self, u, pts):
        """Evaluate P2 field u at physical points."""
        c, xi, eta = self.locate(pts)
        if np.any(c < 0):
            raise ValueError('point outside mesh')
        N, _ = p2_basis(xi, eta)
        return np.einsum('pa,pa...->p...', N, u[self.cells[c]])

    def interpolation_matrix(self, pts):
        """Sparse (len(pts), nn) matrix evaluating a nodal field at ``pts``
        (used for multigrid prolongation between nested meshes)."""
        import scipy.sparse as sps
        pts = np.atleast_2d(pts)
        c, xi, eta = self.locate(pts)
        out = c < 0
        if np.any(out):     # just outside (round-off, projected curved boundary):
            from scipy.spatial import cKDTree      # extrapolate from the nearest cell
            cen = self.x[self.cells[:, :3]].mean(1)
            c[out] = cKDTree(cen).query(pts[out])[1]
            ref = np.einsum('eij,ej->ei', self.invJ[c[out]], pts[out] - self.x[self.cells[c[out], 0]])
            xi[out], eta[out] = ref[:, 0], ref[:, 1]
        N, _ = p2_basis(xi, eta)
        nb = N.shape[1]
        M = sps.csr_matrix((N.ravel(), (np.repeat(np.arange(len(pts)), nb), self.cells[c].ravel())),
                           shape=(len(pts), self.nn))
        M.data[np.abs(M.data) < 1e-14] = 0.0
        M.eliminate_zeros()
        return M

    def integrate(self, f_q, mask=None):
        """Integrate a quantity given at quadrature points (ne,nq)."""
        w = self.wdet if mask is None else self.wdet[mask]
        f = f_q if mask is None else f_q[mask]
        return float(np.sum(w * f))


def _signed_area(X):
    return 0.5 * ((X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1])
                  - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1]))
