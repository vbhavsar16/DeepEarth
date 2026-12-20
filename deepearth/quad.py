"""Q2-Q1 (Taylor-Hood) quadrilateral elements.

``Q2Mesh`` has the same interface as ``P2Mesh`` (x, cells, nv, nn, ne, dNx,
wdet, xq, at_quad, interpolation_matrix, ...) so every Stokes solver in DeepEarth
(StokesProblem, ParallelStokesProblem, the compiled kernels, geometric
multigrid) works with it unchanged.  Velocity: biquadratic Q2 (9 nodes),
pressure: continuous bilinear Q1 on the 4 vertices, 3 x 3 Gauss quadrature.
This is the element ASPECT uses; on smooth fields over structured meshes it
is about 2x more accurate than P2-P1 triangles at the same number of unknowns.

Cell node order: 4 vertices counter-clockwise (0..3), then the midpoints of
edges 0-1, 1-2, 2-3, 3-0, then the centre.  Vertices are numbered first in
the global node list, so pressure dof = vertex index.
"""
import numpy as np

_g, _w = np.polynomial.legendre.leggauss(3)
_G = (_g + 1) / 2                                    # Gauss points on [0,1]
QPTS = np.array([(a, b) for b in _G for a in _G])    # (9,2) reference (s,t)
QWTS = np.array([wa * wb / 4 for wb in _w for wa in _w])

# reference node positions (s,t) in the cell node order above
_REF = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (.5, 0), (1, .5), (.5, 1), (0, .5), (.5, .5)])


def _l2(s):
    """1D quadratic Lagrange basis on nodes 0, 0.5, 1 and derivatives."""
    L = np.stack([2 * (s - .5) * (s - 1), -4 * s * (s - 1), 2 * s * (s - .5)], -1)
    D = np.stack([4 * s - 3, -8 * s + 4, 4 * s - 1], -1)
    return L, D


_IDX = {0.0: 0, 0.5: 1, 1.0: 2}


_I = np.array([_IDX[r] for r in _REF[:, 0]])
_J = np.array([_IDX[r] for r in _REF[:, 1]])


def q2_basis(s, t):
    """(npts,9) values and (npts,9,2) reference derivatives."""
    Ls, Ds = _l2(np.asarray(s, float))
    Lt, Dt = _l2(np.asarray(t, float))
    N = Ls[..., _I] * Lt[..., _J]
    dN = np.stack([Ds[..., _I] * Lt[..., _J], Ls[..., _I] * Dt[..., _J]], -1)
    return N, dN


def q1_basis(s, t):
    s, t = np.asarray(s, float), np.asarray(t, float)
    N = np.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], -1)
    dN = np.stack([np.stack([-(1 - t), -(1 - s)], -1), np.stack([(1 - t), -s], -1),
                   np.stack([t, s], -1), np.stack([-t, 1 - s], -1)], -2)
    return N, dN


NQ, DNQ = q2_basis(QPTS[:, 0], QPTS[:, 1])           # (9,9), (9,9,2)
LQ, _ = q1_basis(QPTS[:, 0], QPTS[:, 1])             # (9,4)


class Q2Mesh:
    npl = 4

    def __init__(self, vx, quads, cell_tag=None):
        """vx (nv,2) vertex coordinates, quads (ne,4) counter-clockwise;
        cell_tag: optional region tag per cell."""
        vx = np.asarray(vx, float)
        q = np.asarray(quads, np.int64)
        self.nv = len(vx)
        ne = len(q)
        edges = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
        es = np.sort(edges, axis=1)
        nvk = max(self.nv, 1)          # unique rows through a scalar key (same order, much faster)
        ukey, inv = np.unique(es[:, 0] * nvk + es[:, 1], return_inverse=True)
        uniq = np.stack([ukey // nvk, ukey % nvk], axis=1)
        mid = self.nv + inv.ravel().reshape(4, ne).T
        centre = self.nv + len(uniq) + np.arange(ne)
        self.cells = np.hstack([q, mid, centre[:, None]])
        self.edges = uniq
        self.x = np.vstack([vx, 0.5 * (vx[uniq[:, 0]] + vx[uniq[:, 1]]), vx[q].mean(1)])
        self.Nv, self.Np = NQ, LQ
        self.cell_tag = np.zeros(ne, int) if cell_tag is None else np.asarray(cell_tag)
        self._geom()

    def submesh(self, mask):
        """The cells with mask==True as a new Q2Mesh: (sub, node_map) with
        node_map[i_sub] = parent node (like P2Mesh.submesh)."""
        mask = np.asarray(mask, bool)
        cells = self.cells[mask]
        verts = np.unique(cells[:, :4])
        vmap = -np.ones(self.nv, np.int64)
        vmap[verts] = np.arange(len(verts))
        sub = Q2Mesh(self.x[verts], vmap[cells[:, :4]], self.cell_tag[mask])
        node_map = np.empty(sub.nn, np.int64)
        node_map[:sub.nv] = verts
        ned = len(sub.edges)
        for k, (p, q) in enumerate(sub.edges):
            node_map[sub.nv + k] = self.midnode(verts[p], verts[q])
        node_map[sub.nv + ned:] = cells[:, 8]
        sub.parent_cells = np.nonzero(mask)[0]
        return sub, node_map

    def midnode(self, a, b):
        """Node in the middle of the edge between vertices a and b."""
        if not hasattr(self, '_edge_lookup'):
            self._edge_lookup = {(int(p), int(q)): self.nv + k for k, (p, q) in enumerate(self.edges)}
        return self._edge_lookup[(min(a, b), max(a, b))]

    @property
    def nn(self):
        return len(self.x)

    @property
    def ne(self):
        return len(self.cells)

    def _geom(self):
        Xv = self.x[self.cells[:, :4]]                                  # (ne,4,2)
        _, dN1 = q1_basis(QPTS[:, 0], QPTS[:, 1])                        # (nq,4,2) bilinear map
        J = np.matmul(Xv.transpose(0, 2, 1)[:, None], dN1[None])         # (ne,nq,i=x,k=s)
        det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        if np.any(det <= 0):
            raise ValueError('quadrilaterals must be convex and counter-clockwise')
        inv = np.empty_like(J)
        inv[..., 0, 0], inv[..., 1, 1] = J[..., 1, 1] / det, J[..., 0, 0] / det
        inv[..., 0, 1], inv[..., 1, 0] = -J[..., 0, 1] / det, -J[..., 1, 0] / det
        self.dNx = np.matmul(DNQ[None], inv)                             # (ne,nq,9,2)
        self.wdet = QWTS[None, :] * det
        N1, _ = q1_basis(QPTS[:, 0], QPTS[:, 1])
        self.xq = np.matmul(N1, Xv)

    def at_quad(self, u):
        return np.einsum('qa,ea...->eq...', NQ, u[self.cells])

    def grad_at_quad(self, u):
        return np.einsum('eqak,ea->eqk', self.dNx, u[self.cells])

    def _inverse_map(self, cells, pts, its=12):
        """Reference (s, t) of points in given cells (Newton on the bilinear
        map; exact for parallelograms after one step)."""
        Xv = self.x[self.cells[cells, :4]]                             # (n,4,2)
        st = np.full((len(cells), 2), 0.5)
        for _ in range(its):
            N, dN = q1_basis(st[:, 0], st[:, 1])                       # (n,4), (n,4,2)
            r = np.einsum('na,nai->ni', N, Xv) - pts
            J = np.einsum('nak,nai->nik', dN, Xv)                      # dx_i/ds_k
            det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            ds = np.empty_like(r)
            ds[:, 0] = (J[:, 1, 1] * r[:, 0] - J[:, 0, 1] * r[:, 1]) / det
            ds[:, 1] = (-J[:, 1, 0] * r[:, 0] + J[:, 0, 0] * r[:, 1]) / det
            st -= ds
            if np.all(np.abs(ds) < 1e-14):
                break
        return st

    def locate(self, pts, cells=None, tol=1e-10):
        """(cell, s, t) for points in any mesh of convex quadrilaterals
        (cell = -1 if not found).  Candidates come from a bucket grid of the
        cells' bounding boxes; the bilinear map is inverted by Newton.
        ``cells``: search only these cells."""
        pts = np.atleast_2d(np.asarray(pts, float))
        sub = np.arange(self.ne) if cells is None else np.asarray(cells, np.int64)
        from . import ckernels
        fast = ckernels.cell_locate(self.x, self.cells[sub, :4], pts, tol) if len(sub) else None
        if fast is not None:                     # compiled bucket search + Newton
            c, s, t = fast
            found = c >= 0
            c[found] = sub[c[found]]
            return c, s, t
        key = None if cells is None else sub.tobytes()
        cache = getattr(self, '_bins', None)
        if cache is None or cache[0] != key:
            Xv = self.x[self.cells[sub, :4]]
            lo, hi = Xv.min(1), Xv.max(1)
            x0 = lo.min(0) if len(sub) else np.zeros(2)
            ext = (hi.max(0) - x0) if len(sub) else np.ones(2)
            nb = max(1, int(np.sqrt(max(len(sub), 1))))
            h = np.maximum(ext / nb, 1e-300)
            i0 = np.clip(((lo - x0) / h).astype(np.int64), 0, nb - 1)
            i1 = np.clip(((hi - x0) / h).astype(np.int64), 0, nb - 1)
            cnt = (i1[:, 0] - i0[:, 0] + 1) * (i1[:, 1] - i0[:, 1] + 1)
            owner = np.repeat(np.arange(len(sub)), cnt)
            off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            w = np.repeat(i1[:, 1] - i0[:, 1] + 1, cnt)
            bx = np.repeat(i0[:, 0], cnt) + off // w
            bz = np.repeat(i0[:, 1], cnt) + off % w
            bucket = bx * nb + bz
            o = np.argsort(bucket, kind='stable')
            ptr = np.zeros(nb * nb + 1, np.int64)
            np.cumsum(np.bincount(bucket, minlength=nb * nb), out=ptr[1:])
            cache = self._bins = (key, x0, h, nb, ptr, owner[o], lo, hi)
        _, x0, h, nb, ptr, members, lo, hi = cache
        c = np.full(len(pts), -1, np.int64)
        s = np.zeros(len(pts))
        t = np.zeros(len(pts))
        if not len(sub):
            return c, s, t
        b = np.clip(((pts - x0) / h).astype(np.int64), 0, nb - 1)
        bk = b[:, 0] * nb + b[:, 1]
        n = ptr[bk + 1] - ptr[bk]
        pi = np.repeat(np.arange(len(pts)), n)
        ci = members[np.repeat(ptr[bk], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
        P = pts[pi]
        e = 1e-9 * np.maximum(hi[ci] - lo[ci], 1e-300)
        near = np.all((P >= lo[ci] - e) & (P <= hi[ci] + e), axis=1)
        pi, ci = pi[near], ci[near]
        st = self._inverse_map(sub[ci], pts[pi])
        # Newton need not converge for a point outside a candidate cell, and
        # an unconverged iterate can land in [0,1]^2: check the map too
        N, _ = q1_basis(st[:, 0], st[:, 1])
        miss = np.linalg.norm(np.einsum('na,nai->ni', N, self.x[self.cells[sub[ci], :4]]) - pts[pi], axis=1)
        size = np.max(hi[ci] - lo[ci], axis=1)
        inside = np.all((st >= -tol) & (st <= 1 + tol), axis=1) & (miss <= 1e-9 * size)
        pi, ci, st = pi[inside], ci[inside], st[inside]
        first = np.unique(pi, return_index=True)[1]          # first cell found per point
        c[pi[first]] = sub[ci[first]]
        s[pi[first]], t[pi[first]] = st[first, 0], st[first, 1]
        return c, s, t

    def evaluate(self, u, pts):
        c, s, t = self.locate(pts)
        if np.any(c < 0):
            raise ValueError('point outside mesh')
        N, _ = q2_basis(s, t)
        return np.einsum('pa,pa...->p...', N, u[self.cells[c]])

    def interpolation_matrix(self, pts):
        import scipy.sparse as sps
        pts = np.atleast_2d(pts)
        c, s, t = self.locate(pts)
        out = c < 0
        if np.any(out):     # just outside (round-off): extrapolate from the nearest cell
            from scipy.spatial import cKDTree
            cen = self.x[self.cells[:, :4]].mean(1)
            c[out] = cKDTree(cen).query(pts[out])[1]
            st = self._inverse_map(c[out], pts[out])
            s[out], t[out] = st[:, 0], st[:, 1]
        N, _ = q2_basis(s, t)
        M = sps.csr_matrix((N.ravel(), (np.repeat(np.arange(len(pts)), 9), self.cells[c].ravel())),
                           shape=(len(pts), self.nn))
        M.data[np.abs(M.data) < 1e-14] = 0.0
        M.eliminate_zeros()
        return M

    def integrate(self, f_q, mask=None):
        w = self.wdet if mask is None else self.wdet[mask]
        f = f_q if mask is None else f_q[mask]
        return float(np.sum(w * f))


def structured_quad_mesh(n, nz=None, x0=0.0, x1=1.0, z0=0.0, z1=1.0):
    """Rectangle split into n x nz Q2-Q1 cells."""
    nz = n if nz is None else nz
    gx, gz = np.linspace(x0, x1, n + 1), np.linspace(z0, z1, nz + 1)
    X, Z = np.meshgrid(gx, gz, indexing='ij')
    vx = np.column_stack([X.ravel(), Z.ravel()])
    idx = np.arange((n + 1) * (nz + 1)).reshape(n + 1, nz + 1)
    q = np.column_stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()])
    return Q2Mesh(vx, q)
