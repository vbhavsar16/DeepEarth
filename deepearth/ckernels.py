"""Loader for the compiled assembly kernels (deepearth/_c/kernels.c).

The C file is compiled on first use with the system C compiler into a
per-user cache (``$DEEPEARTH_CACHE`` or ``~/.cache/deepearth``) and loaded with ctypes;
no build step is needed when installing deepearth.  ``available()`` is False if no
compiler is found, and callers then fall back to the numpy kernels.
"""
import ctypes
import hashlib
import os
import subprocess
import numpy as np

_SRC = os.path.join(os.path.dirname(__file__), '_c', 'kernels.c')
_lib = None
_err = None


def _load():
    global _lib, _err
    if _lib is not None or _err is not None:
        return _lib
    try:
        src = open(_SRC, 'rb').read()
        tag = hashlib.sha1(src).hexdigest()[:12]
        cache = os.environ.get('DEEPEARTH_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'deepearth'))
        os.makedirs(cache, exist_ok=True)
        so = os.path.join(cache, f'kernels_{tag}.so')
        if not os.path.exists(so):
            cc = os.environ.get('CC', 'cc')
            tmp = so + f'.{os.getpid()}.tmp'
            subprocess.check_call([cc, '-O3', '-march=native', '-fPIC', '-shared', _SRC, '-o', tmp, '-lm'])
            os.replace(tmp, so)
        lib = ctypes.CDLL(so)
        P = np.ctypeslib.ndpointer
        i64, f64 = ctypes.c_int64, ctypes.c_double
        I = P(np.int64, flags='C_CONTIGUOUS')
        D = P(np.float64, flags='C_CONTIGUOUS')
        V = ctypes.c_void_p
        lib.csr_build.restype = i64
        I32 = P(np.int32, flags='C_CONTIGUOUS')
        U8 = P(np.uint8, flags='C_CONTIGUOUS')
        lib.csr_build.argtypes = [i64, I, I, I, i64, I, I, i64, I, V, V, V, ctypes.c_int]
        lib.stokes_add2.restype = None
        lib.stokes_add2.argtypes = [i64, i64, i64, i64, D, D, D, D, D, I, D, D]
        lib.stokes_add2_32.restype = None
        lib.stokes_add2_32.argtypes = [i64, i64, i64, i64, D, D, D, D, D, I32, D, D]
        lib.bc_classify.restype = None
        lib.bc_classify.argtypes = [i64, I32, I32, I32, I, U8, i64, I, V, V, V, V, V]
        lib.csr_subblock.restype = i64
        lib.csr_subblock.argtypes = [i64, I32, I32, I, i64, V, V]
        lib.cell_locate.restype = i64
        lib.cell_locate.argtypes = [i64, i64, D, I, i64, D, f64, I, D, D]
        lib.csr_add.restype = None
        lib.csr_add.argtypes = [i64, i64, I, D, I, I, D]
        lib.coupled_qp.restype = None
        lib.coupled_qp.argtypes = [i64, i64, i64, D, D, D, D, D, D, D, D, D]
        lib.coupled_res.restype = None
        lib.coupled_res.argtypes = [i64, i64, i64, i64, D, D, D, D, D, D, D, D, D]
        lib.coupled_jac.restype = None
        lib.coupled_jac.argtypes = [i64, i64, i64, i64, D, D, D, D, V, V, D, D, D, D, D, V,
                                    f64, f64, I, D, V]
        _lib = lib
    except Exception as e:      # no compiler etc.
        _err = e
    return _lib


def available():
    return _load() is not None


def csr_build(edofs, l2g, rowof, nrows, perm=True, perm32=False):
    """Linear-time CSR pattern of my rows for elements given in local dof
    numbering.  ``edofs``: one (ne, nd) array or a list of them (families of
    different element sizes).  ``l2g``: global number of every local dof;
    ``rowof``: my row of every local dof (-1 if another process owns it).
    Returns indptr, global columns, local columns and, if ``perm``, the CSR
    slot of every element entry (families concatenated, element-major,
    -1 for rows that are not mine).  ``perm32``: return perm as int32 when
    every slot fits (half the memory; int64 otherwise)."""
    lib = _load()
    fams = edofs if isinstance(edofs, (list, tuple)) else [edofs]
    fams = [np.asarray(f, np.int64) for f in fams]
    fams = [f.reshape(len(f), -1) if f.ndim != 2 else f for f in fams]
    ed = np.ascontiguousarray(np.concatenate([f.ravel() for f in fams]) if fams else np.zeros(0, np.int64))
    nds = np.concatenate([np.full(len(f), f.shape[1], np.int64) for f in fams]) if fams else np.zeros(0, np.int64)
    ne = len(nds)
    eptr = np.zeros(ne + 1, np.int64)
    np.cumsum(nds, out=eptr[1:])
    poff = np.zeros(ne + 1, np.int64)
    np.cumsum(nds * nds, out=poff[1:])
    l2g = np.ascontiguousarray(l2g, np.int64)
    rowof = np.ascontiguousarray(rowof, np.int64)
    indptr = np.zeros(nrows + 1, np.int64)
    nnz = lib.csr_build(ne, eptr, ed, poff, len(l2g), l2g, rowof, nrows, indptr, None, None, None, 0)
    cg = np.empty(nnz, np.int64)
    cl = np.empty(nnz, np.int64)
    p32 = bool(perm32 and nnz < 2 ** 31)
    pm = np.empty(poff[-1] if perm else 1, np.int32 if p32 else np.int64)
    vp = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    lib.csr_build(ne, eptr, ed, poff, len(l2g), l2g, rowof, nrows, indptr, vp(cg), vp(cl),
                  vp(pm) if perm else None, int(p32))
    return indptr, cg, cl, (pm if perm else None)


def stokes_add2(dN, weta, wdet, winv, Np, perm, dataA, dataP):
    """Fused system (A) and preconditioner (P) Stokes assembly (one pass)."""
    lib = _load()
    ne, nq, nvl, _ = dN.shape
    c = lambda a: np.ascontiguousarray(a, np.float64)
    f = lib.stokes_add2_32 if perm.dtype == np.int32 else lib.stokes_add2
    f(ne, nq, nvl, Np.shape[1], c(dN), c(weta), c(wdet), c(winv), c(Np), perm, dataA, dataP)


def bc_classify(indptr, cols_g, col_loc, row_loc, isbc, rstart):
    """Compiled ParallelStokesProblem._bc_masks: (kill, diag, lift, lift_rows,
    lift_cols) entry lists, or None when the arrays are not int32 (PETSc
    built with 64-bit indices) or no compiler is available."""
    lib = _load()
    if lib is None or not all(a.dtype == np.int32 for a in (indptr, cols_g, col_loc)):
        return None
    nrows = len(indptr) - 1
    row_loc = np.ascontiguousarray(row_loc, np.int64)
    isbc = np.ascontiguousarray(isbc, np.uint8)
    counts = np.zeros(3, np.int64)
    lib.bc_classify(nrows, indptr, cols_g, col_loc, row_loc, isbc, rstart, counts, None, None, None, None, None)
    out = [np.empty(k, np.int64) for k in (counts[0], counts[1], counts[2], counts[2], counts[2])]
    lib.bc_classify(nrows, indptr, cols_g, col_loc, row_loc, isbc, rstart, counts, *[_p(a) for a in out])
    return out


def csr_subblock(indptr, col_loc, row_loc, nu):
    """Entries of the CSR pattern whose row and column are local dofs >= nu:
    (rowcount per row, positions), or None as for bc_classify."""
    lib = _load()
    if lib is None or not all(a.dtype == np.int32 for a in (indptr, col_loc)):
        return None
    nrows = len(indptr) - 1
    row_loc = np.ascontiguousarray(row_loc, np.int64)
    rc = np.zeros(nrows, np.int64)
    n = lib.csr_subblock(nrows, indptr, col_loc, row_loc, nu, _p(rc), None)
    idx = np.empty(n, np.int64)
    lib.csr_subblock(nrows, indptr, col_loc, row_loc, nu, None, _p(idx))
    return rc, idx


def cell_locate(xy, cells, pts, tol=1e-10):
    """(cell, s, t) of points in a mesh of straight-sided triangles
    (``cells`` with 3 vertex columns used) or convex quadrilaterals (4),
    cell -1 if outside; None without the compiled kernels.  The first cell
    found (lowest index) wins."""
    lib = _load()
    if lib is None:
        return None
    nv = cells.shape[1]
    if nv not in (3, 4):
        raise ValueError('cells must have 3 (triangles) or 4 (quadrilaterals) vertex columns')
    xy = np.ascontiguousarray(xy[:, :2], np.float64)
    cells = np.ascontiguousarray(cells, np.int64)
    pts = np.ascontiguousarray(np.atleast_2d(pts)[:, :2], np.float64)
    n = len(pts)
    c = np.empty(n, np.int64)
    s, t = np.empty(n), np.empty(n)
    if lib.cell_locate(nv, len(cells), xy, cells, n, pts, tol, c, s, t) != 0:
        return None
    return c, s, t


def csr_add(ed, Ke, indptr, cols, data):
    """data += element matrices Ke (ne, nd, nd) at global dofs ed (ne, nd);
    serial CSR (indptr, cols) with sorted rows."""
    lib = _load()
    ed = np.ascontiguousarray(ed, np.int64)
    Ke = np.ascontiguousarray(Ke, np.float64)
    ne, nd = ed.shape
    lib.csr_add(ne, nd, ed, Ke, indptr, cols, data)


def _c(a):
    return np.ascontiguousarray(a, np.float64)


def _p(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


def coupled_qp(dN, NQ, ue, Te):
    """eps (ne,nq,3), edot, T, grad T and velocity at the quadrature points."""
    lib = _load()
    ne, nq, nb, _ = dN.shape
    eps = np.empty((ne, nq, 3))
    edot, Tq = np.empty((ne, nq)), np.empty((ne, nq))
    gT, vq = np.empty((ne, nq, 2)), np.empty((ne, nq, 2))
    lib.coupled_qp(ne, nq, nb, _c(dN), _c(NQ), _c(ue), _c(Te), eps, edot, Tq, gT, vq)
    return eps, edot, Tq, gT, vq


def coupled_res(dN, NQ, npl, weta, eps, wk, wrc, vq, gT):
    lib = _load()
    ne, nq, nb, _ = dN.shape
    R = np.empty((ne, 3 * nb + npl))
    lib.coupled_res(ne, nq, nb, npl, _c(dN), _c(NQ), _c(weta), _c(eps), _c(wk), _c(wrc), _c(vq), _c(gT), R)
    return R


def coupled_jac(dN, NQ, LQ, weta, wn, wnT, eps, wk, wrc, vq, gT, winv, theta, mcoef, perm, dataJ, dataP):
    lib = _load()
    ne, nq, nb, _ = dN.shape
    npl = LQ.shape[1]
    opt = lambda a: None if a is None else _c(a)
    wn, wnT, winv = opt(wn), opt(wnT), opt(winv)
    lib.coupled_jac(ne, nq, nb, npl, _c(dN), _c(NQ), _c(LQ), _c(weta), _p(wn), _p(wnT), _c(eps),
                    _c(wk), _c(wrc), _c(vq), _c(gT), _p(winv), float(theta), float(mcoef),
                    np.ascontiguousarray(perm, np.int64), dataJ, _p(dataP))
