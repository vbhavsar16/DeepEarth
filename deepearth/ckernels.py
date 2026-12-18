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
        lib.csr_build.argtypes = [i64, I, I, I, i64, I, I, i64, I, V, V, V]
        lib.stokes_add2.restype = None
        lib.stokes_add2.argtypes = [i64, i64, i64, i64, D, D, D, D, D, I, D, D]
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


def csr_build(edofs, l2g, rowof, nrows, perm=True):
    """Linear-time CSR pattern of my rows for elements given in local dof
    numbering.  ``edofs``: one (ne, nd) array or a list of them (families of
    different element sizes).  ``l2g``: global number of every local dof;
    ``rowof``: my row of every local dof (-1 if another process owns it).
    Returns indptr, global columns, local columns and, if ``perm``, the CSR
    slot of every element entry (families concatenated, element-major,
    -1 for rows that are not mine)."""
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
    nnz = lib.csr_build(ne, eptr, ed, poff, len(l2g), l2g, rowof, nrows, indptr, None, None, None)
    cg = np.empty(nnz, np.int64)
    cl = np.empty(nnz, np.int64)
    pm = np.empty(poff[-1] if perm else 1, np.int64)
    vp = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    lib.csr_build(ne, eptr, ed, poff, len(l2g), l2g, rowof, nrows, indptr, vp(cg), vp(cl),
                  vp(pm) if perm else None)
    return indptr, cg, cl, (pm if perm else None)


def stokes_add2(dN, weta, wdet, winv, Np, perm, dataA, dataP):
    """Fused system (A) and preconditioner (P) Stokes assembly (one pass)."""
    lib = _load()
    ne, nq, nvl, _ = dN.shape
    c = lambda a: np.ascontiguousarray(a, np.float64)
    lib.stokes_add2(ne, nq, nvl, Np.shape[1], c(dN), c(weta), c(wdet), c(winv), c(Np), perm, dataA, dataP)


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
