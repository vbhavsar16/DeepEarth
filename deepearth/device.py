"""Element assembly on the GPU (CUDA or HIP), for the Stokes solver.

With ``ParallelStokesProblem(..., device='cuda')`` the matrices already live
on the GPU, but the element matrices were formed on the CPU and copied over
on every assembly; on Colab's T4 that was 64 % of a Stokes solve.  Here the
geometry (basis gradients, weights) and the element-to-CSR map are copied to
the GPU once; every assembly then sends only the viscosity at the quadrature
points, forms the element matrices on the GPU (deepearth/_c/device_kernels.cu, one
thread per element row, atomic adds), eliminates the Dirichlet rows and
columns there, and writes the values straight into PETSc's device matrix
arrays (MatSeqAIJCUSPARSEGetArrayWrite / MatSeqAIJHIPSPARSEGetArrayWrite;
for MPI matrices the diagonal and off-diagonal blocks).

The kernel source is compiled on first use with ``nvcc`` (CUDA, $NVCC) or
``hipcc`` (HIP, $HIPCC) into the DeepEarth cache, like the CPU kernels.  The same
source compiled for the CPU with -DDEEPEARTH_HOST_EMULATION ('host' backend) runs
the identical element code in loops over host memory and writes into host
PETSc matrices; the test suite uses it to check the device path without a GPU.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import numpy as np
from petsc4py import PETSc

_SRC = os.path.join(os.path.dirname(__file__), '_c', 'device_kernels.cu')
_BACKENDS = {}
ERRORS = {}

# PETSc accessors of the CSR value array of a sequential AIJ block, per backend
_MAT_ARRAY = {'cuda': 'MatSeqAIJCUSPARSE', 'hip': 'MatSeqAIJHIPSPARSE', 'host': 'MatSeqAIJ'}


def _cache_dir():
    d = os.environ.get('DEEPEARTH_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'deepearth'))
    os.makedirs(d, exist_ok=True)
    return d


def _compile(kind, so):
    tmp = so + f'.{os.getpid()}.tmp'
    if kind == 'cuda':
        nvcc = os.environ.get('NVCC') or shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc'
        arch = os.environ.get('DEEPEARTH_CUDA_ARCH', 'native')
        base = [nvcc, '-O3', '-shared', '-Xcompiler', '-fPIC', '-o', tmp, _SRC]
        try:
            subprocess.check_call(base[:1] + [f'-arch={arch}'] + base[1:])
        except Exception:
            subprocess.check_call(base)            # older nvcc without -arch=native
    elif kind == 'hip':
        hipcc = os.environ.get('HIPCC') or shutil.which('hipcc') or '/opt/rocm/bin/hipcc'
        subprocess.check_call([hipcc, '-O3', '-fPIC', '-shared', '-x', 'hip', _SRC, '-o', tmp])
    else:
        cc = os.environ.get('CC', 'cc')
        subprocess.check_call([cc, '-O2', '-fPIC', '-shared', '-x', 'c', '-DDEEPEARTH_HOST_EMULATION',
                               _SRC, '-o', tmp])
    os.replace(tmp, so)


def backend(kind):
    """The compiled kernels for ``kind`` ('cuda', 'hip' or 'host'), or None
    (the reason is in ``ERRORS[kind]``)."""
    if kind in _BACKENDS:
        return _BACKENDS[kind]
    be = None
    try:
        tag = hashlib.sha1(open(_SRC, 'rb').read()).hexdigest()[:12]
        so = os.path.join(_cache_dir(), f'device_{kind}_{tag}.so')
        if not os.path.exists(so):
            _compile(kind, so)
        be = Backend(kind, ctypes.CDLL(so))
    except Exception as e:                       # no compiler, no GPU runtime, ...
        ERRORS[kind] = repr(e)
    _BACKENDS[kind] = be
    return be


class Buffer:
    """Device memory owned by Python (freed with the object)."""

    def __init__(self, be, nbytes):
        self.be, self.nbytes = be, int(nbytes)
        self.ptr = be.lib.deepearth_malloc(self.nbytes)
        if not self.ptr:
            raise MemoryError(f'deepearth: cannot allocate {self.nbytes} bytes on the {be.kind} device')

    def upload(self, a):
        a = np.ascontiguousarray(a)
        assert a.nbytes <= self.nbytes
        self.be.check(self.be.lib.deepearth_h2d(self.ptr, a.ctypes.data, a.nbytes), 'copy to device')
        return self

    def download(self, dtype, n):
        out = np.empty(n, dtype)
        self.be.check(self.be.lib.deepearth_d2h(out.ctypes.data, self.ptr, out.nbytes), 'copy from device')
        return out

    def zero(self):
        self.be.check(self.be.lib.deepearth_zero(self.ptr, self.nbytes), 'memset')

    def __del__(self):
        try:
            if self.ptr:
                self.be.lib.deepearth_free(self.ptr)
        except Exception:
            pass


class Backend:
    def __init__(self, kind, lib):
        self.kind, self.lib = kind, lib
        i64, vp, f = ctypes.c_int64, ctypes.c_void_p, ctypes.c_int
        lib.deepearth_malloc.restype = vp
        lib.deepearth_malloc.argtypes = [i64]
        lib.deepearth_free.argtypes = [vp]
        for n in ('deepearth_h2d', 'deepearth_d2h'):
            getattr(lib, n).argtypes = [vp, vp, i64]
        lib.deepearth_zero.argtypes = [vp, i64]
        lib.deepearth_sync.argtypes = []
        lib.deepearth_stokes.argtypes = [i64, i64, i64, i64] + [vp] * 8
        lib.deepearth_bc.argtypes = [i64, vp, i64, vp, vp]
        lib.deepearth_gather.argtypes = [i64, vp, vp, vp]
        for n in ('deepearth_free', 'deepearth_h2d', 'deepearth_d2h', 'deepearth_zero', 'deepearth_sync', 'deepearth_stokes', 'deepearth_bc', 'deepearth_gather'):
            getattr(lib, n).restype = f
        # own handle on libpetsc: deepearth.linalg sets other argtypes on the same symbols
        pl = ctypes.CDLL(PETSc.__file__)
        dp = ctypes.POINTER(ctypes.c_void_p)
        self._get = getattr(pl, _MAT_ARRAY[kind] + 'GetArrayWrite')
        self._restore = getattr(pl, _MAT_ARRAY[kind] + 'RestoreArrayWrite')
        # GetArrayWrite needs the matrix's device copy to exist already (PETSc
        # error 74, "Missing Mat_SeqAIJCUSPARSEMultStruct", on a matrix that has
        # never been used on the GPU); GetArrayRead creates it, and costs no
        # transfer once the device copy is current.
        self._getr = getattr(pl, _MAT_ARRAY[kind] + 'GetArrayRead')
        self._restorer = getattr(pl, _MAT_ARRAY[kind] + 'RestoreArrayRead')
        for fn in (self._get, self._restore, self._getr, self._restorer):
            fn.argtypes = [vp, dp]
            fn.restype = f

    def check(self, err, what):
        if err:
            raise RuntimeError(f'deepearth {self.kind} kernels: {what} failed (error {err})')

    def buffer(self, nbytes):
        return Buffer(self, nbytes)

    def upload(self, a):
        a = np.ascontiguousarray(a)
        return Buffer(self, a.nbytes).upload(a)

    def sync(self):
        self.check(self.lib.deepearth_sync(), 'synchronize')

    def write_matrix(self, block_handle, n, sel, src):
        """dst[k] = src[sel[k]] into the value array of one SeqAIJ block."""
        p = ctypes.c_void_p()
        # cheap once the device copy is current (no transfer)
        self.check(self._getr(ctypes.c_void_p(block_handle), ctypes.byref(p)), 'MatSeqAIJ*GetArrayRead')
        self._restorer(ctypes.c_void_p(block_handle), ctypes.byref(p))
        self.check(self._get(ctypes.c_void_p(block_handle), ctypes.byref(p)), 'MatSeqAIJ*GetArrayWrite')
        try:
            self.check(self.lib.deepearth_gather(n, sel.ptr if sel is not None else None, src.ptr, p), 'gather')
            self.sync()
        finally:
            self._restore(ctypes.c_void_p(block_handle), ctypes.byref(p))


def _i32(a):
    a = np.asarray(a)
    if a.size and (a.max() >= 2 ** 31 or a.min() < -2 ** 31):
        raise OverflowError('deepearth device assembly: more than 2^31 entries on one process')
    return np.ascontiguousarray(a, np.int32)


class StokesDeviceAssembler:
    """Device-side numeric assembly for one ParallelStokesProblem (its
    symbolic phase, ``_pattern``, must have run)."""

    def __init__(self, be, st):
        self.be = be
        mc = st.my_cells
        m = st.mesh
        dN = np.ascontiguousarray(m.dNx[mc], np.float64)
        self.ne, self.nq, self.nvl = dN.shape[:3]
        self.npl = st.Np.shape[1]
        self.dN = be.upload(dN)
        self.wdet_h = np.ascontiguousarray(m.wdet[mc], np.float64)
        self.wdet = be.upload(self.wdet_h)
        self.Np = be.upload(np.ascontiguousarray(st.Np, np.float64))
        self.perm = be.upload(_i32(st._perm))
        self.nnz = st._nnz
        self.A = be.buffer(8 * self.nnz)
        self.P = be.buffer(8 * self.nnz)
        self.weta = be.buffer(8 * self.ne * self.nq)
        self.winv = be.buffer(8 * self.ne * self.nq)
        self._bc = None
        self._lift = None
        self._sel = {}

    def assemble(self, weta, winv, bm, want_lift):
        """Element matrices -> device CSR values of A and P, Dirichlet rows and
        columns eliminated.  Returns A's values at the lifted entries
        (``bm['lift']``) before elimination when ``want_lift``."""
        be = self.be
        self.A.zero()
        self.P.zero()
        self.weta.upload(np.ascontiguousarray(weta, np.float64))
        self.winv.upload(np.ascontiguousarray(winv, np.float64))
        be.check(be.lib.deepearth_stokes(self.ne, self.nq, self.nvl, self.npl, self.dN.ptr, self.weta.ptr,
                                   self.wdet.ptr, self.winv.ptr, self.Np.ptr, self.perm.ptr,
                                   self.A.ptr, self.P.ptr), 'Stokes element kernel')
        lift = None
        if want_lift and len(bm['lift']):
            if self._lift is None or self._lift[0] is not bm['lift']:
                idx = be.upload(_i32(bm['lift']))
                self._lift = (bm['lift'], idx, be.buffer(8 * len(bm['lift'])))
            _, idx, out = self._lift
            be.check(be.lib.deepearth_gather(len(bm['lift']), idx.ptr, self.A.ptr, out.ptr), 'gather')
            be.sync()
            lift = out.download(np.float64, len(bm['lift']))
        if self._bc is None or self._bc[0] is not bm:
            self._bc = (bm, be.upload(_i32(bm['kill'])), be.upload(_i32(bm['diag'])))
        _, kill, diag = self._bc
        for buf in (self.A, self.P):
            be.check(be.lib.deepearth_bc(len(bm['kill']), kill.ptr, len(bm['diag']), diag.ptr, buf.ptr),
                     'Dirichlet elimination')
        be.sync()
        return lift

    def write(self, M, writer, buf, sub=None):
        """Copy device values ``buf`` into the PETSc matrix M (laid out as
        ``writer``, a deepearth.linalg.CSRWriter of M).  ``sub``: M's values are
        ``buf[sub]`` (a block of the full pattern, e.g. the pressure block)."""
        if writer.parts is None:            # unexpected layout: through the host
            vals = buf.download(np.float64, self.nnz)
            writer.write(vals if sub is None else vals[sub])
            return M
        sels = self._sel.get(M.handle)
        if sels is None:
            def pick(sel):
                if sub is None:
                    return None if sel is None else self.be.upload(_i32(sel))
                return self.be.upload(_i32(sub if sel is None else np.asarray(sub)[sel]))
            sels = self._sel[M.handle] = [pick(sel) for _, sel, _ in writer.parts]
        for (h, _, n), sel in zip(writer.parts, sels):
            if n:
                self.be.write_matrix(h, n, sel, buf)
        M.assemble()
        return M
