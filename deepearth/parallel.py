"""MPI-parallel Stokes solve (2D).

The mesh is replicated on every process (a 2D mesh of a million cells is
~100 MB), but assembly and the linear solve are distributed:

* cells are split into ``size`` compact parts by recursive coordinate
  bisection of the cell centroids;
* every P2 node (velocity) and vertex (pressure) is owned by the lowest
  part that touches it, and the global unknowns are renumbered so each
  process owns one contiguous range [its velocities (interleaved) | its
  pressures];
* "owner computes": each process forms the element matrices of the cells
  touching its rows and keeps only its own rows, so assembly needs no
  communication, and builds its piece of a PETSc MPIAIJ matrix directly;
* the solve is any PETSc solver: parallel MUMPS ('direct') or the
  Schur-complement / BoomerAMG preconditioner ('iterative'), chosen exactly
  as in the serial StokesProblem (deepearth.solvers).

Usage is the same as StokesProblem (same BC methods, same ``solve``);
``solve`` returns the full (u, p) on every process.  Run with
``mpirun -np 4 python script.py``.
"""
import os
import time
import numpy as np
from petsc4py import PETSc
from .fem import NQ, LQ
from .stokes import StokesProblem
from . import linalg, solvers


_SCHUR_PRE_USER = linalg.SCHUR_PRE_USER


def rcb_partition(points, nparts):
    """Recursive coordinate bisection: part id (0..nparts-1) for every point,
    parts of (almost) equal size, split along the longer extent each time."""
    part = np.zeros(len(points), np.int64)

    def split(idx, first, n):
        if n == 1:
            part[idx] = first
            return
        nl = n // 2
        ext = points[idx].max(0) - points[idx].min(0)
        ax = int(np.argmax(ext))
        order = idx[np.argsort(points[idx, ax], kind='stable')]
        k = len(order) * nl // n
        split(order[:k], first, nl)
        split(order[k:], first + nl, n - nl)

    split(np.arange(len(points)), 0, nparts)
    return part


GPU_MAT_TYPES = {'cuda': 'aijcusparse', 'hip': 'aijhipsparse', 'kokkos': 'aijkokkos'}


def to_device(M, device):
    """Convert an AIJ matrix in place to the GPU type for ``device``."""
    if device and device != 'cpu':
        M.convert(GPU_MAT_TYPES[device], out=M)
    return M


class ParallelStokesProblem(StokesProblem):
    def __init__(self, mesh, comm=None, prefix='stokes_', hierarchy=None, device=None, assembly=None):
        """hierarchy : optional list of nested meshes [coarsest, ..., mesh]
        for the geometric-multigrid velocity preconditioner (velocity_pc='gmg').
        device : 'cpu' (default, or $DEEPEARTH_DEVICE), 'cuda', 'hip' or 'kokkos':
        put matrices and vectors on the GPU (needs a GPU-enabled PETSc, e.g.
        conda-forge petsc=*=cuda12_real*).
        assembly : where the element matrices are formed: 'auto' (default,
        or $DEEPEARTH_ASSEMBLY): on the GPU for device='cuda' or 'hip' when the
        GPU kernels compile (deepearth.device), else on the CPU; 'host': always on
        the CPU; 'device': on the GPU, or fail; 'emulate': the GPU code run
        on the CPU over host matrices (for testing)."""
        from .distributed import DistributedMesh
        self.dmesh = None
        if isinstance(mesh, DistributedMesh):        # distributed: local part only
            self.dmesh, mesh = mesh, mesh.mesh
        super().__init__(mesh, prefix)
        self.hierarchy = hierarchy
        self.device = device or os.environ.get('DEEPEARTH_DEVICE', 'cpu')
        if self.device not in GPU_MAT_TYPES and self.device != 'cpu':
            raise ValueError(f"device must be 'cpu' or one of {sorted(GPU_MAT_TYPES)}")
        self.assembly = assembly or os.environ.get('DEEPEARTH_ASSEMBLY', 'auto')
        if self.assembly not in ('auto', 'host', 'device', 'emulate'):
            raise ValueError("assembly must be 'auto', 'host', 'device' or 'emulate'")
        self.comm = comm or (self.dmesh.comm if self.dmesh is not None else PETSc.COMM_WORLD)
        rank, size = self.comm.getRank(), self.comm.getSize()
        self.rank, self.size = rank, size
        from .linalg import release_garbage
        release_garbage(self.comm)      # objects of earlier problems (collective, like this call)
        m = mesh
        t0 = time.perf_counter()
        if self.dmesh is not None:
            # ownership and global node / vertex numbers come from the DMPlex
            d = self.dmesh
            nn_r, nv_r = np.diff(d.node_ranges), np.diff(d.vert_ranges)
            owner = d.owner
            vowner = np.searchsorted(d.vert_ranges, d.gvert, side='right') - 1
            node_loc = d.gnode - d.node_ranges[owner]
            vert_loc = d.gvert - d.vert_ranges[vowner]
        else:
            cpart = rcb_partition(m.x[m.cells[:, :self.npl]].mean(1), size)
            # owner of every node = lowest part touching it
            owner = np.full(m.nn, size, np.int64)
            np.minimum.at(owner, m.cells.ravel(), np.repeat(cpart, m.cells.shape[1]))
            vowner = owner[:m.nv]
            nn_r = np.bincount(owner, minlength=size)
            nv_r = np.bincount(vowner, minlength=size)
            # local index of each node / vertex among those of its owner
            node_loc = np.empty(m.nn, np.int64)
            for r in range(size):
                sel = np.nonzero(owner == r)[0]
                node_loc[sel] = np.arange(len(sel))
            vert_loc = np.empty(m.nv, np.int64)
            for r in range(size):
                sel = np.nonzero(vowner == r)[0]
                vert_loc[sel] = np.arange(len(sel))
        nd_r = 2 * nn_r + nv_r
        start = np.concatenate([[0], np.cumsum(nd_r)])
        # new global numbers: velocity (interleaved) then pressure, per rank.
        # old2new maps every dof this process stores (local numbering) to its
        # global number; with a replicated mesh it is a permutation.
        self.vnew = start[owner] + 2 * node_loc                     # x-dof of node
        self.pnew = start[vowner] + 2 * nn_r[vowner] + vert_loc     # pressure dof
        self.old2new = np.concatenate([np.column_stack([self.vnew, self.vnew + 1]).ravel(), self.pnew])
        self.ndof_local = len(self.old2new)
        self.ndof = int(start[-1])                                  # global
        self.rstart, self.rend = int(start[rank]), int(start[rank + 1])
        self.nloc = self.rend - self.rstart
        self.nu_loc = 2 * int(nn_r[rank])
        # cells that touch a row of mine
        mine = owner[m.cells] == rank
        self.my_cells = np.nonzero(mine.any(axis=1))[0]
        c = m.cells[self.my_cells]
        v, pn = self.vnew[c], self.pnew[c[:, :self.npl]]
        self.edofs_new = np.hstack([v, v + 1, pn])                  # (ne_loc,15) like self.edofs
        self.t_partition = time.perf_counter() - t0
        self.is_u = PETSc.IS().createStride(self.nu_loc, self.rstart, 1, comm=self.comm)
        self.is_u.setBlockSize(2)
        self.is_p = PETSc.IS().createStride(self.nloc - self.nu_loc, self.rstart + self.nu_loc, 1,
                                            comm=self.comm)

    # ---- assembly ----------------------------------------------------------
    # Fast path (compiled kernels, deepearth/_c/kernels.c): the CSR pattern of my
    # rows and the slot of every element entry are computed once; each solve
    # then forms the element matrices in C and adds them straight into the
    # value arrays, Dirichlet rows/columns are eliminated on those arrays, and
    # the *same* PETSc matrices and KSP are refilled and reused.  Reusing the
    # KSP keeps MUMPS's symbolic analysis, and with ``pc_reuse`` the AMG
    # hierarchy too (see solve).  Without a C compiler the numpy/scipy path
    # below is used.
    def _fast(self):
        from . import ckernels
        if getattr(self, '_use_c', None) is None:
            self._use_c = ckernels.available() and not getattr(self, 'force_numpy', False)
        return self._use_c

    def _pattern(self):
        if getattr(self, '_csr', None) is None:
            from . import ckernels
            t = time.perf_counter()
            # my row of every local dof (-1: owned by another process)
            own = (self.old2new >= self.rstart) & (self.old2new < self.rend)
            rowof = np.full(self.ndof_local, -1, np.int64)
            rowof[own] = self.old2new[own] - self.rstart
            indptr, indices, col_loc, perm = ckernels.csr_build(self.edofs[self.my_cells], self.old2new, rowof,
                                                                self.nloc, perm32=True)
            # Kept for every refill, so stored compactly: one entry per nonzero
            # costs 8 bytes in _perm (per element entry), 4 + 4 in the CSR
            # columns (global, as PETSc takes them) and _col_loc (local).
            self._csr = (indptr.astype(PETSc.IntType), indices.astype(PETSc.IntType))
            del indices
            self._perm = perm
            self._nnz = len(self._csr[1])
            self._col_loc = col_loc.astype(np.int32 if self.ndof_local < 2**31 else np.int64)
            del col_loc
            row_loc = np.empty(self.nloc, np.int64)
            row_loc[rowof[own]] = np.nonzero(own)[0]
            self._row_loc = row_loc
            self.t_symbolic = time.perf_counter() - t
        return self._perm

    def _ppattern(self):
        """Entries of the CSR pattern in the pressure-pressure block (indices
        into the full CSR values), and that block's own CSR over my rows."""
        if getattr(self, '_pcsr', None) is None:
            from . import ckernels
            indptr, cols = self._csr
            fast = ckernels.csr_subblock(indptr, self._col_loc, self._row_loc, self.nu)
            Ip = np.zeros(self.nloc + 1, PETSc.IntType)
            if fast is not None:
                rc, pidx = fast
                Ip[1:] = np.cumsum(rc)
            else:
                rows = np.repeat(np.arange(self.nloc), np.diff(indptr))
                pidx = np.nonzero((self._row_loc[rows] >= self.nu) & (self._col_loc >= self.nu))[0]
                Ip[1:] = np.cumsum(np.bincount(rows[pidx], minlength=self.nloc))
            self._pidx = pidx
            self._pcsr = (Ip, np.ascontiguousarray(cols[pidx]))
        return self._pidx

    def _schur_pmat(self, vals=None, writer=None):
        """The Schur complement's preconditioning matrix (-Mp/eta on the
        pressure dofs), from the pressure-block values of P: written through
        ``vals`` (host) or ``writer(M, csr_writer)`` (device)."""
        Ip, Jp = self._pcsr
        if getattr(self, '_Pp', None) is None:
            self._fill('_Pp', np.zeros(len(Jp)), self._pcsr)
        if writer is not None:
            writer(self._Pp, self._writers['_Pp'])
        else:
            self._fill('_Pp', vals, self._pcsr)
        if getattr(self, '_Sp', None) is None:
            self._Sp = self._Pp.createSubMatrix(self.is_p, self.is_p)
        else:
            self._Pp.createSubMatrix(self.is_p, self.is_p, submat=self._Sp)
        return self._Sp

    def local_index(self, g):
        """Local dof index of global dofs ``g`` (all must be stored here)."""
        if getattr(self, '_srt', None) is None:
            self._srt = np.argsort(self.old2new, kind='stable')
        srt = self._srt
        pos = np.searchsorted(self.old2new[srt], g)
        pos = np.minimum(pos, len(srt) - 1)
        loc = srt[pos]
        if len(g) and np.any(self.old2new[loc] != g):
            raise RuntimeError('a global dof of my rows is not stored on this process')
        return loc

    def _bc_masks(self, d):
        """Dirichlet bookkeeping on the CSR entries of my rows; ``d`` are local
        dofs (ghost dofs included, so columns owned elsewhere are known)."""
        key = d.tobytes()
        cache = getattr(self, '_bcm', {})
        if key not in cache:
            from . import ckernels
            dn = self.old2new[d]
            isbc = np.zeros(self.ndof_local, bool)
            isbc[d] = True
            indptr, cols = self._csr
            own = (dn >= self.rstart) & (dn < self.rend)
            fast = ckernels.bc_classify(indptr, cols, self._col_loc, self._row_loc, isbc.view(np.uint8),
                                        self.rstart)
            if fast is not None:
                kill, diag, lift, lift_rows, lift_cols = fast
                cache[key] = dict(dn=dn, kill=kill, diag=diag, lift=lift, lift_rows=lift_rows,
                                  lift_cols=lift_cols, own=own, rows=(dn[own] - self.rstart))
                self._bcm = cache
                return cache[key]
            rows = np.repeat(np.arange(self.nloc, dtype=np.int32 if self.nloc < 2**31 else np.int64),
                             np.diff(indptr))      # row of every nonzero (not kept: 4-8 bytes per nonzero)
            rb = isbc[self._row_loc[rows]]
            cb = isbc[self._col_loc]
            own = (dn >= self.rstart) & (dn < self.rend)
            lift = np.nonzero(cb & ~rb)[0]
            cache[key] = dict(dn=dn, kill=np.nonzero(rb | cb)[0],
                              diag=np.nonzero(rb & (rows + self.rstart == cols))[0],
                              lift=lift, lift_rows=rows[lift], lift_cols=self._col_loc[lift], own=own,
                              rows=(dn[own] - self.rstart))
            del rows, rb, cb
            self._bcm = cache
        return cache[key]

    def _device_assembler(self):
        """deepearth.device.StokesDeviceAssembler for this problem, or None (host assembly)."""
        if getattr(self, '_dasm_done', False):
            return self._dasm
        self._dasm_done, self._dasm = True, None
        mode = self.assembly
        if mode == 'host' or (mode == 'auto' and self.device not in ('cuda', 'hip')):
            return None
        if mode == 'device' and self.device not in ('cuda', 'hip'):
            raise ValueError("assembly='device' needs device='cuda' or 'hip'")
        from . import device
        kind = 'host' if mode == 'emulate' else self.device
        be = device.backend(kind)
        if be is None:
            if mode == 'auto':
                return None
            raise RuntimeError(f'deepearth: {kind} assembly kernels unavailable: {device.ERRORS.get(kind)}')
        self._pattern()
        self._dasm = device.StokesDeviceAssembler(be, self)
        return self._dasm

    def _assemble_device(self, dasm, eta_q, f_q, schur_eta='harmonic'):
        """A, P on the device (element kernels on the GPU), b on the host."""
        mc = self.my_cells
        eta = np.ascontiguousarray(eta_q[mc])
        wdet = dasm.wdet_h
        if schur_eta == 'harmonic':
            winv = np.broadcast_to((wdet / eta).sum(1, keepdims=True) / wdet.sum(1, keepdims=True), eta.shape)
        else:
            winv = 1.0 / eta
        d, v = self._unique_bcs()
        bm = self._bc_masks(d)
        lift = dasm.assemble(wdet * eta, wdet * winv, bm, want_lift=bool(np.any(v != 0)))
        rhs = self._rhs(f_q, wdet)
        if lift is not None:
            vals = np.zeros(self.ndof_local)
            vals[d] = v
            rhs -= np.bincount(bm['lift_rows'], weights=lift * vals[bm['lift_cols']], minlength=self.nloc)
        rhs[bm['rows']] = v[bm['own']]
        if getattr(self, '_A', None) is None:
            self._fill('_A', np.zeros(self._nnz))            # pattern, device type, writer
        A = dasm.write(self._A, self._writers['_A'], dasm.A)
        pidx = self._ppattern()
        Sp = self._schur_pmat(writer=lambda M, w: dasm.write(M, w, dasm.P, sub=pidx))
        return A, Sp, rhs

    def _rhs(self, f_q, wdet):
        rhs = np.zeros(self.nloc)
        if f_q is not None:
            f = f_q[self.my_cells]
            Nv = self.Nv
            fe = np.concatenate([np.einsum('eq,qa,eq->ea', wdet, Nv, f[..., 0]),
                                 np.einsum('eq,qa,eq->ea', wdet, Nv, f[..., 1])], axis=1)
            r = self.edofs_new[:, :2 * self.nvl].ravel()
            keep = (r >= self.rstart) & (r < self.rend)
            rhs = np.bincount(r[keep] - self.rstart, fe.ravel()[keep], minlength=self.nloc)
        return rhs

    def _values(self, eta_q, f_q, schur_eta='harmonic'):
        """CSR values of A and P and the right-hand side (local rows)."""
        from . import ckernels
        m = self.mesh
        mc = self.my_cells
        perm = self._pattern()
        eta = np.ascontiguousarray(eta_q[mc])
        wdet = np.ascontiguousarray(m.wdet[mc])
        if schur_eta == 'harmonic':
            winv = np.broadcast_to((wdet / eta).sum(1, keepdims=True) / wdet.sum(1, keepdims=True), eta.shape)
        else:
            winv = 1.0 / eta
        winv = wdet * winv
        if getattr(self, '_dN', None) is None:
            whole = len(mc) == len(m.dNx) and np.array_equal(mc, np.arange(len(mc)))
            # all cells, in order (serial): the mesh's own array, no copy
            self._dN = np.ascontiguousarray(m.dNx) if whole else np.ascontiguousarray(m.dNx[mc])
        dN = self._dN
        Np = np.ascontiguousarray(self.Np)
        dA = np.zeros(self._nnz)
        dP = np.zeros(self._nnz)
        ckernels.stokes_add2(dN, wdet * eta, wdet, winv, Np, perm, dA, dP)
        rhs = self._rhs(f_q, wdet)
        d, v = self._unique_bcs()
        bm = self._bc_masks(d)
        vals = np.zeros(self.ndof_local)
        vals[d] = v
        k = bm['lift']
        rhs -= np.bincount(bm['lift_rows'], weights=dA[k] * vals[bm['lift_cols']], minlength=self.nloc)
        rhs[bm['rows']] = v[bm['own']]
        for dd in (dA, dP):
            dd[bm['kill']] = 0.0
            dd[bm['diag']] = 1.0
        return dA, dP, rhs

    def _fill(self, name, data, csr=None):
        I, J = self._csr if csr is None else csr
        M = getattr(self, name, None)
        if M is None:
            size = ((self.nloc, self.ndof), (self.nloc, self.ndof))
            if self.comm.getSize() == 1:
                # serial: PETSc uses our CSR arrays as its own storage (no copy,
                # no row-by-row insertion); keep them alive with the matrix
                data = np.ascontiguousarray(data, PETSc.ScalarType)
                M = PETSc.Mat().createAIJWithArrays(size, (I, J, data), comm=self.comm)
                self._owned = getattr(self, '_owned', {})
                self._owned[name] = (I, J, data)
            else:
                M = PETSc.Mat().createAIJ(size=size, csr=(I, J, data), comm=self.comm)
            M.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, True)
            M.assemble()
            to_device(M, self.device)
            setattr(self, name, M)
            self._writers = getattr(self, '_writers', {})
            self._writers[name] = linalg.CSRWriter(M, I, J, mode=getattr(self, 'fill_mode', 'auto'))
        else:
            self._writers[name].write(data)
        return M

    def _mat(self, Ke):
        """MPIAIJ block of my rows from element matrices (numpy fallback)."""
        import scipy.sparse as sps
        nd = Ke.shape[1]
        if getattr(self, '_rc', None) is None:
            ed = self.edofs_new
            rows = np.repeat(ed[:, :, None], nd, axis=2).ravel()
            cols = np.repeat(ed[:, None, :], nd, axis=1).ravel()
            keep = np.nonzero((rows >= self.rstart) & (rows < self.rend))[0]
            self._rc = (keep, rows[keep] - self.rstart, cols[keep])
        keep, r, c = self._rc
        S = sps.csr_matrix((Ke.ravel()[keep], (r, c)), shape=(self.nloc, self.ndof))
        S.sum_duplicates()
        S.sort_indices()
        A = PETSc.Mat().createAIJ(size=((self.nloc, self.ndof), (self.nloc, self.ndof)),
                                  csr=(S.indptr.astype(PETSc.IntType), S.indices.astype(PETSc.IntType),
                                       S.data), comm=self.comm)
        A.assemble()
        to_device(A, self.device)
        return A

    def assemble(self, eta_q, f_q=None, schur_eta='harmonic'):
        """Returns (A, P, b).  On the fast path A and P are the problem's own
        persistent matrices (refilled every call): do not destroy them, and P
        is only the pressure block of the preconditioning matrix (-Mp/eta on
        the pressure dofs, the Schur complement's preconditioner); the solver
        uses A for the velocity block.  The numpy path returns the full P."""
        if self._fast():
            dasm = self._device_assembler()
            if dasm is not None:
                A, P, rhs = self._assemble_device(dasm, eta_q, f_q, schur_eta)
                b = A.createVecLeft()
                b.setArray(rhs)
                return A, P, b
            dA, dP, rhs = self._values(eta_q, f_q, schur_eta)
            A = self._fill('_A', dA)
            del dA
            P = self._schur_pmat(dP[self._ppattern()])
            del dP
            b = A.createVecLeft()
            b.setArray(rhs)
            return A, P, b
        m = self.mesh
        mc = self.my_cells
        eta = eta_q[mc]
        Ke = self.element_matrices(eta, mc)
        A = self._mat(Ke)
        wdet = m.wdet[mc]
        if schur_eta == 'harmonic':
            inv = np.broadcast_to((wdet / eta).sum(1, keepdims=True) / wdet.sum(1, keepdims=True), eta.shape)
        else:
            inv = 1.0 / eta
        nu = 2 * self.nvl
        Pe = Ke.copy()
        Pe[:, nu:, :nu] = 0
        Pe[:, :nu, nu:] = 0
        Pe[:, nu:, nu:] = -np.einsum("eq,qi,qj->eij", wdet * inv, self.Np, self.Np)
        P = self._mat(Pe)
        b = A.createVecLeft()
        if f_q is not None:
            f = f_q[mc]
            fe = np.concatenate([np.einsum('eq,qa,eq->ea', wdet, self.Nv, f[..., 0]),
                                 np.einsum('eq,qa,eq->ea', wdet, self.Nv, f[..., 1])], axis=1)
            r = self.edofs_new[:, :nu].ravel()
            keep = (r >= self.rstart) & (r < self.rend)
            b.setArray(np.bincount(r[keep] - self.rstart, fe.ravel()[keep], minlength=self.nloc))
        d, v = self._unique_bcs()
        dn = self.old2new[d]
        own = (dn >= self.rstart) & (dn < self.rend)
        rows = dn[own].astype(PETSc.IntType)
        x = b.duplicate()
        x.set(0.0)
        x.setValues(rows, v[own])
        x.assemble()
        A.zeroRowsColumns(rows, diag=1.0, x=x, b=b)
        P.zeroRowsColumns(rows, diag=1.0)
        x.destroy()
        return A, P, b

    # ---- solve ---------------------------------------------------------------
    def _get_ksp(self, kind, A, P, defaults):
        """Persistent KSP per solver configuration (keeps MUMPS analysis / AMG)."""
        key = (kind, tuple(sorted((k, str(v)) for k, v in defaults.items())))
        ksps = getattr(self, '_ksps', None)
        if ksps is None:
            ksps = self._ksps = {}
        if key not in ksps:
            pctype = PETSc.Options().getString(self.prefix + 'pc_type', defaults.get('pc_type'))
            # A is also the preconditioning matrix: the velocity block of P is
            # A's, so one copy serves both; the Schur complement is
            # preconditioned with P's pressure block, Sp (= 'a11' of P).
            ksp = linalg.make_ksp(A, self.prefix, defaults)
            pc = ksp.getPC()
            user_schur = False
            if pc.getType() == 'fieldsplit':
                pc.setFieldSplitIS(('u', self.is_u), ('p', self.is_p))
                pre = PETSc.Options().getString(self.prefix + 'pc_fieldsplit_schur_precondition',
                                                defaults.get('pc_fieldsplit_schur_precondition', 'a11'))
                user_schur = pre == 'a11'
                if user_schur:
                    pc.setFieldSplitSchurPreType(_SCHUR_PRE_USER, P)
                self._attach_gmg(ksp, defaults)
            # sub-solvers read the options database during the first setup,
            # so the defaults are removed only after the first solve
            ksps[key] = dict(ksp=ksp, direct=pctype == 'lu', builds=0, base_its=None, uses=0, fresh=True,
                             user_schur=user_schur)
        return ksps[key]

    def _attach_gmg(self, ksp, defaults):
        if defaults.get('fieldsplit_u_pc_type') != 'python':
            return
        if not self.hierarchy:
            raise ValueError("velocity_pc='gmg' needs ParallelStokesProblem(..., hierarchy=[...])")
        from .gmg import VelocityGMG
        ksp.setUp()                    # creates the split KSPs (the python PC is set up lazily)
        uk = ksp.getPC().getFieldSplitSubKSP()[0]
        uk.getPC().setPythonContext(VelocityGMG(self.hierarchy, self.comm, self.prefix + 'gmg_',
                                                device=self.device))

    @staticmethod
    def _set_reuse(ksp, keep):
        """Keep (or rebuild) the preconditioner, including the AMG hierarchies
        inside a fieldsplit (each split has its own PC)."""
        pc = ksp.getPC()
        pc.setReusePreconditioner(keep)
        if pc.getType() == 'fieldsplit':
            try:
                subs = pc.getFieldSplitSubKSP()
            except PETSc.Error:          # not set up yet (first solve)
                return
            for sk in subs:
                sk.getPC().setReusePreconditioner(keep)

    def _solve(self, eta_q, f_q, options, kind, solver_kw):
        from .distributed import allreduce_max, allreduce_sum
        pins = self.bc_dofs >= self.nu
        any_pin = pins.any()
        if self.size > 1:          # with a distributed mesh only some processes hold the pin
            any_pin = allreduce_max([float(any_pin)], self.comm)[0] > 0
        saved = None
        if kind == 'iterative' and any_pin:
            saved = (self.bc_dofs, self.bc_vals)
            pin_dof, pin_val = ((self.bc_dofs[pins][-1], self.bc_vals[pins][-1]) if pins.any()
                                else (None, 0.0))
            self.bc_dofs, self.bc_vals = self.bc_dofs[~pins], self.bc_vals[~pins]
        t0 = time.perf_counter()
        try:
            A, P, b = self.assemble(eta_q, f_q)
        finally:
            if saved is not None:
                self.bc_dofs, self.bc_vals = saved
        self.t_assemble = time.perf_counter() - t0
        reuse = solver_kw.pop('pc_reuse', getattr(self, 'pc_reuse', 'never'))
        defaults = solvers.stokes_options(kind, **solver_kw)
        if options:
            defaults.update(options)
        fast = self._fast()
        if fast:
            ent = self._get_ksp(kind, A, P, defaults)
            ksp = ent['ksp']
            # Rebuild the preconditioner (AMG hierarchy) only when needed:
            #   'never'    reuse -> rebuild every solve
            #   'always'   build once, keep it
            #   'adaptive' keep it until the iteration count grows by 50 %
            #              over the count right after the last rebuild
            #   int k      rebuild every k solves
            keep = False
            if not ent['direct'] and ent['builds'] > 0:
                if reuse == 'always':
                    keep = True
                elif reuse == 'adaptive':
                    keep = ent.get('last_its', 0) <= 1.5 * max(ent['base_its'] or 1, 1) + 2
                elif isinstance(reuse, int) and reuse > 1:
                    keep = ent['uses'] % reuse != 0
            ksp.setOperators(A, A)
            if ent['user_schur']:
                ksp.getPC().setFieldSplitSchurPreType(_SCHUR_PRE_USER, P)
            self._set_reuse(ksp, keep)
        else:
            Sp = None
            # same solver as the fast path: A preconditions itself (the Schur
            # split needs its B blocks), P's pressure block the Schur complement
            ksp = linalg.make_ksp(A, self.prefix, defaults)
            pc = ksp.getPC()
            if pc.getType() == 'fieldsplit':
                pc.setFieldSplitIS(('u', self.is_u), ('p', self.is_p))
                Sp = linalg.schur_pressure_pre(pc, P, self.is_p, self.prefix, defaults)
        X = b.duplicate()
        t1 = time.perf_counter()
        try:
            ksp.solve(b, X)
            reason = ksp.getConvergedReason()
        finally:
            self.last_its = ksp.getIterationNumber()
            self.last_solver = kind
            self.t_ksp = time.perf_counter() - t1
            if not fast or ent.pop('fresh', False):
                linalg.clear_options(self.prefix, defaults)
        if fast:
            ent['uses'] += 1
            ent['last_its'] = self.last_its
            if not keep:
                ent['builds'] += 1
                ent['base_its'] = self.last_its
            self.last_pc_reused = keep
        if reason < 0:
            if fast and keep and not ent['direct']:     # stale preconditioner: rebuild once
                ksp.setOperators(A, A)
                self._set_reuse(ksp, False)
                ksp.solve(b, X)
                reason = ksp.getConvergedReason()
                ent['builds'] += 1
                ent['base_its'] = self.last_its = ksp.getIterationNumber()
            if reason < 0:
                if fast:
                    self._ksps.clear()
                raise RuntimeError(f'{self.prefix} KSP diverged, reason {reason}')
        # the dofs this process stores (all of them for a replicated mesh),
        # in local numbering
        x = self.to_local(X)
        for o in (X, b) + (() if fast else (ksp, A, P, Sp)):
            if o is not None:
                o.destroy()
        u = x[:self.nu].reshape(-1, 2)
        p = x[self.nu:]
        if saved is not None:
            own = pin_dof is not None and self.rstart <= self.old2new[pin_dof] < self.rend
            shift = (p[pin_dof - self.nu] - pin_val) if own else 0.0
            if self.size > 1:
                tot = allreduce_sum([shift, float(own)], self.comm)
                shift = tot[0] / max(tot[1], 1.0)
            p = p - shift
        return u, p

    def to_local(self, X):
        """Values of a global vector at the dofs this process stores (local order)."""
        if getattr(self, '_sct', None) is None:
            self._w = PETSc.Vec().createSeq(self.ndof_local, comm=PETSc.COMM_SELF)
            isx = PETSc.IS().createGeneral(self.old2new.astype(PETSc.IntType), comm=PETSc.COMM_SELF)
            self._sct = PETSc.Scatter().create(X, isx, self._w, None)
            isx.destroy()
        self._sct.scatter(X, self._w, addv=PETSc.InsertMode.INSERT_VALUES)
        return self._w.getArray().copy()

    def pin_pressure(self, point=(0.0, 0.0), value=0.0):
        """Fix the pressure at the mesh vertex nearest ``point`` (the same
        call on every process; ties go to the lowest global vertex)."""
        from .distributed import allreduce_max
        nv = self.mesh.nv
        gv = self.dmesh.gvert if self.dmesh is not None else np.arange(nv)
        dist = np.hypot(*(self.mesh.x[:nv] - np.asarray(point, float)).T)
        best = dist.min() if nv else np.inf
        dmin = -allreduce_max([-best], self.comm)[0] if self.size > 1 else best
        cand = gv[dist <= dmin * (1 + 1e-12) + 1e-300]
        g = -allreduce_max([-(cand.min() if len(cand) else np.inf)], self.comm)[0] if self.size > 1 \
            else cand.min()
        loc = np.nonzero(gv == g)[0]
        if len(loc):
            self.set_pressure_bc(int(loc[0]), value)

    def solve(self, eta_q, f_q=None, options=None, solver='auto', **solver_kw):
        """As StokesProblem.solve, plus ``pc_reuse`` ('never' | 'always' |
        'adaptive' | k) to keep the iterative preconditioner across solves
        (Picard iterations, time steps)."""
        if self.hierarchy and getattr(self, '_regular', None) is None:
            self._regular = solvers.is_regular(self.mesh, self.comm)
        kind = solvers.choose(solver, self.ndof, self.size, gmg=bool(self.hierarchy),
                              regular=bool(self.hierarchy) and self._regular)
        if self.device != 'cpu' and solver == 'auto':
            kind = 'iterative'                    # sparse direct solvers stay on the host
            solver_kw.setdefault('schur_pc', 'jacobi')   # Mp/eta ~ its diagonal; GPU-friendly
            if not self.hierarchy:
                solver_kw.setdefault('velocity_pc', 'gamg')
        if kind == 'iterative' and self.hierarchy and 'velocity_pc' not in solver_kw:
            solver_kw['velocity_pc'] = 'gmg'      # nested meshes given: GMG beats AMG
        if kind == 'iterative':
            try:
                return self._solve(eta_q, f_q, options, kind, dict(solver_kw))
            except RuntimeError:
                if solver != 'auto':
                    raise
                kind = 'direct'
        return self._solve(eta_q, f_q, options, kind, dict(solver_kw))

    def destroy(self):
        for n in ('_sct', '_w'):
            if getattr(self, n, None) is not None:
                getattr(self, n).destroy()
                setattr(self, n, None)
        for e in getattr(self, '_ksps', {}).values():
            e['ksp'].destroy()
        self._ksps = {}
        for n in ('_A', '_P', '_Pp', '_Sp'):
            if getattr(self, n, None) is not None:
                getattr(self, n).destroy()
                setattr(self, n, None)
