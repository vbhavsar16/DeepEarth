"""Geometric multigrid for the velocity block on nested meshes.

CitcomCU's strength is geometric multigrid on structured meshes; here the same
idea is applied to the P2 (or Q2) velocity block inside DeepEarth's Schur-complement
Stokes solver, through PETSc's PCMG:

* prolongation P_l between consecutive nested meshes = the coarse basis
  evaluated at the fine nodes (exact, since the coarse space is a subspace);
* coarse operators by Galerkin projection P^T A P (PETSc computes them), so
  variable and discontinuous viscosity is handled without re-discretising;
* Chebyshev/Jacobi smoothing, direct solve on the coarsest level.

It runs as a PCPYTHON inside the 'u' split, so every other option of the Schur
solver is unchanged.  Select it with ``velocity_pc='gmg'`` on a
ParallelStokesProblem created with ``hierarchy=[coarsest, ..., finest]``.
Works on any number of MPI processes (each level is partitioned like the
fine problem).
"""
import numpy as np
from petsc4py import PETSc


def _velocity_numbering(mesh, size, rank):
    """Velocity-only global numbering (interleaved, contiguous per rank) of a
    level mesh, partitioned exactly like ParallelStokesProblem does."""
    from .parallel import rcb_partition
    npl = getattr(mesh, 'npl', 3)
    cpart = rcb_partition(mesh.x[mesh.cells[:, :npl]].mean(1), size)
    owner = np.full(mesh.nn, size, np.int64)
    np.minimum.at(owner, mesh.cells.ravel(), np.repeat(cpart, mesh.cells.shape[1]))
    cnt = np.bincount(owner, minlength=size)
    start = np.concatenate([[0], np.cumsum(2 * cnt)])
    loc = np.empty(mesh.nn, np.int64)
    for r in range(size):
        sel = np.nonzero(owner == r)[0]
        loc[sel] = np.arange(len(sel))
    num = start[owner] + 2 * loc                    # x-component; z = num + 1
    return num, int(2 * cnt[rank]), int(start[rank])


def _level(lev, size, rank):
    """(local mesh, global velocity number of every local node, owned local
    nodes, my velocity row count, my first row) of a level: a replicated
    mesh, or a deepearth.distributed.DistributedMesh."""
    if hasattr(lev, 'gnode'):                        # distributed level
        lo = int(lev.node_ranges[rank])
        nown = int(lev.node_ranges[rank + 1]) - lo
        return lev.mesh, 2 * lev.gnode, np.nonzero(lev.owned_node)[0], 2 * nown, 2 * lo
    num, nloc, start = _velocity_numbering(lev, size, rank)
    owned = np.nonzero((num >= start) & (num < start + nloc))[0]
    return lev, num, owned, nloc, start


def prolongations(hierarchy, comm):
    """PETSc interpolation matrices between consecutive levels.  Each
    process builds the rows of the fine nodes it owns, evaluating its local
    coarse mesh there (the coarse cell around an owned fine node is always
    stored locally: refinement keeps the partition)."""
    import scipy.sparse as sps
    size, rank = comm.getSize(), comm.getRank()
    levels = [_level(h, size, rank) for h in hierarchy]
    Ps = []
    for (mc, nc, _, lc, _), (mf, nf, of, lf, sf) in zip(levels[:-1], levels[1:]):
        S = mc.interpolation_matrix(mf.x[of]).tocoo()      # owned fine node <- coarse node
        r = nf[of][S.row]
        rows = np.concatenate([r, r + 1])
        cols = np.concatenate([nc[S.col], nc[S.col] + 1])
        vals = np.concatenate([S.data, S.data])
        L = sps.csr_matrix((vals, (rows - sf, cols)), shape=(lf, int(cols.max(initial=0)) + 1))
        L.sort_indices()
        P = PETSc.Mat().createAIJ(size=((lf, None), (lc, None)),
                                  csr=(L.indptr.astype(PETSc.IntType), L.indices.astype(PETSc.IntType),
                                       L.data), comm=comm)
        P.assemble()
        Ps.append(P)
    return Ps


GMG_DEFAULTS = {'pc_mg_galerkin': 'both', 'pc_mg_type': 'multiplicative', 'pc_mg_cycle_type': 'v',
                'mg_levels_ksp_type': 'chebyshev', 'mg_levels_ksp_max_it': 1,
                'mg_levels_pc_type': 'jacobi', 'mg_levels_ksp_chebyshev_esteig': '0,0.2,0,1.1',
                'mg_coarse_ksp_type': 'preonly', 'mg_coarse_pc_type': 'redundant',
                'mg_coarse_redundant_pc_type': 'lu'}


class VelocityGMG:
    """PCPYTHON context: PCMG on the velocity block."""

    def __init__(self, hierarchy, comm, prefix='stokes_gmg_', options=None, device='cpu', prolongations=None):
        """``prolongations``: prebuilt PETSc interpolation matrices between
        consecutive levels (e.g. Kronecker products on 3D boxes); default:
        built from the level meshes."""
        self.hierarchy, self.comm, self.prefix, self.device = hierarchy, comm, prefix, device
        self.options = dict(GMG_DEFAULTS, **(options or {}))
        self.Ps = None
        self._given = prolongations
        self.mg = None

    def setUp(self, pc):
        A, P = pc.getOperators()
        if self.mg is None:
            from .parallel import to_device
            Ps = self._given if self._given is not None else prolongations(self.hierarchy, self.comm)
            self.Ps = [to_device(P, self.device) for P in Ps]
            mg = PETSc.PC().create(comm=self.comm)
            mg.setOptionsPrefix(self.prefix)
            opts = PETSc.Options()
            inserted = []
            for k, v in self.options.items():
                if not opts.hasName(self.prefix + k):
                    opts.setValue(self.prefix + k, v)
                    inserted.append(self.prefix + k)
            mg.setType('mg')
            mg.setMGLevels(len(self.hierarchy))
            for l, Pl in enumerate(self.Ps, start=1):
                mg.setMGInterpolation(l, Pl)
            mg.setOperators(A, P)
            mg.setFromOptions()
            mg.setUp()
            for k in inserted:
                opts.delValue(k)
            self.mg = mg
        else:
            self.mg.setOperators(A, P)
            self.mg.setUp()

    def apply(self, pc, x, y):
        self.mg.apply(x, y)

    def destroy(self, pc=None):
        if self.mg is not None:
            self.mg.destroy()
        for P in self.Ps or []:
            P.destroy()


def structured_hierarchy(n, mesh_fn, coarsest=4):
    """[mesh(n_c), ..., mesh(n)] by halving n down to ``coarsest``."""
    ns = [n]
    while ns[-1] % 2 == 0 and ns[-1] // 2 >= coarsest:
        ns.append(ns[-1] // 2)
    return [mesh_fn(k) for k in reversed(ns)]
