"""Linear-solver selection for DeepEarth (adaptive by default, everything overridable).

Every solve in DeepEarth goes through PETSc, so *any* PETSc option still works on the
command line / options database (e.g. -stokes_ksp_type gcr).  This module only
builds sensible defaults::

    ``solver``
        'auto'       direct below ``AUTO_DIRECT_MAX_DOFS`` unknowns (per process),
                     iterative above; iterative falls back to direct if it fails.
        'direct'     sparse LU (MUMPS) of the whole saddle-point system.
        'iterative'  Krylov (FGMRES by default) preconditioned with an upper block
                     triangular Schur-complement factorisation:
                         velocity block  ~ AMG (``velocity_pc``)
                         Schur complement ~ viscosity-weighted pressure mass matrix
                                            (``schur_pc`` on Mp(1/eta))
    ``krylov``       fgmres | gcr | gmres (any KSP type)
    ``velocity_pc``  hypre (BoomerAMG) | gmg (geometric multigrid, needs a mesh
                     hierarchy, deepearth.gmg) | gamg | ml | lu | any PC type
    ``schur_pc``     hypre (default, scalable) | jacobi | lu | any PC type (Mp < 0: no icc)
    ``velocity_its`` 0 = one AMG V-cycle per outer iteration (preonly), k > 0 =
                     k inner CG/GMRES iterations.

Notes from the benchmarks (docs/solvers.md): with a 1e6 viscosity contrast the
outer Krylov method must use modified Gram-Schmidt (classical GS loses
orthogonality and stalls at ~1e-6); with that, Schur + BoomerAMG needs 30-60
iterations independent of mesh size on SolCx, T-dependent and isoviscous boxes.
"""
AUTO_DIRECT_MAX_DOFS = 200_000

DIRECT = {'ksp_type': 'preonly', 'pc_type': 'lu', 'pc_factor_mat_solver_type': 'mumps'}

SOLVERS = ('auto', 'direct', 'iterative')


AUTO_DIRECT_MAX_DOFS_GMG = 60_000     # with a geometric-multigrid hierarchy


def choose(solver, ndof, size=1, gmg=False):
    """Resolve 'auto' to 'direct' or 'iterative' for a system of ``ndof``
    unknowns spread over ``size`` processes (``gmg``: a nested mesh hierarchy
    is available, which makes the iterative solver pay off earlier)."""
    if solver not in SOLVERS:
        raise ValueError(f'unknown linear solver {solver!r}; choose one of {SOLVERS}')
    if solver != 'auto':
        return solver
    limit = AUTO_DIRECT_MAX_DOFS_GMG if gmg else AUTO_DIRECT_MAX_DOFS
    return 'direct' if ndof / max(size, 1) <= limit else 'iterative'


def _mgs():
    """Modified Gram-Schmidt (classical GS stalls near 1e-6 at large
    viscosity contrasts).  PETSc 3.26 renamed the option."""
    from petsc4py import PETSc
    if tuple(PETSc.Sys.getVersion()[:3]) >= (3, 26, 0):
        return {'ksp_orthogonalization': 'mgs'}
    return {'ksp_gmres_modifiedgramschmidt': True}


def krylov_options(krylov='fgmres', rtol=1e-8, restart=100, max_it=2000):
    o = {'ksp_type': krylov, 'ksp_rtol': rtol, 'ksp_max_it': max_it}
    if krylov in ('fgmres', 'gmres', 'lgmres'):
        o.update(_mgs(), ksp_gmres_restart=restart)
    elif krylov == 'gcr':
        o.update(ksp_gcr_restart=restart)
    return o


def schur_options(velocity_pc='hypre', schur_pc='hypre', velocity_its=0, fact='upper',
                  detect_saddle_point=False):
    """Options (without prefix) for a PCFIELDSPLIT Schur preconditioner whose
    splits are named 'u' and 'p' (or detected from the zero pressure diagonal)."""
    o = {'pc_type': 'fieldsplit', 'pc_fieldsplit_type': 'schur',
         'pc_fieldsplit_schur_fact_type': fact, 'pc_fieldsplit_schur_precondition': 'a11'}
    if detect_saddle_point:
        o['pc_fieldsplit_detect_saddle_point'] = True
        u, p = 'fieldsplit_0_', 'fieldsplit_1_'
    else:
        u, p = 'fieldsplit_u_', 'fieldsplit_p_'
    if velocity_its:
        o.update({u + 'ksp_type': 'gmres', u + 'ksp_max_it': velocity_its, u + 'ksp_rtol': 1e-2})
    else:
        o[u + 'ksp_type'] = 'preonly'
    o[u + 'pc_type'] = 'python' if velocity_pc == 'gmg' else velocity_pc
    if velocity_pc == 'lu':
        o[u + 'pc_factor_mat_solver_type'] = 'mumps'
    o[p + 'ksp_type'] = 'preonly'
    o[p + 'pc_type'] = schur_pc
    if schur_pc == 'lu':
        o[p + 'pc_factor_mat_solver_type'] = 'mumps'
    return o


def stokes_options(solver='direct', krylov='fgmres', velocity_pc='hypre', schur_pc='hypre',
                   velocity_its=0, rtol=1e-8, schur_fact='upper'):
    """Full option dict for a Stokes saddle-point solve (resolved solver)."""
    if solver == 'direct':
        return dict(DIRECT)
    o = krylov_options(krylov, rtol)
    o.update(schur_options(velocity_pc, schur_pc, velocity_its, schur_fact))
    return o
