"""Time-dependent coupled problems: instantaneous Stokes flow with a
time-dependent energy equation, solved fully implicitly.

Each time step solves the whole nonlinear system (velocity, pressure,
temperature) with the coupled SNES solver of deepearth.coupled, with the time
derivative of the energy equation discretised by one of::

  'bdf1'  backward Euler (first order, L-stable),
  'bdf2'  second-order backward differentiation with variable step size
          (the first step is backward Euler), the default,
  'cn'    Crank-Nicolson (theta = 1/2; second order, not L-stable).

The energy residual of a step from T_n (and T_{n-1}) to T is::

    M (a0 T + a1 T_n + a2 T_{n-1}) / dt + theta R(u, T) + (1 - theta) R(u_n, T_n)

with M the rho_cp-weighted mass matrix and R the steady residual
(conduction + advection - heating).  Because every step is a Newton solve
of the coupled system, the step size is limited by accuracy, not by
stability; ``cfl`` (the Courant number of the step, which may exceed 1)
controls it.

Checkpoints (``Checkpointer``) save everything a restart needs, by global
node number, one file per process; a restart may use any number of
processes.
"""
import glob
import json
import os
import time

import numpy as np
import scipy.sparse as sps

from .coupled import NonlinearSolveError, SteadyCoupledProblem

SCHEMES = ('bdf1', 'bdf2', 'cn')


class TransientCoupledProblem(SteadyCoupledProblem):
    """SteadyCoupledProblem with a time-dependent energy equation (same
    arguments).  Use ``step(x_n, dt)`` or the driver ``TimeStepper``."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        mesh = self.mesh
        # element mass matrices (rho_cp weighted) of flow and other cells
        Me = np.einsum('eq,qa,qb->eab', mesh.wdet * self.rhocp_q, self.NQ, self.NQ)
        self._Mw, self._Mo = Me[self.fc], Me[self.oc]
        c = mesh.cells
        nb = c.shape[1]
        self.M = sps.csr_matrix((Me.ravel(), (np.repeat(c, nb, axis=1).ravel(), np.tile(c, (1, nb)).ravel())),
                                shape=(mesh.nn, mesh.nn))
        self._data_o_steady = self.data_o
        self._tc = None
        # keep matrices, symbolic factorizations and solver objects between
        # steps (call release() to free them)
        self.persistent = True
        self.lag_preconditioner = 3

    # ---- time-discrete residual and Jacobian ---------------------------------
    def _set_step(self, dt, coeffs, T_hist, theta, x_old):
        """a0 and the history term M (a1 T_n + a2 T_{n-1}) for this step."""
        a0 = coeffs[0]
        hist = np.zeros(self.mesh.nn)
        for a, Th in zip(coeffs[1:], T_hist):
            hist += a * Th
        R_old = None
        if theta < 1.0:
            self._tc = None
            R_old = self.residual_array(x_old)[self.offT:].copy()
        self._tc = dict(dt=dt, a0=a0, Mhist=self.M @ hist, theta=theta, R_old=R_old)
        self.data_o = theta * self._data_o_steady + self.pattern.assemble_part(1, a0 / dt * self._Mo)

    def _clear_step(self):
        self._tc = None
        self.data_o = self._data_o_steady

    def residual_array(self, x, st=None):
        R = super().residual_array(x, st)
        tc = self._tc
        if tc is None:
            return R
        T = x[self.offT:]
        RT = tc['theta'] * R[self.offT:]
        if tc['R_old'] is not None:
            RT += (1.0 - tc['theta']) * tc['R_old']
        RT += (tc['a0'] * (self.M @ T) + tc['Mhist']) / tc['dt']
        free = self._Tfree
        R[self.offT:][free] = RT[free]
        return R

    def _time_coeffs(self):
        tc = self._tc
        return (1.0, 0.0) if tc is None else (tc['theta'], tc['a0'] / tc['dt'])

    def _flow_blocks(self, st, newton, schur_mass=False):
        J, P = super()._flow_blocks(st, newton, schur_mass)
        tc = self._tc
        if tc is not None:
            Tt = self.sT
            for A in (J, P) if P is not None else (J,):
                A[:, Tt, :] *= tc['theta']
                A[:, Tt, Tt] += tc['a0'] / tc['dt'] * self._Mw
        return J, P

    def _finalize_bcs(self, keep_pin=True):
        super()._finalize_bcs(keep_pin)
        free = np.ones(self.mesh.nn, bool)
        d = self._bcd[self._bcd >= self.offT] - self.offT
        free[d] = False
        self._Tfree = free

    # ---- one step -------------------------------------------------------------
    def step(self, x_n, dt, scheme='bdf2', T_prev=None, dt_prev=None, x_guess=None, **solve_kw):
        """Solve one time step of size dt from the state x_n (local [u|p|T]).
        bdf2 needs T_prev (T at the step before) and dt_prev; without them
        the step is backward Euler.  x_guess: initial guess for Newton
        (default x_n).  Returns the new state."""
        if scheme not in SCHEMES:
            raise ValueError(f'unknown time scheme {scheme!r}; choose one of {SCHEMES}')
        T_n = x_n[self.offT:]
        theta = 0.5 if scheme == 'cn' else 1.0
        if scheme == 'bdf2' and T_prev is not None and dt_prev:
            w = dt / dt_prev
            coeffs = ((1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w))
            hist = (T_n, T_prev)
        else:
            coeffs, hist = (1.0, -1.0), (T_n,)
        self._finalize_bcs()
        self._set_step(dt, coeffs, hist, theta, x_n)
        try:
            solve_kw.setdefault('method', 'newton')
            rtol = solve_kw.pop('rtol', 1e-6)
            # the tolerance is relative to the residual of the old state, so
            # a good predictor (x_guess) saves Newton steps
            if 'atol' not in solve_kw:
                solve_kw['atol'] = rtol * self.norm(self.residual_array(x_n))
            # close to a steady state that residual is tiny and the target
            # can be below round-off: also stop when the Newton update is.
            # The preconditioner (LU or multigrid set-up) is rebuilt every
            # ``lag`` Jacobians, across steps; FGMRES keeps the solves exact.
            opts = {'snes_stol': 1e-12, 'snes_lag_preconditioner': self.lag_preconditioner,
                    'snes_lag_preconditioner_persists': True}
            opts.update(solve_kw.pop('options', None) or {})
            return self.solve(x_n if x_guess is None else x_guess, rtol=0.0, options=opts, **solve_kw)
        finally:
            self._clear_step()

    # ---- helpers for step-size control -----------------------------------------
    def max_velocity_over_h(self, x):
        """max over flow cells of ``|u| / h`` (h = the cell's minimum vertex
        spacing), global over processes: dt = cfl / this."""
        u = self.split(x)[0]
        fl = self.flow
        npl = getattr(fl, 'npl', 3)
        V = fl.x[fl.cells[:, :npl]]
        h = np.min(np.linalg.norm(V - np.roll(V, 1, axis=1), axis=2), axis=1)
        if getattr(fl, 'npl', 3) == 3:      # triangle: use the smallest altitude
            a = 0.5 * np.abs((V[:, 1, 0] - V[:, 0, 0]) * (V[:, 2, 1] - V[:, 0, 1])
                             - (V[:, 2, 0] - V[:, 0, 0]) * (V[:, 1, 1] - V[:, 0, 1]))
            emax = np.max(np.linalg.norm(V - np.roll(V, 1, axis=1), axis=2), axis=1)
            h = 2 * a / emax
        speed = np.max(np.linalg.norm(u[fl.cells], axis=2), axis=1)
        local = float(np.max(speed / h)) if len(h) else 0.0
        if self.size > 1:
            from .distributed import allreduce_max
            local = float(np.max(allreduce_max(local, self.comm)))
        return local


class TimeStepper:
    """Advance a TransientCoupledProblem in time.

    ``dt = cfl * min(h / |u|)``, capped by ``dt_max`` and by ``growth`` times the
    previous step (and ``dt_initial`` for the first step).  With
    ``error_tol`` > 0 the step is also controlled by the local truncation
    error: the change of T from its linear extrapolation in time estimates
    it (max norm), and dt is scaled by 0.9 (error_tol / error)^(1/3) (BDF2,
    CN; ^(1/2) for BDF1), between 0.2x and ``growth``x; a step whose error
    exceeds 2 error_tol is repeated with the smaller dt.  A step whose
    nonlinear solve fails is repeated with dt / 4 (up to ``max_failures``
    times in a run; ``failed`` counts them).  Set cfl=inf for
    pure error control: the step then grows freely as a steady state is
    approached, so steady benchmarks need few steps.  The run stops at
    ``end_time``, after ``max_steps``, or when the state is steady:
    ``|T_{n+1} - T_n|_inf / dt`` < ``steady_tol`` (with ``steady_tol`` > 0).

    ``diagnostics(x, t)`` -> dict is called after every step and its output
    collected in ``history``; ``checkpointer`` (a Checkpointer) is called
    every ``checkpoint_every`` steps and at the end.
    """

    def __init__(self, problem, x0, scheme='bdf2', cfl=1.0, dt_initial=None, dt_max=np.inf,
                 growth=1.5, end_time=np.inf, max_steps=1000, steady_tol=0.0, diagnostics=None,
                 checkpointer=None, checkpoint_every=0, monitor=False, solve_kw=None,
                 t0=0.0, step0=0, T_prev=None, dt_prev=None, on_step=None, error_tol=0.0):
        if scheme not in SCHEMES:
            raise ValueError(f'unknown time scheme {scheme!r}; choose one of {SCHEMES}')
        self.p, self.x, self.scheme = problem, np.array(x0, float), scheme
        self.cfl, self.dt_initial, self.dt_max, self.growth = cfl, dt_initial, dt_max, growth
        self.end_time, self.max_steps, self.steady_tol = end_time, max_steps, steady_tol
        self.diagnostics, self.checkpointer, self.checkpoint_every = diagnostics, checkpointer, checkpoint_every
        self.monitor, self.solve_kw = monitor, dict(solve_kw or {})
        self.t, self.n = t0, step0
        self.T_prev, self.dt_prev = T_prev, dt_prev
        self.on_step = on_step
        self.error_tol = error_tol
        self._dt_next = None
        self.history = []
        self.max_failures = 50            # nonlinear failures (each retried with dt / 4) before giving up
        self.failed = 0
        self.rejected = 0
        self.reason = None
        self.x_prev = None

    def _next_dt(self):
        r = self.p.max_velocity_over_h(self.x)
        dt = self.cfl / r if (r > 0 and np.isfinite(self.cfl)) else np.inf
        if self._dt_next is not None:
            dt = min(dt, self._dt_next)
        if self.dt_prev:
            dt = min(dt, self.growth * self.dt_prev)
        elif self.dt_initial:
            dt = min(dt, self.dt_initial)
        dt = min(dt, self.dt_max, self.end_time - self.t)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('cannot choose a time step: give dt_initial or dt_max (no flow yet?)')
        return dt

    def _norm_inf(self, a):
        v = float(np.max(np.abs(a))) if len(a) else 0.0
        if self.p.size > 1:
            from .distributed import allreduce_max
            v = float(np.max(allreduce_max(v, self.p.comm)))
        return v

    def run(self):
        p = self.p
        t_wall = time.perf_counter()
        while True:
            if self.n >= self.max_steps:
                self.reason = 'max_steps'
                break
            if self.t >= self.end_time * (1 - 1e-12):
                self.reason = 'end_time'
                break
            dt = self._next_dt()
            T_n = self.x[p.offT:].copy()
            while True:
                guess = None
                if self.x_prev is not None and self.dt_prev:       # linear extrapolation in time
                    guess = self.x + (dt / self.dt_prev) * (self.x - self.x_prev)
                try:
                    x_new = p.step(self.x, dt, self.scheme, T_prev=self.T_prev, dt_prev=self.dt_prev,
                                   x_guess=guess, **self.solve_kw)
                except NonlinearSolveError:
                    # a step too large for Newton (e.g. a strongly
                    # temperature-dependent viscosity): repeat it 4x smaller
                    self.failed = getattr(self, 'failed', 0) + 1
                    if dt <= 1e-12 * max(self.t, 1.0) or self.failed > self.max_failures:
                        raise
                    if self.monitor and p.rank == 0:
                        print(f'  step {self.n + 1}: nonlinear solve failed at dt = {dt:.3e}; '
                              f'repeating with dt = {dt / 4:.3e}', flush=True)
                    dt = dt / 4
                    self._dt_next = dt
                    continue
                if not (self.error_tol > 0 and guess is not None):
                    break
                err = dt / (dt + self.dt_prev) * self._norm_inf(x_new[p.offT:] - guess[p.offT:])
                order = 1 if self.scheme == 'bdf1' else 2
                fac = 0.9 * (self.error_tol / max(err, 1e-300)) ** (1.0 / (order + 1))
                self._dt_next = dt * min(self.growth, max(0.2, fac))
                if err <= 2 * self.error_tol or dt <= 1e-12 * max(self.t, 1.0):
                    break
                dt = self._dt_next                                  # reject: repeat smaller
                self.rejected += 1
            self.x_prev = self.x
            self.T_prev, self.dt_prev = T_n, dt
            self.x = x_new
            self.t += dt
            self.n += 1
            rate = self._norm_inf(self.x[p.offT:] - T_n) / dt
            rec = dict(step=self.n, time=self.t, dt=dt, dT_dt=rate,
                       newton_its=int(p.stats.get('its', 0)), lin_its=int(p.stats.get('lin_its', 0)))
            if self.diagnostics is not None:
                rec.update(self.diagnostics(self.x, self.t))
            self.history.append(rec)
            if self.monitor and p.rank == 0:
                extra = ' '.join(f'{k}={v:.6g}' for k, v in rec.items()
                                 if k not in ('step', 'time', 'dt', 'dT_dt', 'newton_its', 'lin_its')
                                 and isinstance(v, float))
                print(f'  step {self.n:5d}  t = {self.t:.6e}  dt = {dt:.3e}  |dT/dt| = {rate:.3e}  '
                      f'its = {rec["newton_its"]}  {extra}', flush=True)
            if self.on_step is not None:
                self.on_step(self)
            if self.checkpointer is not None and self.checkpoint_every and self.n % self.checkpoint_every == 0:
                self.checkpointer.save(self)
            if self.steady_tol > 0 and rate < self.steady_tol:
                self.reason = 'steady'
                break
        if self.checkpointer is not None:
            self.checkpointer.save(self)
        p.release()
        self.wall_time = time.perf_counter() - t_wall
        return self.x


class Checkpointer:
    """Restart files: ``<prefix>_<step>_pNNNN.npz`` (one per process) and
    ``<prefix>_<step>.json`` (written last, so a checkpoint whose index exists
    is complete).  Each process stores the nodes it owns with their
    coordinates: velocity at flow nodes, pressure at flow vertices,
    temperature (now and the step before, for BDF2) at mesh nodes.  A restart
    matches nodes by position, so it may use any number of processes and any
    partitioning (serial or distributed) of the same mesh.  ``keep``
    checkpoints are kept (older ones are deleted)."""

    def __init__(self, problem, prefix, keep=2, meta=None):
        self.p, self.prefix, self.keep, self.meta = problem, prefix, keep, dict(meta or {})
        d = os.path.dirname(os.path.abspath(prefix))
        if problem.rank == 0:
            os.makedirs(d, exist_ok=True)
        if problem.size > 1:
            problem.comm.barrier()

    def _owned(self):
        p = self.p
        if p.dist is None:
            return np.ones(p.flow.nn, bool), np.ones(p.flow.nv, bool), np.ones(p.mesh.nn, bool)
        own = p.dist.owned_node
        return own[p._fnode], own[p._fnode[:p.flow.nv]], own

    def save(self, stepper):
        p = self.p
        u, pr, T = p.split(stepper.x)
        on, ov, om = self._owned()
        Tp = stepper.T_prev if stepper.T_prev is not None else T
        if stepper.x_prev is not None:          # the previous state (time predictor)
            up, pp, _ = p.split(stepper.x_prev)
        else:
            up, pp = u, pr
        xf, xm = p.flow.x, p.mesh.x
        name = f'{self.prefix}_{stepper.n:06d}'
        piece = f'{name}_p{p.rank:04d}.npz'
        tmp = piece + '.tmp.npz'
        np.savez(tmp, u_x=xf[on], u=u[on], u_prev=up[on], p_x=xf[:p.flow.nv][ov], p=pr[ov], p_prev=pp[ov],
                 T_x=xm[om], T=T[om], T_prev=Tp[om])
        os.replace(tmp, piece)
        if p.size > 1:
            p.comm.barrier()
        if p.rank == 0:
            info = dict(self.meta, step=stepper.n, time=stepper.t, dt_prev=stepper.dt_prev,
                        dt_next=stepper._dt_next, has_x_prev=stepper.x_prev is not None,
                        scheme=stepper.scheme, processes=p.size, has_T_prev=stepper.T_prev is not None,
                        pieces=[os.path.basename(f'{name}_p{r:04d}.npz') for r in range(p.size)],
                        history=stepper.history[-1:] if stepper.history else [])
            with open(name + '.json.tmp', 'w') as f:
                json.dump(info, f, indent=1, default=float)
            os.replace(name + '.json.tmp', name + '.json')
            self._prune()
        if p.size > 1:
            p.comm.barrier()
        return name + '.json'

    def _prune(self):
        idx = sorted(glob.glob(f'{self.prefix}_[0-9][0-9][0-9][0-9][0-9][0-9].json'))
        for old in idx[:-self.keep] if self.keep else []:
            base = old[:-5]
            for f in glob.glob(base + '_p[0-9][0-9][0-9][0-9].npz'):
                os.remove(f)
            os.remove(old)

    @staticmethod
    def latest(prefix):
        """Index file of the newest complete checkpoint with this prefix (or None)."""
        idx = sorted(glob.glob(f'{prefix}_[0-9][0-9][0-9][0-9][0-9][0-9].json'))
        return idx[-1] if idx else None

    def load(self, path):
        """(x, info, T_prev) on this process's local dofs from a checkpoint index."""
        from scipy.spatial import cKDTree
        p = self.p
        with open(path) as f:
            info = json.load(f)
        d = os.path.dirname(os.path.abspath(path))
        parts = [np.load(os.path.join(d, q)) for q in info['pieces']]

        def pick(key, xkey, pts, *more):
            X = np.concatenate([q[xkey] for q in parts])
            scale = max(float(np.ptp(X)) if len(X) else 1.0, 1e-300)
            dist, idx = cKDTree(X).query(pts)
            if len(pts) and np.max(dist) > 1e-9 * scale:
                raise ValueError(f'checkpoint {path} does not match this mesh '
                                 f'(a node is {np.max(dist):.3g} from the nearest saved one)')
            return [np.concatenate([q[k] for q in parts])[idx] for k in (key,) + more]
        u, up = pick('u', 'u_x', p.flow.x, 'u_prev')
        pr, pp = pick('p', 'p_x', p.flow.x[:p.flow.nv], 'p_prev')
        T, Tp = pick('T', 'T_x', p.mesh.x, 'T_prev')
        x = np.concatenate([u.ravel(), pr, T])
        self.x_prev = np.concatenate([up.ravel(), pp, Tp]) if info.get('has_x_prev') else None
        return x, info, (Tp if info.get('has_T_prev') else None)

    def resume(self, path, **stepper_kw):
        """A TimeStepper that continues from a checkpoint (same scheme unless
        given)."""
        x, info, T_prev = self.load(path)
        stepper_kw.setdefault('scheme', info['scheme'])
        ts = TimeStepper(self.p, x, t0=info['time'], step0=info['step'], T_prev=T_prev,
                         dt_prev=info['dt_prev'], checkpointer=self, **stepper_kw)
        ts.x_prev, ts._dt_next = self.x_prev, info.get('dt_next')
        return ts
