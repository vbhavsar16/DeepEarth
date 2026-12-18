"""Run the Wilson & van Keken (2023) kinematic-slab benchmark and compare.

usage: python examples/run_wvk2023.py --case 1 --fm 1.0 [PETSc options]
e.g.   python examples/run_wvk2023.py --case 2 --fm 2 --nl newton -coupled_snes_monitor

Nonlinear solver (--nl): picard-newton (default), newton, picard, picard-split.
Linear solver for the coupled Jacobian (--linear): auto (default: block-direct
below 200k Stokes unknowns, else block-iterative), block-direct, direct,
block-iterative (Schur/BoomerAMG Stokes, LU heat) or iterative.  Any PETSc
option with prefix coupled_ overrides them.
"""
import argparse
import sys
import json

import petsc4py
petsc4py.init(sys.argv)

from deepearth.benchmarks.wvk2023 import KinematicSlabModel, REFERENCE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', type=int, default=1, choices=[1, 2])
    ap.add_argument('--fm', type=float, default=1.0, help='element size (km) at the coupling point')
    ap.add_argument('--json', default=None, help='write diagnostics to this file')
    ap.add_argument('--plot', default=None, help='write a temperature/velocity figure (png)')
    ap.add_argument('--nl', default='auto',
                    choices=['auto', 'picard-newton', 'newton', 'picard', 'picard-split'])
    ap.add_argument('--linear', default='auto',
                    choices=['auto', 'block-direct', 'direct', 'block-iterative', 'iterative'])
    ap.add_argument('--switch-rtol', type=float, default=1e-3,
                    help='picard-newton: switch to Newton when |F| < switch_rtol |F0|')
    ap.add_argument('--nref', type=int, default=0,
                    help='mesh at fm*2^nref with gmsh, then refine nref times with DMPlex')
    ap.add_argument('--element', default='p2p1', choices=['p2p1', 'q2q1'])
    args, _ = ap.parse_known_args()
    model = KinematicSlabModel(case=args.case, fm=args.fm, nref=args.nref, element=args.element)
    kw = {} if args.nl == 'picard-split' else dict(linear_solver=args.linear, switch_rtol=args.switch_rtol)
    d = model.run(nonlinear_solver=args.nl, **kw)
    ref = REFERENCE[args.case]
    print(f"\nCase {args.case}, fm = {args.fm} km, T dofs = {d['T_ndof']}")
    print(f"{'quantity':>10} {'this code':>10} {'reference':>10} {'diff':>8}")
    for k in ['T200_100', 'Ts', 'Tw', 'Vrms']:
        print(f'{k:>10} {d[k]:10.2f} {ref[k]:10.2f} {d[k] - ref[k]:8.2f}')
    if args.plot:
        from deepearth.plotting import plot_temperature
        plot_temperature(model, args.plot)
    if args.json:
        d.update(case=args.case, fm=args.fm, element=args.element, runtime_s=model.runtime, nonlinear_solver=args.nl,
                 nl_stats={k: v for k, v in model.nl_stats.items()})
        with open(args.json, 'w') as f:
            json.dump(d, f, indent=1)


if __name__ == '__main__':
    main()
