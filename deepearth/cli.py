"""Command-line interface: ``deepearth run|check|params|template``.

    deepearth run model.yaml [-s section.key=value ...] [-q] [PETSc options]
    mpirun -np 4 deepearth run box.yaml               (box, solcx and solkz run in parallel)
    deepearth check model.yaml                        validate and print the full input
    deepearth params [--markdown]                     the parameter reference
    deepearth template kinematic_slab > my_model.yaml a commented starting point

PETSc options (anything starting with a single dash that DeepEarth does not know,
e.g. -stokes_ksp_monitor or -log_view) are passed to PETSc.
"""
import argparse
import os
import sys

TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates')


def _split_petsc(argv):
    """Separate PETSc options (single-dash words, and their values) from DeepEarth's own."""
    ours = {'-s', '-q', '-h'}
    mine, petsc = [], []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith('-') and not a.startswith('--') and a not in ours and len(a) > 2:
            petsc.append(a)
            if i + 1 < len(argv) and not argv[i + 1].startswith('-'):
                petsc.append(argv[i + 1])
                i += 1
        else:
            mine.append(a)
        i += 1
    return mine, petsc


def _parser():
    from . import __version__
    ap = argparse.ArgumentParser(prog='deepearth',
                                 description='DeepEarth: PETSc-based modelling of subduction zones and mantle convection.')
    ap.add_argument('--version', action='version', version=f'deepearth {__version__}')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='run a model from an input file')
    r.add_argument('input')
    r.add_argument('-s', '--set', action='append', default=[], metavar='SECTION.KEY=VALUE',
                   help='override a parameter (repeatable), e.g. -s mesh.element_size=2')
    r.add_argument('-q', '--quiet', action='store_true', help='no solver progress output')
    c = sub.add_parser('check', help='validate an input file and print it with all defaults')
    c.add_argument('input')
    c.add_argument('-s', '--set', action='append', default=[], metavar='SECTION.KEY=VALUE')
    p = sub.add_parser('params', help='print the parameter reference')
    p.add_argument('--markdown', action='store_true', help='markdown (as docs/parameters.md)')
    t = sub.add_parser('template', help='print an example input file')
    t.add_argument('model', nargs='?', default=None, help='template name (omit to list them)')
    return ap


def _templates():
    return sorted(f[:-5] for f in os.listdir(TEMPLATES) if f.endswith('.yaml'))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    mine, petsc = _split_petsc(argv)
    args = _parser().parse_args(mine)
    from . import params
    if args.cmd == 'params':
        txt = params.reference_markdown()
        sys.stdout.write(txt if args.markdown else txt.replace('`', ''))
        return 0
    if args.cmd == 'template':
        names = _templates()
        if args.model is None:
            print('templates: ' + ', '.join(names))
            return 0
        if args.model not in names:
            print(f'deepearth: no template {args.model!r}; choose one of {", ".join(names)}', file=sys.stderr)
            return 2
        with open(os.path.join(TEMPLATES, args.model + '.yaml')) as f:
            sys.stdout.write(f.read())
        return 0
    try:
        cfg = params.load(args.input, args.set)
    except params.InputError as e:
        print(f'deepearth: {e}', file=sys.stderr)
        return 2
    except OSError as e:
        print(f'deepearth: cannot read {args.input}: {e.strerror}', file=sys.stderr)
        return 2
    if args.cmd == 'check':
        import yaml
        print(f'# {args.input}: OK')
        yaml.safe_dump(cfg, sys.stdout, sort_keys=False)
        return 0
    import petsc4py
    petsc4py.init([sys.argv[0]] + petsc)
    from petsc4py import PETSc
    from . import models, output
    rank0 = PETSc.COMM_WORLD.getRank() == 0
    try:
        res = models.run(cfg, verbose=not args.quiet and rank0, argv=['deepearth'] + argv)
    except params.InputError as e:
        if rank0:
            print(f'deepearth: {e}', file=sys.stderr)
        return 2
    files = output.write(res, cfg, ['deepearth'] + argv)
    if rank0:
        print(f"\n{cfg['name']} ({cfg['model']}): done in {res.runtime:.2f} s")
        for k, v in res.diagnostics.items():
            if isinstance(v, float):
                print(f'  {k:>16} = {v:.6g}')
            elif not isinstance(v, dict):
                print(f'  {k:>16} = {v}')
        for f in files:
            print(f'  wrote {f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
