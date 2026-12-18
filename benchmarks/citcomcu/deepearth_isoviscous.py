import sys, petsc4py; petsc4py.init(sys.argv)
from deepearth.benchmarks.freeslip_box import run
for n in [int(a) for a in sys.argv[1].split(',')]:
    r = run(n); print({k: (round(v, 4) if isinstance(v, float) and k != 'err' else v) for k, v in r.items()}, flush=True)
