"""SolKz (smooth 1e6 viscosity variation in depth) against the analytic
solution.  Needs the GPL analytic-solution library, built from an ASPECT
checkout by benchmarks/solkz/build_solkz_lib.sh (DEEPEARTH_SOLKZ_LIB); skipped
without it.  tests/test_stokes_mms.py covers variable viscosity without it."""
import numpy as np
import pytest
from deepearth.benchmarks import solkz

pytestmark = pytest.mark.skipif(not solkz.available(), reason='SolKz library not built (DEEPEARTH_SOLKZ_LIB)')


@pytest.mark.parametrize('element', ['p2p1', 'q2q1'])
def test_solkz_rates(element):
    r = [solkz.run(n, element, solver='direct') for n in (16, 32, 64)]
    eu = np.array([x['err_u_L2'] for x in r])
    ep = np.array([x['err_p_L2'] for x in r])
    assert np.all(np.log2(eu[:-1] / eu[1:]) > 2.6)
    assert np.all(np.log2(ep[:-1] / ep[1:]) > 1.9)
    assert eu[-1] / r[-1]['u_L2'] < 2.5e-4


def test_solkz_iterative_matches_direct():
    a = solkz.run(32, solver='direct', return_solution=True)
    # 1e6 viscosity variation: a 1e-8 residual leaves ~5e-6 relative error in u
    b = solkz.run(32, solver='iterative', return_solution=True, rtol=1e-10)
    assert np.allclose(a['u'], b['u'], rtol=0, atol=1e-6 * np.abs(a['u']).max())
