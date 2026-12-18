"""Verification: free-slip box driven by one temperature mode (analytic
solution; the problem used for the CitcomCU comparison).  P2 velocity should
converge at rate ~3."""
import numpy as np
from deepearth.benchmarks.freeslip_box import run


def test_freeslip_box_convergence():
    e = [run(n)['err'] for n in (8, 16, 32)]
    rates = np.log2(np.array(e[:-1]) / np.array(e[1:]))
    assert e[-1] < 1e-5
    assert rates.min() > 2.8
