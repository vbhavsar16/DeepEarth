"""Validation: Wilson & van Keken (2023) benchmark, case 1 (isoviscous), coarse mesh.

Coarse (fm = 2 km) so it runs in a few seconds; finer meshes are run by
examples/run_wvk2023.py.  Tolerances are set from the spread between the
published codes (TerraFERMA vs Sepran differ by up to ~2 C at fm = 2).
"""
from deepearth.benchmarks.wvk2023 import KinematicSlabModel, REFERENCE


def test_case1_coarse():
    d = KinematicSlabModel(case=1, fm=2.0, verbose=False).run()
    ref = REFERENCE[1]
    assert abs(d['T200_100'] - ref['T200_100']) < 1.0
    assert abs(d['Ts'] - ref['Ts']) < 1.0
    assert abs(d['Tw'] - ref['Tw']) < 1.0
    assert abs(d['Vrms'] - ref['Vrms']) < 0.1
