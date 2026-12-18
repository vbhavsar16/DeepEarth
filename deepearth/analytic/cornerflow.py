"""Batchelor (1967) corner-flow solution for an isoviscous wedge.

Coordinates: x to the right, z = depth (positive down).  The wedge corner is
at the origin, the rigid overriding plate along theta = 0 (z = 0, x > 0) and
the slab top along theta = theta0 (dipping down to the right).  The slab
surface moves away from the corner with speed U; the plate is fixed.

Stream function psi = r f(theta), f = A sin + B cos + C t sin + D t cos, with
u_r = f'(theta), u_theta = -f(theta)  (divergence free for any f).
"""
import numpy as np


def coefficients(theta0, U=1.0):
    t = theta0
    s, c = np.sin(t), np.cos(t)
    # rows: f(0)=0, f'(0)=0, f(t0)=0, f'(t0)=U
    M = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
        [s, c, t * s, t * c],
        [c, -s, s + t * c, c - t * s],
    ])
    return np.linalg.solve(M, [0.0, 0.0, 0.0, U])


def solution(x, z, theta0, U=1.0, eta=1.0):
    """Velocity (ux, uz) and pressure at points (x, z)."""
    A, B, C, D = coefficients(theta0, U)
    r = np.hypot(x, z)
    th = np.arctan2(z, x)
    s, c = np.sin(th), np.cos(th)
    f = A * s + B * c + C * th * s + D * th * c
    fp = A * c - B * s + C * (s + th * c) + D * (c - th * s)
    ur, ut = fp, -f
    ux = ur * c - ut * s
    uz = ur * s + ut * c
    # pressure from grad p = eta lap u  (verified symbolically in tests)
    p = 2.0 * eta * (C * s + D * c) / r
    return ux, uz, p
