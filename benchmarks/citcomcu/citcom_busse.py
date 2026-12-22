"""Busse et al. (1994) diagnostics of a CitcomCU cart3d run (any number of ranks):
Nu (mean -dT/dz at the top, from the Q1 temperature), Vrms (Q1 velocity, 2x2x2 Gauss),
w and T at (0, 0, 0.5) and (0, b, 0.5), for every stored step, with CitcomCU's CPU time.
usage: python citcom_busse.py out/caseA [a b]   -> one JSON line per stored step"""
import glob
import json
import re
import sys

import numpy as np

head = sys.argv[1]
a, b = (float(v) for v in sys.argv[2:4]) if len(sys.argv) > 3 else (1.0079, 0.6283)
f = lambda n: np.fromfile(n, dtype=np.float32)[1:].astype(float)
ranks = sorted(int(p.rsplit('.', 1)[1]) for p in glob.glob(head + '.x.*'))
X = np.concatenate([np.column_stack([f(f'{head}.{c}.{r}') for c in 'xyz']) for r in ranks])
xs, ys, zs = (np.unique(np.round(X[:, d], 6)) for d in range(3))
ix, iy, iz = (np.searchsorted(u, np.round(X[:, d], 6)) for d, u in enumerate((xs, ys, zs)))
cpu = {}
for line in open(head + '.log0'):
    m = re.search(r'CPU total = ([0-9.eE+-]+) .* for step (\d+) time = ([0-9.eE+-]+)', line)
    if m:
        cpu[int(m.group(2))] = (float(m.group(1)), float(m.group(3)))
steps = sorted(int(p.rsplit('.', 1)[1]) for p in glob.glob(f'{head}.temp.{ranks[0]}.*'))
gp = np.array([-1, 1]) / np.sqrt(3)
for s in steps:
    T = np.zeros((len(xs), len(ys), len(zs)))
    U = np.zeros((len(xs), len(ys), len(zs), 3))
    for r in ranks:
        n = len(f(f'{head}.x.{r}'))
        sel = slice(sum(len(f(f'{head}.x.{q}')) for q in ranks if q < r), None)
        Xr = np.column_stack([f(f'{head}.{c}.{r}') for c in 'xyz'])
        jr = [np.searchsorted(u, np.round(Xr[:, d], 6)) for d, u in enumerate((xs, ys, zs))]
        T[jr[0], jr[1], jr[2]] = f(f'{head}.temp.{r}.{s}')[:n]
        U[jr[0], jr[1], jr[2]] = f(f'{head}.velo.{r}.{s}').reshape(-1, 3)[:n]
    hx, hy, hz = np.diff(xs), np.diff(ys), np.diff(zs)
    # Nu: integral of -dT/dz over the top face of the top cell layer (bilinear: corner average)
    g = -(T[:, :, -1] - T[:, :, -2]) / hz[-1]
    gc = 0.25 * (g[:-1, :-1] + g[1:, :-1] + g[:-1, 1:] + g[1:, 1:])
    Nu = float((gc * hx[:, None] * hy[None, :]).sum() / (a * b))
    # Vrms: trilinear |u|^2 with 2x2x2 Gauss points per cell
    s2 = 0.0
    for px in gp:
        for py in gp:
            for pz in gp:
                wx, wy, wz = (0.5 * (1 - px), 0.5 * (1 + px)), (0.5 * (1 - py), 0.5 * (1 + py)), (0.5 * (1 - pz), 0.5 * (1 + pz))
                u = sum(wx[i] * wy[j] * wz[k] * U[i:len(xs) - 1 + i, j:len(ys) - 1 + j, k:len(zs) - 1 + k]
                        for i in (0, 1) for j in (0, 1) for k in (0, 1))
                s2 += ((u ** 2).sum(-1) * (hx[:, None, None] * hy[None, :, None] * hz[None, None, :]) / 8).sum()
    Vrms = float(np.sqrt(s2 / (a * b)))
    kz = int(np.argmin(np.abs(zs - 0.5)))
    out = {'step': s, 'cpu_s': cpu.get(s, (None, None))[0], 'time': cpu.get(s, (None, None))[1], 'Nu': Nu,
           'Vrms': Vrms, 'w(0,0,0.5)': float(U[0, 0, kz, 2]), 'T(0,0,0.5)': float(T[0, 0, kz]),
           'w(0,b,0.5)': float(U[0, -1, kz, 2]), 'T(0,b,0.5)': float(T[0, -1, kz])}
    print(json.dumps(out))
