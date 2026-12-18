"""Read CitcomCU binary output (one rank, cart3d) and compare velocity with the
analytic free-slip single-mode solution  T' = A sin(pi z) cos(k pi x)."""
import sys, numpy as np
head = sys.argv[1]; Ra = float(sys.argv[2]); A = float(sys.argv[3]); k = float(sys.argv[4])
f = lambda n: np.fromfile(n, dtype=np.float32)[1:].astype(float)
x, y, z = f(head + '.x.0'), f(head + '.y.0'), f(head + '.z.0')
V = f(head + '.velo.0.0').reshape(-1, 3)[:len(x)]
W = Ra * A * k**2 / (np.pi**2 * (1 + k**2)**2)
ue = -(W / k) * np.cos(np.pi * z) * np.sin(k * np.pi * x)
we = W * np.sin(np.pi * z) * np.cos(k * np.pi * x)
err = np.sqrt(np.sum((V[:, 0] - ue)**2 + V[:, 1]**2 + (V[:, 2] - we)**2) / np.sum(ue**2 + we**2))
print(f'nodes {len(x)}  vmax {np.abs(V).max():.4f} (exact {max(W, W/k):.4f})  rel nodal L2 err {err:.3e}  |vy|max {np.abs(V[:,1]).max():.2e}')
