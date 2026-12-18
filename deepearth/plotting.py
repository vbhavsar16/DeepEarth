"""Quick-look plots (matplotlib)."""
import numpy as np


def p2_to_p1_triangles(mesh):
    """Split each P2 triangle into 4 linear triangles using its 6 nodes."""
    c = mesh.cells
    return np.vstack([c[:, [0, 3, 5]], c[:, [3, 1, 4]], c[:, [5, 4, 2]], c[:, [3, 4, 5]]])


def plot_temperature(model, fname, levels=np.arange(0, 1401, 100)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    m = model.mesh
    tri = Triangulation(m.x[:, 0], m.x[:, 1], p2_to_p1_triangles(m))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    cf = ax.tricontourf(tri, model.T, levels=levels, cmap='RdYlBu_r')
    ax.tricontour(tri, model.T, levels=levels, colors='k', linewidths=0.3)
    w = model.wedge
    sel = np.arange(0, w.nv, max(1, w.nv // 400))
    ax.quiver(w.x[sel, 0], w.x[sel, 1], model.u_wedge[sel, 0], model.u_wedge[sel, 1],
              color='k', angles='xy', scale_units='xy', scale=0.25, width=0.0015)
    ax.plot([0, 400], [0, 200], 'w-', lw=1)
    ax.set_xlim(0, 400); ax.set_ylim(200, 0)
    ax.set_aspect('equal')
    ax.set_xlabel('x (km)'); ax.set_ylabel('depth (km)')
    fig.colorbar(cf, ax=ax, label='T (°C)', shrink=0.8)
    ax.set_title(f'Wilson & van Keken (2023) benchmark, case {model.case}')
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
