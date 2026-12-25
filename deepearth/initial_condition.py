"""Initial-condition builder for dynamic subduction models (model subduction_ic).

From the input file it builds the fields a dynamic subduction model starts
from, on a 2D Cartesian section: x (km, along the surface) by depth (km,
positive down).

- temperature (deg C): a plate-cooling or half-space profile of the plates,
  bent into the slab, with an optional mantle adiabat;
- weak_zone: the weak-zone fraction A_wk, 1 inside a weak zone and 0 outside,
  with a smooth (tanh) edge.  A dynamic model turns it into a viscosity with
  eta = eta0 10^((1 - A_wk) log10(eta_eff / eta0));
- layer: 0 in the upper mantle, 1 in the lower mantle.

Geometry.  The top surface of the subducting plate is one curve: the flat
surface of the incoming plate up to the trench, then the slab top.  Every
point is projected on it, giving the arc length ell along the curve (from
the trench; negative on the incoming plate) and the signed distance n from it
(positive below, on the subducting side).  The subducting plate's cooling
profile is applied in n, so it follows the slab; the overriding plate's
profile is applied in depth.

Every field is evaluated on points, so the same description can feed any
mesh (DeepEarth's, or CitcomCU's).  The optional Gaussian smoothing works on
a tensor-product grid (``fields_on_grid``).
"""
import math

import numpy as np

SEC_PER_MYR = 1e6 * 365.25 * 24 * 3600.0       # Julian year
KM = 1e3


# ---------------------------------------------------------------------------
# Cooling profiles (normalised: 0 at the surface, 1 in the mantle)

def half_space(z_km, age_myr, diffusivity=1e-6):
    """erf(z / (2 sqrt(kappa t))): half-space cooling."""
    from scipy.special import erf
    z = np.asarray(z_km, float) * KM
    t = np.asarray(age_myr, float) * SEC_PER_MYR
    z, t = np.broadcast_arrays(z, t)
    f = np.ones(z.shape)
    m = (t > 0) & (z > 0)
    f[m] = erf(z[m] / (2.0 * np.sqrt(diffusivity * t[m])))
    f[z <= 0] = 0.0
    return f


def plate_cooling(z_km, age_myr, thickness_km, diffusivity=1e-6):
    """Plate model, base held at the mantle
    temperature at depth ``thickness_km``:

        f = z/L + (2/pi) sum_n (1/n) exp(-kappa n^2 pi^2 t / L^2) sin(n pi z / L)

    Where kappa t / L^2 < 0.01 the series and the half-space profile agree to
    far below round-off (they differ by image terms of order erfc(1/sqrt(tau))),
    so the half-space form is used there and the series needs few terms."""
    L = float(thickness_km)
    z = np.asarray(z_km, float)
    t = np.asarray(age_myr, float)
    z, t = np.broadcast_arrays(z, t)
    s = np.clip(z / L, 0.0, 1.0)
    tau = diffusivity * t * SEC_PER_MYR / (L * KM) ** 2
    f = np.empty(z.shape)
    young = tau < 0.01
    f[young] = half_space(z[young], t[young], diffusivity)
    old = ~young
    if old.any():
        so, to = s[old], tau[old]
        g = so.copy()
        nmax = int(math.ceil(math.sqrt(-math.log(1e-17) / (math.pi ** 2 * to.min())))) + 1
        for n in range(1, nmax + 1):
            g += (2.0 / (math.pi * n)) * np.exp(-to * (n * math.pi) ** 2) * np.sin(n * math.pi * so)
        f[old] = g
    f[s >= 1.0] = 1.0
    f[z <= 0.0] = 0.0
    return np.clip(f, 0.0, 1.0)


def cooling_profile(z_km, age_myr, model, thickness_km, diffusivity):
    if model == 'half_space':
        return half_space(z_km, age_myr, diffusivity)
    return plate_cooling(z_km, age_myr, thickness_km, diffusivity)


# ---------------------------------------------------------------------------
# Slab geometry

def analytic_slab(dip_deg, bending_radius, length, ds):
    """Slab top as (distance from the trench, depth) points, km: a circular arc
    of radius ``bending_radius`` from horizontal to ``dip_deg``, then straight,
    ``length`` km along the slab in all."""
    th = math.radians(dip_deg)
    R = float(bending_radius)
    arc = R * th
    s = np.linspace(0.0, length, max(2, int(math.ceil(length / ds)) + 1))
    x, d = np.empty_like(s), np.empty_like(s)
    if R > 0:
        a = s <= arc
        x[a], d[a] = R * np.sin(s[a] / R), R * (1.0 - np.cos(s[a] / R))
        xa, da = R * math.sin(th), R * (1.0 - math.cos(th))
    else:
        a = np.zeros(s.shape, bool)
        xa = da = 0.0
    b = ~a
    x[b] = xa + (s[b] - arc) * math.cos(th)
    d[b] = da + (s[b] - arc) * math.sin(th)
    return np.column_stack([x, d])


def densify(points, ds):
    """Insert points along each segment so that none is longer than ds."""
    p = np.asarray(points, float)
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        k = max(1, int(math.ceil(np.hypot(*(b - a)) / ds)))
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.vstack(out)


class SlabSurface:
    """Top surface of the subducting plate: flat from x_start to the trench,
    then the slab top given as points (distance from the trench, depth)."""

    def __init__(self, trench, slab_points, x_start, ds):
        from scipy.spatial import cKDTree
        sp = np.asarray(slab_points, float)
        if not np.allclose(sp[0], 0.0):
            raise ValueError('the slab points must start at the trench, (0, 0)')
        flat = np.column_stack([np.linspace(x_start - trench, 0.0,
                                            max(2, int(math.ceil((trench - x_start) / ds)) + 1)),
                                np.zeros(max(2, int(math.ceil((trench - x_start) / ds)) + 1))])
        v = np.vstack([flat[:-1], densify(sp, ds)])
        v[:, 0] += trench
        seg = np.diff(v, axis=0)
        ln = np.hypot(seg[:, 0], seg[:, 1])
        keep = np.concatenate([[True], ln > 1e-12])
        v = v[keep]
        seg = np.diff(v, axis=0)
        ln = np.hypot(seg[:, 0], seg[:, 1])
        self.v, self.t, self.len = v, seg / ln[:, None], ln
        s = np.concatenate([[0.0], np.cumsum(ln)])
        i0 = len(flat) - 1                       # vertex at the trench
        self.ell = s - s[i0]                      # arc length from the trench
        self.tip = v[-1]
        self.length = self.ell[-1]
        self.tree = cKDTree(v)

    def project(self, x, d):
        """(ell, n, beyond, q_depth) for points (x, d): arc length of the
        nearest point q of the curve, signed distance (positive below the
        curve), whether the point lies past the slab tip, and q's depth."""
        P = np.column_stack([np.ravel(x), np.ravel(d)])
        _, k = self.tree.query(P)
        nseg = len(self.len)
        best = np.full(len(P), np.inf)
        ell = np.zeros(len(P))
        n = np.zeros(len(P))
        qd = np.zeros(len(P))
        along = np.zeros(len(P))
        for kk in (k - 1, k):
            j = np.clip(kk, 0, nseg - 1)
            a, t, L = self.v[j], self.t[j], self.len[j]
            r = P - a
            s = np.clip((r * t).sum(1), 0.0, L)
            q = a + s[:, None] * t
            w = P - q
            dist = np.hypot(w[:, 0], w[:, 1])
            side = w[:, 0] * -t[:, 1] + w[:, 1] * t[:, 0]       # normal (-t_d, t_x) points down
            better = dist < best
            best[better] = dist[better]
            ell[better] = self.ell[j[better]] + s[better]
            n[better] = np.where(side[better] >= 0, dist[better], -dist[better])
            qd[better] = q[better, 1]
            along[better] = (w[better] * t[better]).sum(1)
        beyond = (ell >= self.length - 1e-9) & (along > 1e-9)
        return ell, n, beyond, qd


def slab_points(c, ds):
    s = c['slab']
    if s['shape'] == 'points':
        return np.asarray(s['points'], float)
    return analytic_slab(s['dip'], s['bending_radius'], s['length'], ds)


# ---------------------------------------------------------------------------
# Fields

def _step(s, w):
    """Smooth step 0 -> 1 across s = 0 with width w (tanh); a sharp step for w = 0."""
    if w <= 0:
        return (s >= 0).astype(float)
    return 0.5 * (1.0 + np.tanh(s / w))


def weakening(dist, half, wz):
    """Weak-zone fraction A at the distance ``dist`` from the middle line of a zone of half-width ``half``
    (weak_zone.profile): 1 on the line, 0 far from it."""
    if wz['profile'] == 'sigma':
        x = np.minimum(dist / half, 1.0)
        return 1.0 - x ** 2 * (3.0 - 2.0 * x)
    if wz['profile'] == 'gaussian':
        A = np.exp(-0.5 * (np.maximum(dist - half, 0.0) / half) ** 2)
        return np.where(A < 1e-6, 0.0, A)
    return _step(half - dist, wz['transition'])


def _distance(x, d, line):
    """Distance of the points (x, d) from the polyline ``line`` (n, 2)."""
    from scipy.spatial import cKDTree
    P = np.column_stack([x, d])
    a, t = line[:-1], np.diff(line, axis=0)
    L2 = (t ** 2).sum(1)
    k = cKDTree(line).query(P)[1]
    best = np.full(len(P), np.inf)
    for j in (np.maximum(k - 1, 0), np.minimum(k, len(a) - 1)):
        s = np.clip(((P - a[j]) * t[j]).sum(1) / L2[j], 0.0, 1.0)
        best = np.minimum(best, np.hypot(*(P - a[j] - s[:, None] * t[j]).T))
    return best


def interface_line(c, surface):
    """Middle line of the plate-interface weak zone: the slab top from the trench down to weak_zone.depth
    (placement above: moved up by half the thickness)."""
    wz, v = c['weak_zone'], surface.v[surface.ell >= -1e-9]
    n = int(np.searchsorted(v[:, 1], min(wz['depth'], v[-1, 1] * (1 - 1e-12))))        # the depth grows along v
    f = (min(wz['depth'], v[-1, 1]) - v[n - 1, 1]) / (v[n, 1] - v[n - 1, 1])
    v = np.vstack([v[:n], v[n - 1] + f * (v[n] - v[n - 1])])
    if wz['placement'] == 'above':
        t = np.gradient(v, axis=0)
        t /= np.hypot(*t.T)[:, None]
        v = v + 0.5 * wz['thickness'] * np.column_stack([t[:, 1], -t[:, 0]])
    return v


def trailing_edge(c, x, d):
    """Weak-zone fraction of the vertical layer at the trailing edge of the subducting plate."""
    wz = _resolve(c)
    x0, w = wz['trailing_edge_position'], wz['trailing_edge_width']
    mid, half = (0.0, w) if x0 == 0.0 else (x0 + 0.5 * w, 0.5 * w)                    # at the wall: half a zone
    return weakening(np.hypot(x - mid, np.maximum(d - wz['trailing_edge_depth'], 0.0)), half, wz)


def _resolve(c):
    """Fill the 'auto' values that depend on other parameters."""
    wz = dict(c['weak_zone'])
    if wz['trailing_edge_depth'] == 'auto':
        wz['trailing_edge_depth'] = c['thermal']['plate_thickness']
    return wz


def fields_at(c, x, d, surface=None):
    """Temperature (deg C), weak-zone fraction and layer id at points (x, d) km."""
    th, pl, dom = c['thermal'], c['plates'], c['domain']
    wz = _resolve(c)
    x, d = np.ravel(np.asarray(x, float)), np.ravel(np.asarray(d, float))
    if surface is None:
        surface = make_surface(c)
    ell, n, beyond, qd = surface.project(x, d)
    T0, Tm, g = th['surface_temperature'], th['mantle_temperature'], th['adiabat']
    model, L, kap = th['cooling_model'], th['plate_thickness'], th['diffusivity']
    trench = c['slab']['trench_position']

    # ages of the subducting plate along the curve
    age = np.full(len(x), pl['subducting_age'])
    left = pl['subducting_age_at_left']
    if left != 'none':
        xs = np.clip(trench + np.minimum(ell, 0.0), 0.0, trench)
        age = left + (pl['subducting_age'] - left) * xs / trench
    sub = (n >= 0) & ~beyond
    T = np.empty(len(x))
    # subducting side: profile in the distance below the slab top, top warmed with depth if asked
    Ttop = np.minimum(T0 + c['slab']['top_warming'] * qd[sub], Tm)
    T[sub] = Ttop + (Tm - Ttop) * cooling_profile(n[sub], age[sub], model, L, kap)
    # overriding side (and past the slab tip): profile in depth
    o = ~sub
    T[o] = T0 + (Tm - T0) * cooling_profile(d[o], pl['overriding_age'], model, L, kap)
    T += g * d

    A = np.zeros(len(x))
    if wz['interface']:
        A = weakening(_distance(x, d, interface_line(c, surface)), 0.5 * wz['thickness'], wz)
    if wz['trailing_edge']:
        A = np.maximum(A, trailing_edge(c, x, d))
    layer = (d >= dom['lower_mantle_depth']).astype(np.int64)
    return T, A, layer


def make_surface(c):
    ds = max(0.05, 0.25 * c['mesh']['fine_size'])
    return SlabSurface(c['slab']['trench_position'], slab_points(c, ds), -ds, ds)


def gaussian_smooth(F, xs, zs, sigma):
    """Separable Gaussian smoothing (width sigma) of F[i, j] = F(xs[i], zs[j])
    on a tensor-product grid with any spacing; weights renormalised near the
    edges, so a constant stays constant."""
    def W(c):
        h = np.gradient(c)
        K = np.exp(-0.5 * ((c[:, None] - c[None, :]) / sigma) ** 2) * h[None, :]
        return K / K.sum(1, keepdims=True)
    return W(xs) @ F @ W(zs).T


def fields_on_grid(c, xs, zs):
    """The fields on the tensor-product grid xs x zs (arrays indexed [i, j]),
    with the temperature smoothing of thermal.smoothing."""
    X, Z = np.meshgrid(xs, zs, indexing='ij')
    T, A, layer = fields_at(c, X, Z)
    T, A, layer = T.reshape(X.shape), A.reshape(X.shape), layer.reshape(X.shape)
    sig = c['thermal']['smoothing']
    if sig > 0:
        g = c['thermal']['adiabat']
        T = gaussian_smooth(T - g * Z, xs, zs, sig) + g * Z      # smooth the plates, keep the adiabat exact
    return T, A, layer


# ---------------------------------------------------------------------------
# Mesh

def graded_coords(length, fine, coarse, lo, hi, rate, more=()):
    """Node coordinates on [0, length]: spacing ``fine`` inside [lo, hi],
    growing by ``rate`` km per km of distance outside it, at most ``coarse``.
    ``more``: further refined intervals (fine, lo, hi)."""
    bands = ((fine, lo, hi),) + tuple(more)
    xs, x = [0.0], 0.0
    while x < length - 1e-9:
        h = min([coarse] + [f + rate * max(a - x, x - b, 0.0) for f, a, b in bands])
        x += h
        xs.append(x)
    xs = np.asarray(xs)
    if len(xs) > 2 and xs[-1] - length > 0.5 * (xs[-1] - xs[-2]):
        xs = xs[:-1]                                 # drop a near-empty last cell, stretch instead
    return xs * (length / xs[-1])


def mesh_coords(c):
    m, dom, tr = c['mesh'], c['domain'], c['slab']['trench_position']
    lo = tr - 200.0 if m['fine_x_min'] == 'auto' else m['fine_x_min']
    hi = tr + 800.0 if m['fine_x_max'] == 'auto' else m['fine_x_max']
    wz, more = c['weak_zone'], ()
    if wz['trailing_edge']:                 # a thin weak layer inside one large cell would hold the plate back
        x0, w = wz['trailing_edge_position'], wz['trailing_edge_width']
        h = w / 5.0 if m['trailing_edge_size'] == 'auto' else m['trailing_edge_size']
        more = ((h, x0, x0 + w),)
    gx = graded_coords(dom['width'], m['fine_size'], m['coarse_size'], lo, hi, m['grading_rate'], more)
    gz = graded_coords(dom['depth'], m['fine_size'], m['coarse_size'], 0.0, m['fine_depth'], m['grading_rate'])
    return gx, gz


def tensor_quad_mesh(gx, gz):
    """Q2-Q1 mesh of the tensor-product grid gx x gz (coordinates (x, depth))."""
    from .quad import Q2Mesh
    nx, nz = len(gx) - 1, len(gz) - 1
    X, Z = np.meshgrid(gx, gz, indexing='ij')
    vx = np.column_stack([X.ravel(), Z.ravel()])
    idx = np.arange((nx + 1) * (nz + 1)).reshape(nx + 1, nz + 1)
    q = np.column_stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()])
    return Q2Mesh(vx, q)


def _nearest(grid, v):
    i = np.clip(np.searchsorted(grid, v), 1, len(grid) - 1)
    return np.where(np.abs(grid[i - 1] - v) <= np.abs(grid[i] - v), i - 1, i)


def halve(g):
    """The grid with the midpoint of every cell added."""
    out = np.empty(2 * len(g) - 1)
    out[0::2], out[1::2] = g, 0.5 * (g[:-1] + g[1:])
    return out


def fields_on_mesh(c, mesh, gx, gz):
    """The fields on the nodes of the Q2 mesh of the grid gx x gz."""
    # every Q2 node is a point of the grid refined once (vertices, midpoints, centres)
    xs, zs = halve(gx), halve(gz)
    T, A, layer = fields_on_grid(c, xs, zs)
    i, j = _nearest(xs, mesh.x[:, 0]), _nearest(zs, mesh.x[:, 1])
    return {'temperature': T[i, j], 'weak_zone': A[i, j], 'layer': layer[i, j]}


def build(c):
    """Mesh and fields for a validated subduction_ic configuration:
    (mesh, gx, gz, fields dict on the mesh nodes, surface)."""
    gx, gz = mesh_coords(c)
    mesh = tensor_quad_mesh(gx, gz)
    return mesh, gx, gz, fields_on_mesh(c, mesh, gx, gz), make_surface(c)


def weak_zone_windows(c, surface):
    """[(title, x0, x1, depth)] of the plate interface and the trailing edge, for plots."""
    wz, tr, W, D = _resolve(c), c['slab']['trench_position'], c['domain']['width'], c['domain']['depth']
    out = []
    if wz['interface']:
        line = interface_line(c, surface)[-1]
        out.append(('Plate interface', max(0.0, tr - 60.0), min(W, max(tr + 200.0, line[0] + 2 * wz['thickness'])),
                    min(D, 1.5 * wz['depth'])))
    if wz['trailing_edge']:
        a, b, z = wz['trailing_edge_position'], wz['trailing_edge_width'], min(D, 1.4 * wz['trailing_edge_depth'])
        out.append(('Trailing edge of the subducting plate', max(0.0, a - 3 * b), min(W, max(a + 4 * b, a + 1.5 * z)), z))
    return out


def plot(path, c, mesh, gx, gz, fields, surface):
    """Check plot: temperature, and the weak-zone fraction at the plate interface and the trailing edge."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xs, zs = halve(gx), halve(gz)
    T, A, _ = fields_on_grid(c, xs, zs)
    W, D, tr = c['domain']['width'], c['domain']['depth'], c['slab']['trench_position']
    zd = min(D, max(400.0, 1.3 * surface.tip[1]))
    views = [(T.T, title, box) for title, box in (('Whole section', (0.0, W, D)),
                                                  ('Trench region', (max(0.0, tr - 400.0), min(W, tr + 800.0), zd)))]
    n = len(views)
    for title, x0, x1, d in weak_zone_windows(c, surface):           # finer than the mesh: the field itself
        xw, zw = np.linspace(x0, x1, 500), np.linspace(0.0, d, 300)
        A = fields_at(c, *np.meshgrid(xw, zw, indexing='ij'), surface)[1].reshape(500, 300)
        views.append((A.T, title, (x0, x1, d), xw, zw))
    fig, axs = plt.subplots(len(views), 1, figsize=(7.2, 2.9 * len(views)), layout='constrained')
    for i, (ax, (F, title, (x0, x1, d1), *grid)) in enumerate(zip(axs, views)):
        kw = dict(cmap='RdYlBu_r') if i < n else dict(cmap='magma_r', vmin=0.0, vmax=1.0)
        im = ax.pcolormesh(*(grid or (xs, zs)), F, shading='nearest', rasterized=True, **kw)
        ax.plot(*surface.v.T, color='w' if i < n else '0.4', lw=0.8, ls='--')
        ax.set(xlim=(x0, x1), ylim=(d1, 0), aspect='equal', xlabel='Distance (km)', ylabel='Depth (km)')
        ax.set_title(f'{chr(97 + i)}  {title}', loc='left', fontsize=9)
        fig.colorbar(im, ax=ax, pad=0.02, label='Temperature (\u00b0C)' if i < n else 'Weak-zone fraction A')
    fig.suptitle('Initial state. Dashed: top of the subducting plate', fontsize=9, x=0.02, ha='left')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
