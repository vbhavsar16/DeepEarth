/* Compiled assembly kernels for DeepEarth (built on first use by deepearth/ckernels.py).
 *
 * Element unknown layout (same as the numpy code): [ux(nvl) | uz(nvl) | p(npl)],
 * nd = 2*nvl + npl.  Works for any velocity/pressure pair (P2-P1 triangles,
 * Q2-Q1 quadrilaterals, ...): the geometry arrives as physical basis
 * gradients dN[e][q][a][k] and weights.
 *
 * Symbolic phase (once per mesh/partition, csr_build): CSR pattern of the
 * locally owned rows and, for every element-matrix entry, its slot in the CSR
 * value array (-1 if the row belongs to another process).
 * Numeric phase (every solve): element matrices are formed and added straight
 * into the CSR value array -- no COO list, no sort, no Python loop
 * (stokes_add2 for the Stokes solver, coupled_* for the coupled solver).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef int64_t i64;

/* ---------------------------------------------------------------------------
 * Linear-time symbolic phase for elements of any size (several element
 * families at once, e.g. coupled flow cells and plain heat cells).
 *
 *   ne, eptr[ne+1], ed[eptr[ne]]  element dofs in LOCAL numbering (0..nl-1)
 *   poff[ne]                      offset of element e's (nd_e x nd_e) block in perm
 *   l2g[nl]                       global number of every local dof
 *   rowof[nl]                     my row (0..nrows-1) of a local dof, -1 if not mine
 *
 * pass 1 (cols_g == NULL): indptr[r+1] = number of distinct columns of row r.
 * pass 2: cols_g / cols_l (global / local column numbers, rows sorted by
 * global column) and perm[poff[e] + i*nd_e + j] = slot of entry (e,i,j)
 * (-1 when row ed[i] is not mine).  Duplicates are removed with a marker
 * array over the local dofs, so the cost is O(entries) plus a tiny sort of
 * each row's distinct columns; no global-size arrays (scales with MPI).
 */
static void row_entries2(i64 ne, const i64 *eptr, const i64 *ed, const i64 *rowof, i64 nrows,
                         i64 **rp_out, i64 **rk_out, i64 **re_out) {
  i64 *rp = calloc(nrows + 1, sizeof(i64));
  for (i64 k = 0; k < eptr[ne]; k++) {
    i64 r = rowof[ed[k]];
    if (r >= 0) rp[r + 1]++;
  }
  for (i64 r = 0; r < nrows; r++) rp[r + 1] += rp[r];
  i64 *fill = malloc((nrows > 0 ? nrows : 1) * sizeof(i64));
  memcpy(fill, rp, nrows * sizeof(i64));
  i64 tot = rp[nrows] > 0 ? rp[nrows] : 1;
  i64 *rk = malloc(tot * sizeof(i64)), *re = malloc(tot * sizeof(i64));
  for (i64 e = 0; e < ne; e++)
    for (i64 k = eptr[e]; k < eptr[e + 1]; k++) {
      i64 r = rowof[ed[k]];
      if (r >= 0) { rk[fill[r]] = k; re[fill[r]] = e; fill[r]++; }
    }
  free(fill);
  *rp_out = rp; *rk_out = rk; *re_out = re;
}

/* perm is int64, or int32 when perm32 != 0 (half the memory traffic; the
 * caller checks that every slot fits). */
#define PERM_SET(idx, v) do { if (perm32) ((int32_t *)perm)[idx] = (int32_t)(v); \
                              else ((i64 *)perm)[idx] = (v); } while (0)
i64 csr_build(i64 ne, const i64 *eptr, const i64 *ed, const i64 *poff, i64 nl,
              const i64 *l2g, const i64 *rowof, i64 nrows,
              i64 *indptr, i64 *cols_g, i64 *cols_l, void *perm, int perm32) {
  i64 *rp, *rk, *re;
  row_entries2(ne, eptr, ed, rowof, nrows, &rp, &rk, &re);
  i64 *mark = malloc((nl > 0 ? nl : 1) * sizeof(i64));
  i64 *slot = malloc((nl > 0 ? nl : 1) * sizeof(i64));
  for (i64 l = 0; l < nl; l++) mark[l] = -1;
  i64 maxw = 1;
  for (i64 e = 0; e < ne; e++) if (eptr[e + 1] - eptr[e] > maxw) maxw = eptr[e + 1] - eptr[e];
  i64 maxr = 0;
  for (i64 r = 0; r < nrows; r++) if (rp[r + 1] - rp[r] > maxr) maxr = rp[r + 1] - rp[r];
  i64 *bl = malloc((maxr * maxw > 0 ? maxr * maxw : 1) * sizeof(i64));
  i64 nnz = 0;
  if (!cols_g) indptr[0] = 0;
  if (cols_g && perm) {           /* entries of rows that are not mine */
    for (i64 e = 0; e < ne; e++) {
      i64 nd = eptr[e + 1] - eptr[e];
      for (i64 i = 0; i < nd; i++)
        if (rowof[ed[eptr[e] + i]] < 0)
          for (i64 j = 0; j < nd; j++) PERM_SET(poff[e] + i * nd + j, -1);
    }
  }
  for (i64 r = 0; r < nrows; r++) {
    i64 u = 0;
    for (i64 t = rp[r]; t < rp[r + 1]; t++) {
      i64 e = re[t];
      for (i64 k = eptr[e]; k < eptr[e + 1]; k++) {
        i64 l = ed[k];
        if (mark[l] != r) { mark[l] = r; bl[u++] = l; }
      }
    }
    if (!cols_g) { indptr[r + 1] = indptr[r] + u; nnz += u; continue; }
    /* insertion sort of the distinct columns by global number */
    for (i64 a = 1; a < u; a++) {
      i64 l = bl[a], g = l2g[l], b = a - 1;
      while (b >= 0 && l2g[bl[b]] > g) { bl[b + 1] = bl[b]; b--; }
      bl[b + 1] = l;
    }
    i64 s0 = indptr[r];
    for (i64 a = 0; a < u; a++) {
      cols_l[s0 + a] = bl[a];
      cols_g[s0 + a] = l2g[bl[a]];
      slot[bl[a]] = s0 + a;
    }
    if (perm)
      for (i64 t = rp[r]; t < rp[r + 1]; t++) {
        i64 e = re[t], k = rk[t], nd = eptr[e + 1] - eptr[e], i = k - eptr[e];
        const i64 o = poff[e] + i * nd;
        const i64 *ee = ed + eptr[e];
        if (perm32) { int32_t *out = (int32_t *)perm + o; for (i64 j = 0; j < nd; j++) out[j] = (int32_t)slot[ee[j]]; }
        else { i64 *out = (i64 *)perm + o; for (i64 j = 0; j < nd; j++) out[j] = slot[ee[j]]; }
      }
    nnz += u;
  }
  free(bl); free(mark); free(slot); free(rp); free(rk); free(re);
  return nnz;
}

/* Stokes system and preconditioner in one pass: the velocity block is formed
 * once and added to both; [0 B^T; B 0] goes to A only, -Mp(winv) to P only.
 * A and P share one CSR pattern (perm). */
#define STOKES_ADD2(NAME, PT) \
void NAME(i64 ne, i64 nq, i64 nvl, i64 npl, const double *dN, const double *weta, \
                 const double *wdet, const double *winv, const double *Np, \
                 const PT *perm, double *dataA, double *dataP) { \
  const i64 nd = 2 * nvl + npl, nu = 2 * nvl; \
  double *K = malloc(nd * nd * sizeof(double)); \
  double *M = malloc((npl * npl > 0 ? npl * npl : 1) * sizeof(double)); \
  for (i64 e = 0; e < ne; e++) { \
    memset(K, 0, nd * nd * sizeof(double)); \
    memset(M, 0, npl * npl * sizeof(double)); \
    for (i64 q = 0; q < nq; q++) { \
      const double *g = dN + ((e * nq + q) * nvl) * 2; \
      const double w = weta[e * nq + q], wd = wdet[e * nq + q], wi = winv[e * nq + q]; \
      for (i64 a = 0; a < nvl; a++) { \
        const double gax = w * g[2 * a], gaz = w * g[2 * a + 1]; \
        double *Kx = K + a * nd, *Kz = K + (nvl + a) * nd; \
        for (i64 b = 0; b < nvl; b++) { \
          const double gbx = g[2 * b], gbz = g[2 * b + 1]; \
          const double xx = gax * gbx, zz = gaz * gbz; \
          Kx[b] += 2 * xx + zz; \
          Kz[nvl + b] += xx + 2 * zz; \
          Kx[nvl + b] += gaz * gbx; \
          Kz[b] += gax * gbz; \
        } \
      } \
      for (i64 i = 0; i < npl; i++) { \
        const double l = -wd * Np[q * npl + i]; \
        double *Kp = K + (nu + i) * nd; \
        for (i64 b = 0; b < nvl; b++) { \
          Kp[b] += l * g[2 * b]; \
          Kp[nvl + b] += l * g[2 * b + 1]; \
        } \
        for (i64 j = 0; j < npl; j++) M[i * npl + j] -= wi * Np[q * npl + i] * Np[q * npl + j]; \
      } \
    } \
    for (i64 i = 0; i < npl; i++)            /* B^T = transpose of the pressure rows */ \
      for (i64 b = 0; b < nu; b++) K[b * nd + nu + i] = K[(nu + i) * nd + b]; \
    const PT *pe = perm + e * nd * nd; \
    for (i64 a = 0; a < nd; a++) { \
      const PT *pr = pe + a * nd; \
      if (pr[0] < 0) continue;               /* row not mine (whole row is -1) */ \
      const double *Kr = K + a * nd; \
      if (a < nu) { \
        for (i64 b = 0; b < nu; b++) { dataA[pr[b]] += Kr[b]; dataP[pr[b]] += Kr[b]; } \
        for (i64 b = nu; b < nd; b++) dataA[pr[b]] += Kr[b]; \
      } else { \
        for (i64 b = 0; b < nu; b++) dataA[pr[b]] += Kr[b]; \
        for (i64 b = nu; b < nd; b++) dataP[pr[b]] += M[(a - nu) * npl + (b - nu)]; \
      } \
    } \
  } \
  free(K); free(M); \
}
STOKES_ADD2(stokes_add2, i64)
STOKES_ADD2(stokes_add2_32, int32_t)

/* ---------------------------------------------------------------------------
 * Coupled Stokes + energy kernels (deepearth/coupled.py).  Element unknowns
 * [ux(nb) | uz(nb) | p(npl) | T(nb)], nd = 3 nb + npl; dN (ne,nq,nb,2) are the
 * physical basis gradients, NQ (nq,nb) the basis values; per-quadrature
 * coefficients carry the weight w|J|.  Strain rate vector eps = (exx, ezz,
 * gamma = 2 exz), D = diag(1, 1, 1/2).
 */

/* fields at the quadrature points: eps (ne,nq,3), edot, T, grad T, velocity */
void coupled_qp(i64 ne, i64 nq, i64 nb, const double *dN, const double *NQ,
                const double *ue, const double *Te, double *eps, double *edot,
                double *Tq, double *gT, double *vq) {
  for (i64 e = 0; e < ne; e++) {
    const double *ux = ue + e * 2 * nb, *uz = ux + nb, *T = Te + e * nb;
    for (i64 q = 0; q < nq; q++) {
      const double *g = dN + ((e * nq + q) * nb) * 2, *N = NQ + q * nb;
      double exx = 0, ezz = 0, gam = 0, t = 0, tx = 0, tz = 0, vx = 0, vz = 0;
      for (i64 a = 0; a < nb; a++) {
        const double gx = g[2 * a], gz = g[2 * a + 1];
        exx += gx * ux[a]; ezz += gz * uz[a]; gam += gz * ux[a] + gx * uz[a];
        t += N[a] * T[a]; tx += gx * T[a]; tz += gz * T[a];
        vx += N[a] * ux[a]; vz += N[a] * uz[a];
      }
      const i64 i = e * nq + q;
      eps[3 * i] = exx; eps[3 * i + 1] = ezz; eps[3 * i + 2] = gam;
      const double s = 0.5 * (exx * exx + ezz * ezz + 0.5 * gam * gam);
      edot[i] = s > 0 ? sqrt(s) : 0.0;
      Tq[i] = t; gT[2 * i] = tx; gT[2 * i + 1] = tz; vq[2 * i] = vx; vq[2 * i + 1] = vz;
    }
  }
}

/* element residual, velocity and temperature rows (pressure rows and the
 * constant coupling blocks are added by the caller):
 *   R_u[i] = sum_q 2 w eta (eps^T D B)_i
 *   R_T[a] = sum_q w k gradN_a . gradT + w rhocp N_a v . gradT          */
void coupled_res(i64 ne, i64 nq, i64 nb, i64 npl, const double *dN, const double *NQ,
                 const double *weta, const double *eps, const double *wk, const double *wrc,
                 const double *vq, const double *gT, double *R) {
  const i64 nd = 3 * nb + npl, oT = 2 * nb + npl;
  for (i64 e = 0; e < ne; e++) {
    double *Re = R + e * nd;
    for (i64 k = 0; k < nd; k++) Re[k] = 0.0;
    for (i64 q = 0; q < nq; q++) {
      const i64 i = e * nq + q;
      const double *g = dN + i * nb * 2, *N = NQ + q * nb;
      const double s = 2 * weta[i], exx = eps[3 * i], ezz = eps[3 * i + 1], h = 0.5 * eps[3 * i + 2];
      const double ax = wk[i] * gT[2 * i], az = wk[i] * gT[2 * i + 1];
      const double adv = wrc[i] * (vq[2 * i] * gT[2 * i] + vq[2 * i + 1] * gT[2 * i + 1]);
      for (i64 a = 0; a < nb; a++) {
        const double gx = g[2 * a], gz = g[2 * a + 1];
        Re[a] += s * (exx * gx + h * gz);
        Re[nb + a] += s * (ezz * gz + h * gx);
        Re[oT + a] += ax * gx + az * gz + adv * N[a];
      }
    }
  }
}

/* Jacobian (Picard or Newton) and, if dataP, the preconditioning matrix,
 * added into CSR values through perm.  The constant blocks (pressure-velocity
 * coupling, buoyancy) are added by the caller.
 *   UU  Picard 2 w eta eps(v):D eps(u); Newton adds wn g g^T (g = D B^T eps)
 *   UT  Newton: 2 wnT g N^T
 *   TU  w rhocp N_a N_b dT/dx_k
 *   TT  w k gradN.gradN + w rhocp N (v.gradN)
 *   T rows times theta, then TT += mcoef w rhocp N N (time derivative)
 *   P:  Picard UU, -winv Lp Lp^T in PP, all other blocks as in J        */
void coupled_jac(i64 ne, i64 nq, i64 nb, i64 npl, const double *dN, const double *NQ,
                 const double *LQ, const double *weta, const double *wn, const double *wnT,
                 const double *eps, const double *wk, const double *wrc, const double *vq,
                 const double *gT, const double *winv, double theta, double mcoef,
                 const i64 *perm, double *dataJ, double *dataP) {
  const i64 nd = 3 * nb + npl, nu = 2 * nb, oT = nu + npl;
  double *K = malloc(nd * nd * sizeof(double));     /* J without Newton UU   */
  double *Kn = malloc(nu * nu * sizeof(double));    /* Newton part of UU     */
  double *M = malloc((npl * npl > 0 ? npl * npl : 1) * sizeof(double));
  double *gv = malloc(nu * sizeof(double));
  for (i64 e = 0; e < ne; e++) {
    memset(K, 0, nd * nd * sizeof(double));
    memset(Kn, 0, nu * nu * sizeof(double));
    memset(M, 0, (npl * npl > 0 ? npl * npl : 1) * sizeof(double));
    for (i64 q = 0; q < nq; q++) {
      const i64 i = e * nq + q;
      const double *g = dN + i * nb * 2, *N = NQ + q * nb;
      const double w = weta[i];
      /* Picard velocity block */
      for (i64 a = 0; a < nb; a++) {
        const double gax = w * g[2 * a], gaz = w * g[2 * a + 1];
        double *Kx = K + a * nd, *Kz = K + (nb + a) * nd;
        for (i64 b = 0; b < nb; b++) {
          const double gbx = g[2 * b], gbz = g[2 * b + 1];
          const double xx = gax * gbx, zz = gaz * gbz;
          Kx[b] += 2 * xx + zz;
          Kz[nb + b] += xx + 2 * zz;
          Kx[nb + b] += gaz * gbx;
          Kz[b] += gax * gbz;
        }
      }
      if (wn || wnT) {
        const double exx = eps[3 * i], ezz = eps[3 * i + 1], h = 0.5 * eps[3 * i + 2];
        for (i64 a = 0; a < nb; a++) {
          gv[a] = exx * g[2 * a] + h * g[2 * a + 1];
          gv[nb + a] = ezz * g[2 * a + 1] + h * g[2 * a];
        }
        if (wn) {
          const double c = wn[i];
          for (i64 a = 0; a < nu; a++) {
            const double ca = c * gv[a];
            for (i64 b = 0; b < nu; b++) Kn[a * nu + b] += ca * gv[b];
          }
        }
        if (wnT) {
          const double c = 2 * wnT[i];
          for (i64 a = 0; a < nu; a++) {
            const double ca = c * gv[a];
            for (i64 b = 0; b < nb; b++) K[a * nd + oT + b] += ca * N[b];
          }
        }
      }
      /* temperature rows */
      const double ck = wk[i], cr = wrc[i];
      const double vx = vq[2 * i], vz = vq[2 * i + 1], tx = gT[2 * i], tz = gT[2 * i + 1];
      for (i64 a = 0; a < nb; a++) {
        double *KT = K + (oT + a) * nd;
        const double rNa = theta * cr * N[a], gax = theta * ck * g[2 * a], gaz = theta * ck * g[2 * a + 1];
        const double mNa = mcoef * cr * N[a];
        for (i64 b = 0; b < nb; b++) {
          const double gbx = g[2 * b], gbz = g[2 * b + 1];
          KT[b] += rNa * tx * N[b];
          KT[nb + b] += rNa * tz * N[b];
          KT[oT + b] += gax * gbx + gaz * gbz + rNa * (vx * gbx + vz * gbz) + mNa * N[b];
        }
      }
      if (dataP) {
        const double wi = winv[i];
        const double *L = LQ + q * npl;
        for (i64 a = 0; a < npl; a++)
          for (i64 b = 0; b < npl; b++) M[a * npl + b] -= wi * L[a] * L[b];
      }
    }
    const i64 *pe = perm + e * nd * nd;
    for (i64 a = 0; a < nd; a++) {
      const i64 *pr = pe + a * nd;
      const double *Kr = K + a * nd;
      if (a < nu) {
        const double *Kna = Kn + a * nu;
        for (i64 b = 0; b < nu; b++) dataJ[pr[b]] += Kr[b] + Kna[b];
        for (i64 b = oT; b < nd; b++) dataJ[pr[b]] += Kr[b];
        if (dataP) {
          for (i64 b = 0; b < nu; b++) dataP[pr[b]] += Kr[b];
          for (i64 b = oT; b < nd; b++) dataP[pr[b]] += Kr[b];
        }
      } else if (a < oT) {
        if (dataP)
          for (i64 b = nu; b < oT; b++) dataP[pr[b]] += M[(a - nu) * npl + (b - nu)];
      } else {
        for (i64 b = 0; b < nu; b++) dataJ[pr[b]] += Kr[b];
        for (i64 b = oT; b < nd; b++) dataJ[pr[b]] += Kr[b];
        if (dataP) {
          for (i64 b = 0; b < nu; b++) dataP[pr[b]] += Kr[b];
          for (i64 b = oT; b < nd; b++) dataP[pr[b]] += Kr[b];
        }
      }
    }
  }
  free(K); free(Kn); free(M); free(gv);
}

/* ---------------------------------------------------------------------------
 * Dirichlet bookkeeping on the CSR entries of my rows (ParallelStokesProblem
 * ._bc_masks): isbc[l] marks local dofs with a Dirichlet value.  An entry is
 * killed when its row or column is a Dirichlet dof, is a diagonal entry when
 * its row is one and its global column equals the row's global number, and is
 * lifted (moved to the right-hand side) when only its column is one.
 * With out == NULL only the three counts are returned (counts[0..2]).
 */
void bc_classify(i64 nrows, const int32_t *indptr, const int32_t *cols_g, const int32_t *col_loc,
                 const i64 *row_loc, const unsigned char *isbc, i64 rstart, i64 *counts,
                 i64 *kill, i64 *diag, i64 *lift, i64 *lift_rows, i64 *lift_cols) {
  i64 nk = 0, nd = 0, nl = 0;
  for (i64 r = 0; r < nrows; r++) {
    const int rb = isbc[row_loc[r]];
    for (i64 s = indptr[r]; s < indptr[r + 1]; s++) {
      const int cb = isbc[col_loc[s]];
      if (rb | cb) { if (kill) kill[nk] = s; nk++; }
      if (rb && cols_g[s] == r + rstart) { if (diag) diag[nd] = s; nd++; }
      if (cb && !rb) {
        if (lift) { lift[nl] = s; lift_rows[nl] = r; lift_cols[nl] = col_loc[s]; }
        nl++;
      }
    }
  }
  counts[0] = nk; counts[1] = nd; counts[2] = nl;
}

/* Entries of the CSR pattern whose row and column are both local dofs >= nu
 * (the pressure-pressure block): rowcount[r] per row, and with idx != NULL
 * their positions in the full value array.  Returns the number of entries. */
i64 csr_subblock(i64 nrows, const int32_t *indptr, const int32_t *col_loc, const i64 *row_loc,
                 i64 nu, i64 *rowcount, i64 *idx) {
  i64 n = 0;
  for (i64 r = 0; r < nrows; r++) {
    i64 c = 0;
    if (row_loc[r] >= nu)
      for (i64 s = indptr[r]; s < indptr[r + 1]; s++)
        if (col_loc[s] >= nu) { if (idx) idx[n + c] = s; c++; }
    if (rowcount) rowcount[r] = c;
    n += c;
  }
  return n;
}

static inline i64 bucket_of(double v, double o, double h, i64 nb) {
  double t = (v - o) / h;
  if (!(t > 0)) return 0;                 /* also NaN */
  if (t >= (double)nb) return nb - 1;
  return (i64)t;
}

/* Reference coordinates of point (px, pz) in cell e: triangles (nv = 3)
 * by the affine map x = X0 + s (X1 - X0) + t (X2 - X0); convex
 * quadrilaterals (nv = 4, s, t in [0, 1], vertices counter-clockwise) by
 * Newton on the bilinear map.  Returns 1 if the point is inside within tol
 * (and, for quadrilaterals, the map reproduces it to 1e-9 of the cell size). */
static int ref_coords(i64 nv, const double *xy, const i64 *v, double px, double pz, double tol,
                      double size, double *s_out, double *t_out) {
  const double *a = xy + 2 * v[0], *b = xy + 2 * v[1], *c = xy + 2 * v[2];
  if (nv == 3) {
    double j00 = b[0] - a[0], j01 = c[0] - a[0], j10 = b[1] - a[1], j11 = c[1] - a[1];
    double det = j00 * j11 - j01 * j10;
    double dx = px - a[0], dz = pz - a[1];
    double s = (j11 * dx - j01 * dz) / det, t = (-j10 * dx + j00 * dz) / det;
    *s_out = s; *t_out = t;
    return s >= -tol && t >= -tol && s + t <= 1.0 + tol;
  }
  const double *d = xy + 2 * v[3];
  double s = 0.5, t = 0.5, rx = 0, rz = 0;
  for (int it = 0; it < 12; it++) {
    double N0 = (1 - s) * (1 - t), N1 = s * (1 - t), N2 = s * t, N3 = (1 - s) * t;
    rx = N0 * a[0] + N1 * b[0] + N2 * c[0] + N3 * d[0] - px;
    rz = N0 * a[1] + N1 * b[1] + N2 * c[1] + N3 * d[1] - pz;
    double xs = -(1 - t) * a[0] + (1 - t) * b[0] + t * c[0] - t * d[0];
    double xt = -(1 - s) * a[0] - s * b[0] + s * c[0] + (1 - s) * d[0];
    double zs = -(1 - t) * a[1] + (1 - t) * b[1] + t * c[1] - t * d[1];
    double zt = -(1 - s) * a[1] - s * b[1] + s * c[1] + (1 - s) * d[1];
    double det = xs * zt - xt * zs;
    double ds = (zt * rx - xt * rz) / det, dt = (-zs * rx + xs * rz) / det;
    s -= ds; t -= dt;
    if (fabs(ds) < 1e-14 && fabs(dt) < 1e-14) break;
  }
  {
    double N0 = (1 - s) * (1 - t), N1 = s * (1 - t), N2 = s * t, N3 = (1 - s) * t;
    rx = N0 * a[0] + N1 * b[0] + N2 * c[0] + N3 * d[0] - px;
    rz = N0 * a[1] + N1 * b[1] + N2 * c[1] + N3 * d[1] - pz;
  }
  *s_out = s; *t_out = t;
  return s >= -tol && s <= 1 + tol && t >= -tol && t <= 1 + tol && sqrt(rx * rx + rz * rz) <= 1e-9 * size;
}

/* Point location in a mesh of straight-sided triangles (nv = 3) or convex
 * quadrilaterals (nv = 4); cells[nv e + k] index the vertices in xy.  For
 * each point: the first cell (lowest index) that contains it within tol,
 * with its reference coordinates (see ref_coords); cell = -1 if none.
 * Candidates come from a uniform bucket grid of the cells' bounding boxes
 * (about one cell per bucket).  Returns 0, or -1 if out of memory. */
i64 cell_locate(i64 nv, i64 ne, const double *xy, const i64 *cells, i64 np, const double *pts,
                double tol, i64 *cell, double *xi, double *eta) {
  double x0 = INFINITY, z0 = INFINITY, x1 = -INFINITY, z1 = -INFINITY;
  for (i64 e = 0; e < ne; e++)
    for (int k = 0; k < nv; k++) {
      const double *p = xy + 2 * cells[nv * e + k];
      if (p[0] < x0) x0 = p[0];
      if (p[0] > x1) x1 = p[0];
      if (p[1] < z0) z0 = p[1];
      if (p[1] > z1) z1 = p[1];
    }
  i64 nb = (i64)sqrt((double)(ne > 1 ? ne : 1));
  if (nb < 1) nb = 1;
  double hx = (x1 - x0) / nb, hz = (z1 - z0) / nb;
  if (!(hx > 0)) hx = 1e-300;
  if (!(hz > 0)) hz = 1e-300;
  i64 *ptr = calloc(nb * nb + 1, sizeof(i64));
  double *box = malloc(4 * (ne > 0 ? ne : 1) * sizeof(double));
  if (!ptr || !box) { free(ptr); free(box); return -1; }
  for (i64 e = 0; e < ne; e++) {
    double *r = box + 4 * e;
    r[0] = r[2] = INFINITY; r[1] = r[3] = -INFINITY;
    for (int k = 0; k < nv; k++) {
      const double *p = xy + 2 * cells[nv * e + k];
      if (p[0] < r[0]) r[0] = p[0];
      if (p[0] > r[1]) r[1] = p[0];
      if (p[1] < r[2]) r[2] = p[1];
      if (p[1] > r[3]) r[3] = p[1];
    }
    for (i64 i = bucket_of(r[0], x0, hx, nb); i <= bucket_of(r[1], x0, hx, nb); i++)
      for (i64 j = bucket_of(r[2], z0, hz, nb); j <= bucket_of(r[3], z0, hz, nb); j++) ptr[i * nb + j + 1]++;
  }
  for (i64 b = 0; b < nb * nb; b++) ptr[b + 1] += ptr[b];
  i64 *mem = malloc((ptr[nb * nb] > 0 ? ptr[nb * nb] : 1) * sizeof(i64));
  i64 *fill = malloc(nb * nb * sizeof(i64));
  if (!mem || !fill) { free(ptr); free(box); free(mem); free(fill); return -1; }
  memcpy(fill, ptr, nb * nb * sizeof(i64));
  for (i64 e = 0; e < ne; e++) {          /* cells in increasing order per bucket */
    const double *r = box + 4 * e;
    for (i64 i = bucket_of(r[0], x0, hx, nb); i <= bucket_of(r[1], x0, hx, nb); i++)
      for (i64 j = bucket_of(r[2], z0, hz, nb); j <= bucket_of(r[3], z0, hz, nb); j++)
        mem[fill[i * nb + j]++] = e;
  }
  for (i64 q = 0; q < np; q++) {
    double px = pts[2 * q], pz = pts[2 * q + 1];
    i64 b = bucket_of(px, x0, hx, nb) * nb + bucket_of(pz, z0, hz, nb);
    cell[q] = -1;
    xi[q] = eta[q] = 0.0;
    for (i64 s = ptr[b]; s < ptr[b + 1]; s++) {
      i64 e = mem[s];
      const double *r = box + 4 * e;
      double size = fmax(r[1] - r[0], r[3] - r[2]), m = 1e-9 * size;
      if (px < r[0] - m || px > r[1] + m || pz < r[2] - m || pz > r[3] + m) continue;
      double u, w;
      if (ref_coords(nv, xy, cells + nv * e, px, pz, tol, size, &u, &w)) {
        cell[q] = e; xi[q] = u; eta[q] = w;
        break;
      }
    }
  }
  free(ptr); free(box); free(mem); free(fill);
  return 0;
}

/* ---------------------------------------------------------------------------
 * Add element matrices Ke[e][i][j] (ne x nd x nd) with global dofs ed[e][i]
 * into the values of a CSR matrix whose rows hold sorted global columns
 * (serial: row r = dof r).  Binary search per row segment; no perm array, so
 * memory stays O(nnz) (3D Q2 elements have 89^2 entries each).
 */
static inline i64 find_col(const i64 *cols, i64 lo, i64 hi, i64 c) {
  while (lo < hi) { i64 m = (lo + hi) >> 1; if (cols[m] < c) lo = m + 1; else hi = m; }
  return lo;
}

void csr_add(i64 ne, i64 nd, const i64 *ed, const double *Ke, const i64 *indptr, const i64 *cols,
             double *data) {
  for (i64 e = 0; e < ne; e++) {
    const i64 *d = ed + e * nd;
    const double *K = Ke + e * nd * nd;
    for (i64 i = 0; i < nd; i++) {
      i64 r = d[i], lo = indptr[r], hi = indptr[r + 1];
      for (i64 j = 0; j < nd; j++) {
        double v = K[i * nd + j];
        if (v == 0.0) continue;
        data[find_col(cols, lo, hi, d[j])] += v;
      }
    }
  }
}
