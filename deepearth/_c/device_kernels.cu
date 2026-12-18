/* Element assembly on the GPU for DeepEarth (deepearth/device.py).
 *
 * One source, three builds:
 *   nvcc  (CUDA, NVIDIA GPUs)          -> real device kernels
 *   hipcc (HIP, AMD GPUs)              -> real device kernels
 *   cc -DDEEPEARTH_HOST_EMULATION (any CPU)  -> the same element code run in plain
 *        loops over host memory; the test suite uses it to check the device
 *        arithmetic against the CPU kernels without a GPU.
 *
 * Work is split one thread per (element, local row): each thread forms one
 * row of the element matrix over the quadrature points and adds it into the
 * CSR value arrays through perm (slot of every element entry, -1 for rows
 * owned by another process) with atomic adds.  All pointers passed to the
 * deepearth_* entry points are device pointers (host pointers in the emulation).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t i64;
typedef int32_t i32;

#if defined(DEEPEARTH_HOST_EMULATION)
#  define DEEPEARTH_DEV static inline
#  define ATOMIC_ADD(p, v) (*(p) += (v))
#elif defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#  define DEEPEARTH_DEV __device__ static inline
#  define ATOMIC_ADD(p, v) atomicAdd((p), (v))
#  define devMalloc hipMalloc
#  define devFree hipFree
#  define devMemcpy hipMemcpy
#  define devMemset hipMemset
#  define devSync hipDeviceSynchronize
#  define devH2D hipMemcpyHostToDevice
#  define devD2H hipMemcpyDeviceToHost
#  define devGetLastError hipGetLastError
#else
#  include <cuda_runtime.h>
#  define DEEPEARTH_DEV __device__ static inline
#  define ATOMIC_ADD(p, v) atomicAdd((p), (v))
#  define devMalloc cudaMalloc
#  define devFree cudaFree
#  define devMemcpy cudaMemcpy
#  define devMemset cudaMemset
#  define devSync cudaDeviceSynchronize
#  define devH2D cudaMemcpyHostToDevice
#  define devD2H cudaMemcpyDeviceToHost
#  define devGetLastError cudaGetLastError
#endif

#ifdef __cplusplus
#  define DEEPEARTH_API extern "C"
#else
#  define DEEPEARTH_API
#endif

#define MAXND 64

/* ---- element code (shared by the device and the emulation builds) ------- */

/* Stokes: row a of the system matrix A = [K B^T; B 0] and of the
 * preconditioner P = [K 0; 0 -Mp(winv)].  Layout [ux(nvl) | uz(nvl) | p(npl)]. */
DEEPEARTH_DEV void stokes_row(i64 e, i64 a, i64 nq, i64 nvl, i64 npl, const double *dN,
                        const double *weta, const double *wdet, const double *winv,
                        const double *Np, const i32 *perm, double *dataA, double *dataP) {
  const i64 nd = 2 * nvl + npl, nu = 2 * nvl;
  const i32 *pr = perm + (e * nd + a) * nd;
  if (pr[0] < 0) return;                      /* row owned by another process */
  double r[MAXND];
  for (i64 b = 0; b < nd; b++) r[b] = 0.0;
  for (i64 q = 0; q < nq; q++) {
    const double *g = dN + ((e * nq + q) * nvl) * 2, *N = Np + q * npl;
    const double w = weta[e * nq + q], wd = wdet[e * nq + q];
    if (a < nvl) {                            /* ux row of node a */
      const double ax = w * g[2 * a], az = w * g[2 * a + 1];
      for (i64 b = 0; b < nvl; b++) {
        r[b] += 2 * ax * g[2 * b] + az * g[2 * b + 1];
        r[nvl + b] += az * g[2 * b];
      }
      for (i64 i = 0; i < npl; i++) r[nu + i] -= wd * N[i] * g[2 * a];
    } else if (a < nu) {                      /* uz row of node c */
      const i64 c = a - nvl;
      const double cx = w * g[2 * c], cz = w * g[2 * c + 1];
      for (i64 b = 0; b < nvl; b++) {
        r[b] += cx * g[2 * b + 1];
        r[nvl + b] += cx * g[2 * b] + 2 * cz * g[2 * b + 1];
      }
      for (i64 i = 0; i < npl; i++) r[nu + i] -= wd * N[i] * g[2 * c + 1];
    } else {                                  /* pressure row i */
      const i64 i = a - nu;
      const double l = -wd * N[i], wi = winv[e * nq + q];
      for (i64 b = 0; b < nvl; b++) {
        r[b] += l * g[2 * b];
        r[nvl + b] += l * g[2 * b + 1];
      }
      for (i64 j = 0; j < npl; j++) r[nu + j] -= wi * N[i] * N[j];
    }
  }
  if (a < nu) {
    for (i64 b = 0; b < nu; b++) { ATOMIC_ADD(dataA + pr[b], r[b]); ATOMIC_ADD(dataP + pr[b], r[b]); }
    for (i64 b = nu; b < nd; b++) ATOMIC_ADD(dataA + pr[b], r[b]);
  } else {
    for (i64 b = 0; b < nu; b++) ATOMIC_ADD(dataA + pr[b], r[b]);
    for (i64 b = nu; b < nd; b++) ATOMIC_ADD(dataP + pr[b], r[b]);
  }
}

/* ---- launchers ------------------------------------------------------------ */
#if defined(DEEPEARTH_HOST_EMULATION)

DEEPEARTH_API int deepearth_stokes(i64 ne, i64 nq, i64 nvl, i64 npl, const double *dN, const double *weta,
                       const double *wdet, const double *winv, const double *Np, const i32 *perm,
                       double *dataA, double *dataP) {
  const i64 nd = 2 * nvl + npl;
  if (nd > MAXND) return 1;
  for (i64 e = 0; e < ne; e++)
    for (i64 a = 0; a < nd; a++)
      stokes_row(e, a, nq, nvl, npl, dN, weta, wdet, winv, Np, perm, dataA, dataP);
  return 0;
}

DEEPEARTH_API int deepearth_bc(i64 nk, const i32 *kill, i64 ndg, const i32 *diag, double *data) {
  for (i64 k = 0; k < nk; k++) data[kill[k]] = 0.0;
  for (i64 k = 0; k < ndg; k++) data[diag[k]] = 1.0;
  return 0;
}

DEEPEARTH_API int deepearth_gather(i64 n, const i32 *sel, const double *src, double *dst) {
  for (i64 k = 0; k < n; k++) dst[k] = sel ? src[sel[k]] : src[k];
  return 0;
}

DEEPEARTH_API void *deepearth_malloc(i64 nbytes) { return malloc(nbytes > 0 ? nbytes : 1); }
DEEPEARTH_API int deepearth_free(void *p) { free(p); return 0; }
DEEPEARTH_API int deepearth_h2d(void *dst, const void *src, i64 nbytes) { memcpy(dst, src, nbytes); return 0; }
DEEPEARTH_API int deepearth_d2h(void *dst, const void *src, i64 nbytes) { memcpy(dst, src, nbytes); return 0; }
DEEPEARTH_API int deepearth_zero(void *p, i64 nbytes) { memset(p, 0, nbytes); return 0; }
DEEPEARTH_API int deepearth_sync(void) { return 0; }

#else

__global__ void k_stokes(i64 ne, i64 nq, i64 nvl, i64 npl, const double *dN, const double *weta,
                         const double *wdet, const double *winv, const double *Np, const i32 *perm,
                         double *dataA, double *dataP) {
  const i64 nd = 2 * nvl + npl;
  const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ne * nd) return;
  stokes_row(t / nd, t % nd, nq, nvl, npl, dN, weta, wdet, winv, Np, perm, dataA, dataP);
}

__global__ void k_bc(i64 nk, const i32 *kill, i64 ndg, const i32 *diag, double *data) {
  const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < nk) data[kill[t]] = 0.0;
}

__global__ void k_diag(i64 ndg, const i32 *diag, double *data) {
  const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < ndg) data[diag[t]] = 1.0;
}

__global__ void k_gather(i64 n, const i32 *sel, const double *src, double *dst) {
  const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) dst[t] = sel ? src[sel[t]] : src[t];
}

static int blocks(i64 n) { return (int)((n + 255) / 256); }

static int status(void) { return (int)devGetLastError(); }

DEEPEARTH_API int deepearth_stokes(i64 ne, i64 nq, i64 nvl, i64 npl, const double *dN, const double *weta,
                       const double *wdet, const double *winv, const double *Np, const i32 *perm,
                       double *dataA, double *dataP) {
  const i64 nd = 2 * nvl + npl;
  if (nd > MAXND) return 1;
  if (ne > 0)
    k_stokes<<<blocks(ne * nd), 256>>>(ne, nq, nvl, npl, dN, weta, wdet, winv, Np, perm, dataA, dataP);
  return status();
}

DEEPEARTH_API int deepearth_bc(i64 nk, const i32 *kill, i64 ndg, const i32 *diag, double *data) {
  if (nk > 0) k_bc<<<blocks(nk), 256>>>(nk, kill, ndg, diag, data);
  if (ndg > 0) k_diag<<<blocks(ndg), 256>>>(ndg, diag, data);   /* same stream: after k_bc */
  return status();
}

DEEPEARTH_API int deepearth_gather(i64 n, const i32 *sel, const double *src, double *dst) {
  if (n > 0) k_gather<<<blocks(n), 256>>>(n, sel, src, dst);
  return status();
}

DEEPEARTH_API void *deepearth_malloc(i64 nbytes) {
  void *p = NULL;
  if (devMalloc(&p, nbytes > 0 ? nbytes : 1) != 0) return NULL;
  return p;
}
DEEPEARTH_API int deepearth_free(void *p) { return (int)devFree(p); }
DEEPEARTH_API int deepearth_h2d(void *dst, const void *src, i64 nbytes) { return (int)devMemcpy(dst, src, nbytes, devH2D); }
DEEPEARTH_API int deepearth_d2h(void *dst, const void *src, i64 nbytes) { return (int)devMemcpy(dst, src, nbytes, devD2H); }
DEEPEARTH_API int deepearth_zero(void *p, i64 nbytes) { return (int)devMemset(p, 0, nbytes); }
DEEPEARTH_API int deepearth_sync(void) { return (int)devSync(); }

#endif
