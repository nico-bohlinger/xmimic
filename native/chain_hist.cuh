// The cotangent H of the history that step k - 1 hands on: from the policy's inputs at step k (DZ) and, one observation further, from what step k handed on
// itself (H1, scaled by S1). N = its squared norm + NC, the whole of what step k - 1 has to clip. One row per block of 128 threads.
// With the body coordinates (see.cuh) a fifth warp: DO = the cotangent of the newest observation from them (its first NW numbers), from the state X before step k,
// the noise of step k - 1 and goal frame 1. Not added to H: the clip counts the two apart, as the step in fast.py does, which hands on the observation beside the history.
extern "C" __global__ void xmc_hist_bwd(const u16* __restrict__ DZ, const u16* __restrict__ H1, const float* __restrict__ S1, const float* NC,
                                        SEE(const float* __restrict__ X) SEE(const float* __restrict__ NOISE) SEE(const float* __restrict__ DQ0) SEE(const float* __restrict__ C) SEE(const float* __restrict__ GOAL)
                                        u16* __restrict__ H, float* N, SEE(float* __restrict__ DO) int B, int k, int last, float most) {
  const size_t at = blockIdx.x;
  const int t = threadIdx.x;
  if (at >= B) return;
  __shared__ float part[4 + (NS > 0)];
#if NS
  if (t >= 128) {
    const int j = t - 128;
    const float *x = X + at * 76, *nz = NOISE + ((size_t)(k - 1) * B + at) * NO, *std = C + CSTD;
    float n = 0, q = 0, qd = 0, a = 0, b = 0, c = 0, d = 0;
    if (j < J) { q = x[18 + j] - DQ0[at * J + j] + nz[j]; qd = x[18 + J + j] + nz[J + j]; a = std[j]; b = std[J + j]; }
    if (j < 3) { c = std[2 * J + j]; d = std[2 * J + 3 + j]; }
    V up = {0, 0, 0}, w = up;
#pragma unroll
    for (int i = 0; i < 3; ++i) { up = load(x + 3 + 3 * i); w = w + up * x[15 + i]; }
    w = w + load(nz + 2 * J); up = up - load(nz + 2 * J + 3);
    V dw, dup;
    see_bwd(q, qd, w, up, GOAL + ((size_t)k * B + at) * NG, DZ + at * ND + NZ + NH, j, q, qd, dw, dup);
    float* o = DO + at * NW;
    if (j < J) { o[j] = q *= a; o[J + j] = qd *= b; n = q * q + qd * qd; }
    if (j < 3) { c *= j == 0 ? dw.x : j == 1 ? dw.y : dw.z; d *= -(j == 0 ? dup.x : j == 1 ? dup.y : dup.z); o[2 * J + j] = c; o[2 * J + 3 + j] = d; n += c * c + d * d; }
    n = total(n);
    if (j == 0) part[4] = n;
  } else
#endif
  {
    const auto z = read<NH, 128>(DZ + at * ND + NZ, t);
    Part<NH, 128, u16> h1;
#pragma unroll
    for (int n = 0; n < (NH + 127) / 128; ++n) { const int i = t + n * 128; h1.v[n] = !last && i >= NO && i < NH ? H1[at * NH + i - NO] : u16(0); }
    const float s = last ? 0.0f : S1[at];
    float n = 0;
    each(z, t, [&](int i, int m, u16 v) { const float g = bf2f(v) + s * bf2f(h1.v[m]); H[at * NH + i] = f2bf(g); n += g * g; });
    n = total(n);
    if ((t & 31) == 0) part[t >> 5] = n;
  }
  __syncthreads();
  if (t == 0) N[at] = NC[at] + part[0] + part[1] + part[2] + part[3] SEE_SUM(part[4]);
}
