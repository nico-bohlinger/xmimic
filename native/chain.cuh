// The glue between the matrix products of an imagined step (xmimic/chain.py), after native/body.cuh. Every kernel takes the rows of a batch of any size B.
// NZ, HIST and NS come from xmimic/chain.py: the numbers in front of the history in the policy's inputs, the observations of the history, and the numbers behind it.
// k: the step, for arrays that hold all steps. last: the last step of the rollout, no later step hands a gradient back. most: the bound of a clipping.
#define NF (13 + 2 * J)          // state features in front of the world model's inputs [state NF | action J | context NXI | body F | zeros]
#define NIN ((NF + J + NXI + F + 7) / 8 * 8)
#define NU ((J + 7) / 8 * 8)     // the policy's last layer, padded for the matrix product
#define NO (3 * J + 12)          // one observation
#define NH (HIST * NO)
#define ND ((NZ + NH + NS + 7) / 8 * 8)  // the policy's inputs [NZ | history, oldest first | body coordinates NS (see.cuh, 0 = none) | zeros]
#define NW (2 * J + 6)          // the numbers of an observation that the body coordinates come from: joints, their speeds, angular velocity, gravity
#if NS
#define SEE(x) x,
#define SEE_SUM(x) + x
#else
#define SEE(x)
#define SEE_SUM(x)
#endif

// The elements t, t + W, ... of N: thread t of W reads all of them and only then writes.
template <int N, int W, class T> struct Part { T v[(N + W - 1) / W]; };
template <int N, int W, class T> D Part<N, W, T> read(const T* p, int t) {
  Part<N, W, T> a;
#pragma unroll
  for (int n = 0; n < (N + W - 1) / W; ++n) a.v[n] = t + n * W < N ? p[t + n * W] : T(0);
  return a;
}
template <int N, int W, class T, class Put> D void each(const Part<N, W, T>& a, int t, Put put) {
#pragma unroll
  for (int n = 0; n < (N + W - 1) / W; ++n) if (t + n * W < N) put(t + n * W, n, a.v[n]);
}
template <int N, int W> D void zeros(u16* p, int t) {
#pragma unroll
  for (int n = 0; n < (N + W - 1) / W; ++n) if (t + n * W < N) p[t + n * W] = 0;
}

// The sum of v over all rows, the same in every block. All threads of a block must call it.
D float over_rows(const float* v, int B) {
  __shared__ float part[32];
  const int W = blockDim.x;
  float s = 0;
  for (int i = threadIdx.x; i < B; i += 16 * W) {
    float x[16];
#pragma unroll
    for (int n = 0; n < 16; ++n) x[n] = i + n * W < B ? v[i + n * W] : 0.0f;
#pragma unroll
    for (int n = 0; n < 16; ++n) s += x[n];
  }
  s = total(s);
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
  __syncthreads();
  s = 0;
  for (int i = 0; i < W >> 5; ++i) s += part[i];
  return s;
}
// min(1, most * rms / norm) of a row with the squared norm n, for the sum of all rows' n. A NaN anywhere stays one everywhere, as in fast._gclip_scale.
D float clip_scale(float n, float sum, int B, float most) {
  const float s = most * sqrtf(sum / B + 1e-30f) / (sqrtf(n) + 1e-30f);
  return isnan(s) || s < 1.0f ? s : 1.0f;
}

// Results that keep what is in the memory (chain.room).
extern "C" __global__ void xmc_nothing() {}

// The part of the cotangent of the policy's inputs that belongs to the encoder's 32 outputs, for the array of all steps (native/rollout.cpp).
extern "C" __global__ void xmr_code(const u16* __restrict__ DZ, float* __restrict__ OUT, int B, int k, int last, float most) {
  ROW;
  if (row < B) OUT[((size_t)k * B + at) * 32 + t] = bf2f(DZ[at * ND + t]);
}

// The action from the policy's last product U, and the world model's normalized inputs W. K = bias, mean of the action, 1 / its deviation.
extern "C" __global__ void xmc_act(const u16* __restrict__ U, const float* __restrict__ REF, const float* __restrict__ X, const float* __restrict__ FT, const float* __restrict__ XI,
                                   const float* __restrict__ XN, const float* __restrict__ C, const float* __restrict__ K, float* __restrict__ A, u16* __restrict__ W, int B, int k, int last, float most) {
  ROW;
  if (row >= B) return;
  u16 u = 0;
  float ref = 0, bias = 0, mean = 0, scale = 0;
  if (t < J) { u = U[at * NU + t]; ref = REF[((size_t)k * B + at) * J + t]; bias = K[t]; mean = K[J + t]; scale = K[2 * J + t]; }
  Row x = row_of(X + at * 76, A + at * J, XI + at * NXI, t, false);
  const auto ft = read<NF, 32>(FT + at * NF, t);
  const auto xn = read<NXI, 32>(XN + at * NXI, t);
  const Slots c = gather(t, [&](int i) { return C[i]; }), d = gather(t, [&](int i) { return C[F + i]; });
  x.a = bf2f(u) + bias + ref;
  u16 *w = W + at * NIN, *body = w + NF + J + NXI;
  const Slots y = features(x, t);
  if (t < J) { A[at * J + t] = x.a; w[NF + t] = f2bf((x.a - mean) * scale); }
  each(ft, t, [&](int i, int, float v) { w[i] = f2bf(v); });
  each(xn, t, [&](int i, int, float v) { w[NF + J + i] = f2bf(v); });
  scatter(y, t, [&](int i, int n, float v) { body[i] = f2bf((v - c.v[n]) * d.v[n]); });
  zeros<NIN - NF - J - NXI - F, 32>(body + F, t);
}

// Back from the cotangent DW of the world model's inputs: that of the policy's action DA with its squared norm N, and what step k - 1 gets for its state:
// CX = the step kernel's GX + the body features' part, NC = the squared norm of CX, of the state features' cotangent and of that of the action.
extern "C" __global__ void xmc_act_bwd(const float* __restrict__ X, const float* __restrict__ A, const float* __restrict__ XI, const float* __restrict__ C, const float* __restrict__ K,
                                       const u16* __restrict__ DW, const float* __restrict__ GX, const float* __restrict__ GA, const float* __restrict__ S, const float* __restrict__ RA,
                                       const float* __restrict__ RP, float* __restrict__ CX, float* __restrict__ DA, float* __restrict__ N, float* __restrict__ NC, int B, int k, int last, float most) {
  ROW;
  if (row >= B) return;
  const u16 *w = DW + at * NIN, *body = w + NF + J + NXI;
  const float* g = GX + at * 76;
  float* cx = CX + at * 76;
  const size_t now = (size_t)k * B + at;
  u16 dw = 0;
  float gx = 0, gq = 0, gqd = 0, ga = 0, scale = 0, ra = 0, before = 0, after = 0, s = 0;
  if (t < 18) gx = g[t];
  if (t < J) { gq = g[18 + t]; gqd = g[18 + J + t]; ga = GA[at * J + t]; dw = w[NF + t]; scale = K[2 * J + t]; ra = RA[now * J + t]; before = RP[now * J + t]; }
  if (t < J && !last) { after = RP[(now + B) * J + t]; s = S[row]; }
  const Row x = row_of(X + at * 76, A + at * J, XI + at * NXI, t);
  const auto ft = read<NF, 32>(w, t);
  Slots c = gather(t, [&](int i) { return bf2f(body[i]); });
  const Slots d = gather(t, [&](int i) { return C[F + i]; });
#pragma unroll
  for (int n = 0; n < SLOTS; ++n) c.v[n] *= d.v[n];
  const Pull p = pull(x, t, c);
  gx += p.x; gq += p.q; gqd += p.qd;
  float n = 0, nc = before * before;
  if (t < 18) { cx[t] = gx; nc += gx * gx; }
  if (t < J) {
    cx[18 + t] = gq; cx[18 + J + t] = gqd;
    nc += gq * gq + gqd * gqd;
    const float da = ga + p.a + bf2f(dw) * scale + ra + s * after;
    DA[at * J + t] = da;
    n = da * da;
  }
  each(ft, t, [&](int, int, u16 v) { nc += bf2f(v) * bf2f(v); });
  n = total(n); nc = total(nc);
  if (t == 0) { N[row] = n; NC[row] = nc; }
}

// The cotangent of the action, every row's norm at most ``most`` times their rms (fast._make_act_clip), padded for the matrix product.
extern "C" __global__ void xmc_act_clip(const float* __restrict__ DA, const float* __restrict__ N, u16* __restrict__ DU, int B, int k, int last, float most) {
  ROW;
  const float a = row < B && t < J ? DA[at * J + t] : 0.0f, n = row < B ? N[row] : 0.0f, sum = over_rows(N, B);
  if (row >= B) return;
  const float s = isfinite(sum) && n > 0.0f ? clip_scale(n, sum, B, most) : 1.0f;
  if (t < J) DU[at * NU + t] = f2bf(a * s);
  zeros<NU - J, 32>(DU + at * NU + J, t);
}
