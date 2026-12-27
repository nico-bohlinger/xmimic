// The body features of the world model (xmimic/body_features.py) and their gradient, one warp per robot: thread t is joint t, point t and output t.
// The frames grow along the skeleton level by level, a thread takes the frame of its parent from the parent's register. All joints run the same few
// instructions, and a row of an array is read in one piece. The tables (LEVEL, PARENT, ...) and the sizes are written in front of this text.
// A warp issues in order: a value that is used right after its load stops it for the whole latency of the memory. So every kernel loads all it needs, then
// computes, then stores. Thread t has a fixed number of features, its slots: slot n is feature AT[n] + STRIDE[n] * t, for the threads t < THREADS[n].
typedef unsigned short u16;
#define D __device__ __forceinline__
D float bf2f(u16 v) { return __uint_as_float((unsigned)v << 16); }
D u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }  // to nearest even, as XLA's convert

struct V { float x, y, z; };
D V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
D float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
D V load(const float* p) { return {p[0], p[1], p[2]}; }
D float from(float v, int t) { return __shfl_sync(~0u, v, t); }  // the value that thread t of the warp holds
D V from(V v, int t) { return {from(v.x, t), from(v.y, t), from(v.z, t)}; }
D float total(float v) { for (int k = 16; k; k >>= 1) v += __shfl_xor_sync(~0u, v, k); return v; }  // the sum over the warp
D V total(V v) { return {total(v.x), total(v.y), total(v.z)}; }

struct Base { float z; V up, w, v; };        // the root: height, world z axis, angular and linear velocity, vectors in its own frame
struct Frame { V r0, r1, r2, o, w, u; };     // a body in the root's frame: rotation (rows, the joint axis is its z), origin, angular velocity, velocity of the origin
struct Point { V x, v; float h, near; };     // position, velocity, height over the floor, exp(-h / 3 cm)
struct Force { V g, m, h, n, k; };           // summed over points: g, x cross g, h, x cross h, v cross h of the cotangents g of the position and h of the velocity
struct Pull { float x, q, qd, a; };          // thread t: gradient of the root's entry t of the state (t < 18), of joint t's angle, velocity and action

D Frame from(const Frame& f, int t) { return {from(f.r0, t), from(f.r1, t), from(f.r2, t), from(f.o, t), from(f.w, t), from(f.u, t)}; }
D Force from(const Force& f, int t) { return {from(f.g, t), from(f.m, t), from(f.h, t), from(f.n, t), from(f.k, t)}; }
D Force operator+(const Force& a, const Force& b) { return {a.g + b.g, a.m + b.m, a.h + b.h, a.n + b.n, a.k + b.k}; }

struct Row { Base root; float q, qd, a, xi; V turn[3]; float vr[3], wr[3]; };  // a row of the inputs: the root (rotation and velocities as they are too), and joint t

D Row row_of(const float* x, const float* a, const float* xi, int t, bool action = true) {  // action: there is one already
  float v[18];
#pragma unroll
  for (int i = 0; i < 18; ++i) v[i] = x[i];
  Row r;
  r.q = r.qd = r.a = r.xi = 0;
  if (t < J) { r.q = x[18 + t]; r.qd = x[18 + J + t]; r.xi = xi[XI0 + t]; }
  if (t < J && action) r.a = a[t];
  V up = {0, 0, 0}, w = up, u = up;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    up = r.turn[i] = load(v + 3 + 3 * i); r.vr[i] = v[12 + i]; r.wr[i] = v[15 + i];
    w = w + up * r.wr[i]; u = u + up * r.vr[i];
  }
  r.root = {v[2], up, w, u};
  return r;
}

D Frame frame(const Row& x, int t, V& axis) {  // of body t. Threads without a joint hold the root's
  const int level = LEVEL[t], parent = PARENT[t];
  const float sign = SIGN[t];
  const V off = {OFF[0][t], OFF[1][t], OFF[2][t]};
  const V m0 = {TURN[0][t], TURN[3][t], TURN[6][t]}, m1 = {TURN[1][t], TURN[4][t], TURN[7][t]}, m2 = {TURN[2][t], TURN[5][t], TURN[8][t]};
  Frame f = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}, x.root.w, {0, 0, 0}};
  float s, c;
  sincosf(x.q, &s, &c);
  s *= sign;
  axis = {0, 0, 0};
  for (int l = 1; l <= LEVELS; ++l) {
    const Frame p = from(f, parent);
    if (level != l) continue;
    const V d = {dot(p.r0, off), dot(p.r1, off), dot(p.r2, off)}, i = {dot(p.r0, m0), dot(p.r1, m0), dot(p.r2, m0)};
    const V j = {dot(p.r0, m1), dot(p.r1, m1), dot(p.r2, m1)}, k = {dot(p.r0, m2), dot(p.r1, m2), dot(p.r2, m2)};
    f.r0 = {i.x * c + j.x * s, j.x * c - i.x * s, k.x};
    f.r1 = {i.y * c + j.y * s, j.y * c - i.y * s, k.y};
    f.r2 = {i.z * c + j.z * s, j.z * c - i.z * s, k.z};
    axis = k * sign;
    f.o = p.o + d; f.w = p.w + axis * x.qd; f.u = p.u + cross(p.w, d);
  }
  return f;
}

D Point point(const Frame& f, const Base& b, int t) {
  const V off = {POINT[0][t], POINT[1][t], POINT[2][t]};
  const float radius = RADIUS[t];
  const Frame g = from(f, BODY[t]);
  const V d = {dot(g.r0, off), dot(g.r1, off), dot(g.r2, off)}, x = g.o + d;
  const float h = b.z + dot(b.up, x) - radius;
  return {x, g.u + cross(g.w, d), h, expf(fmaxf(h, -0.02f) * (-1.0f / 0.03f))};
}

D float torque(const Row& x, int t) { return x.a * PD[1][t] + x.xi * PD[2][t] + PD[0][t] - x.q * PD[3][t] - x.qd * PD[4][t]; }

struct Slots { float v[SLOTS]; };
D void put(Slots& s, int n, V v) { s.v[n] = v.x; s.v[n + 1] = v.y; s.v[n + 2] = v.z; }
D V get(const Slots& s, int n) { return {s.v[n], s.v[n + 1], s.v[n + 2]}; }
template <class Get> D Slots gather(int t, Get get) {  // get(number of a feature)
  const int at[] = AT, stride[] = STRIDE, threads[] = THREADS;
  Slots s;
#pragma unroll
  for (int n = 0; n < SLOTS; ++n) s.v[n] = t < threads[n] ? get(at[n] + stride[n] * t) : 0.0f;
  return s;
}
template <class Put> D void scatter(const Slots& s, int t, Put put) {  // put(number of a feature, slot, its value)
  const int at[] = AT, stride[] = STRIDE, threads[] = THREADS;
#pragma unroll
  for (int n = 0; n < SLOTS; ++n) if (t < threads[n]) put(at[n] + stride[n] * t, n, s.v[n]);
}

D Slots features(const Row& x, int t) {
  Slots y;
  if (POINT_SETS) {
    V axis;
    const Frame f = frame(x, t, axis);
    const Point p = point(f, x.root, t);
    if (IN_H >= 0) y.v[IN_H] = fminf(fmaxf(p.h, -0.05f), 1.5f);
    if (IN_POS >= 0) put(y, IN_POS, p.x);
    if (IN_VEL >= 0) put(y, IN_VEL, p.v);
    if (IN_NEAR >= 0) y.v[IN_NEAR] = p.near;
    if (IN_FINE >= 0) y.v[IN_FINE] = tanhf(p.h * 100.0f);
    if (IN_NVEL >= 0) put(y, IN_NVEL, (x.root.v + p.v) * p.near);
  }
  if (IN_PD >= 0) y.v[IN_PD] = fminf(fmaxf(torque(x, t), -1.0f), 1.0f);
  return y;
}

D Pull pull(const Row& x, int t, const Slots& c) {  // c: the cotangents of thread t's features
  const V none = {0, 0, 0};
  Pull out = {0, 0, 0, 0};
  if (POINT_SETS) {
    int has[MOST];
#pragma unroll
    for (int n = 0; n < MOST; ++n) has[n] = HAS[n][t];
    const int level = LEVEL[t], child0 = CHILD[0][t], child1 = CHILD[1][t];
    const Base& b = x.root;
    V axis;
    const Frame f = frame(x, t, axis);
    const Point p = point(f, b, t);
    Force w = {none, none, none, none, none};
    V drift = none;
    float gh = 0;
    if (t < POINTS) {
      V g = IN_POS >= 0 ? get(c, IN_POS) : none, h = IN_VEL >= 0 ? get(c, IN_VEL) : none;
      float near = IN_NEAR >= 0 ? c.v[IN_NEAR] : 0.0f;
      if (IN_H >= 0 && p.h > -0.05f && p.h < 1.5f) gh = c.v[IN_H];
      if (IN_FINE >= 0) { const float y = tanhf(p.h * 100.0f); gh += c.v[IN_FINE] * (1.0f - y * y) * 100.0f; }
      if (IN_NVEL >= 0) { const V n = get(c, IN_NVEL); near += dot(n, b.v + p.v); drift = n * p.near; h = h + drift; }
      if (p.h > -0.02f) gh += near * p.near * (-1.0f / 0.03f);
      g = g + b.up * gh;
      w = {g, cross(p.x, g), h, cross(p.x, h), cross(p.v, h)};
    }
    const V sum_up = total(p.x * gh), sum_w = total(w.n), sum_v = total(drift);
    const float sum_h = total(gh);
    Force s = {none, none, none, none, none};
#pragma unroll
    for (int n = 0; n < MOST; ++n) s = s + from(w, has[n]);  // the points on body t, then everything beyond it
    for (int l = LEVELS - 1; l; --l) {
      const Force far = from(s, child0) + from(s, child1);
      if (level == l) s = s + far;
    }
    const V e = s.n - cross(f.o, s.h);
    out.qd = dot(axis, e);
    out.q = dot(axis, s.m - cross(f.o, s.g) + s.k - cross(f.u, s.h) - cross(f.w, e));
    const int r = t < 12 ? (t - 3) / 3 : (t - 12) % 3, i = t % 3;  // the rotation (row r, column i), the linear and the angular velocity
    auto part = [&](V v) { return i == 0 ? v.x : i == 1 ? v.y : v.z; };
    if (t == 2) out.x = sum_h;
    else if (t >= 3 && t < 12) out.x = x.wr[r] * part(sum_w) + x.vr[r] * part(sum_v) + (r == 2 ? part(sum_up) : 0.0f);
    else if (t >= 12 && t < 18) out.x = dot(x.turn[r], t < 15 ? sum_v : sum_w);
  }
  if (IN_PD >= 0 && t < J) {
    const float y = torque(x, t), g = y > -1.0f && y < 1.0f ? c.v[IN_PD] : 0.0f;
    out.a = g * PD[1][t]; out.q -= g * PD[3][t]; out.qd -= g * PD[4][t];
  }
  return out;
}

#define ROW const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), t = threadIdx.x & 31; const size_t at = row

extern "C" __global__ void xmf_fwd(const float* __restrict__ X, const float* __restrict__ A, const float* __restrict__ XI, const float* __restrict__ C, float* __restrict__ O, int B) {
  ROW;
  if (row >= B) return;
  const Row x = row_of(X + at * 76, A + at * J, XI + at * NXI, t);
  const Slots mean = gather(t, [&](int k) { return C[k]; }), scale = gather(t, [&](int k) { return C[F + k]; });
  scatter(features(x, t), t, [&](int k, int n, float v) { O[at * F + k] = (v - mean.v[n]) * scale.v[n]; });
}

extern "C" __global__ void xmf_bwd(const float* __restrict__ X, const float* __restrict__ A, const float* __restrict__ XI, const float* __restrict__ C, const float* __restrict__ GO,
                                   float* __restrict__ GX, float* __restrict__ GA, int B) {
  ROW;
  if (row >= B) return;
  const Row x = row_of(X + at * 76, A + at * J, XI + at * NXI, t);
  Slots g = gather(t, [&](int k) { return GO[at * F + k]; });
  const Slots scale = gather(t, [&](int k) { return C[F + k]; });
#pragma unroll
  for (int n = 0; n < SLOTS; ++n) g.v[n] *= scale.v[n];
  const Pull p = pull(x, t, g);
  if (t < 18) GX[at * 76 + t] = p.x;
  if (t < J) { GX[at * 76 + 18 + t] = p.q; GX[at * 76 + 18 + J + t] = p.qd; GA[at * J + t] = p.a; }
}
