// Body coordinates in the policy's inputs (--pi_body 3, xmimic/pi_body.py), behind the history: the points of native/body.cuh of the robot as its newest noisy observation
// shows it, against goal frame 1. Goal frame 1 comes ready from outside, NG numbers: [positions / 0.3 m | velocities | heights over the lowest point / 0.3 m | closeness].
// The NS = 2 NG inputs: [errors of the positions / 0.1 m and of the velocities, within 5 | the robot's heights and closeness | goal frame 1].
#define NG (8 * POINTS)
#define CDQ (4 * J + 24)          // in the constants C of the step: the default joints,
#define CSTD (CDQ + J + NO)       // and the deviations of the observation
D int slot(int n, int t) { return n < 6 ? 3 * POINTS * (n / 3) + 3 * t + n % 3 : POINTS * n + t; }  // number n of point t

struct Seen { Frame f; V axis; Point p; float low; };
D Seen look(float q, float qd, V w, V up, int t) {  // joint t's angle and speed, the root's angular velocity and the world's z axis in its frame
  Row r;
  r.q = q; r.qd = qd; r.a = r.xi = 0;
  r.root = {0, up, w, {0, 0, 0}};
  Seen s;
  s.f = frame(r, t, s.axis);
  s.p = point(s.f, r.root, t);
  s.low = t < POINTS ? s.p.h : 1e30f;
  for (int k = 16; k; k >>= 1) s.low = fminf(s.low, __shfl_xor_sync(~0u, s.low, k));
  return s;
}
D float limit(float v) { return fminf(fmaxf(v, -5.0f), 5.0f); }

D void see(float q, float qd, V w, V up, const float* goal, u16* out, int t) {
  float g[8];
#pragma unroll
  for (int n = 0; n < 8; ++n) g[n] = t < POINTS ? goal[slot(n, t)] : 0.0f;
  const Seen s = look(q, qd, w, up, t);
  if (t >= POINTS) return;
  const float h = s.p.h - s.low;
  const float y[8] = {limit((s.p.x.x - 0.3f * g[0]) * 10.0f), limit((s.p.x.y - 0.3f * g[1]) * 10.0f), limit((s.p.x.z - 0.3f * g[2]) * 10.0f),
                      limit(s.p.v.x - g[3]), limit(s.p.v.y - g[4]), limit(s.p.v.z - g[5]), h * (1.0f / 0.3f), expf(h * (-1.0f / 0.03f))};
#pragma unroll
  for (int n = 0; n < 8; ++n) { out[slot(n, t)] = f2bf(y[n]); out[NG + slot(n, t)] = f2bf(g[n]); }
}

// From the cotangents c of the first NG inputs: those of joint t's angle and speed, of the root's angular velocity and of the world's z axis.
D void see_bwd(float q, float qd, V w, V up, const float* goal, const u16* c, int t, float& dq, float& dqd, V& dw, V& dup) {
  float g[6], d[8];
#pragma unroll
  for (int n = 0; n < 6; ++n) g[n] = t < POINTS ? goal[slot(n, t)] : 0.0f;
#pragma unroll
  for (int n = 0; n < 8; ++n) d[n] = t < POINTS ? bf2f(c[slot(n, t)]) : 0.0f;
  int has[MOST];
  const int level = LEVEL[t], child0 = CHILD[0][t], child1 = CHILD[1][t];
#pragma unroll
  for (int n = 0; n < MOST; ++n) has[n] = HAS[n][t];
  const Seen s = look(q, qd, w, up, t);
  auto in = [](float e, float v) { return e > -5.0f && e < 5.0f ? v : 0.0f; };
  const V x = s.p.x, v = s.p.v;
  V a = {in((x.x - 0.3f * g[0]) * 10.0f, d[0]) * 10.0f, in((x.y - 0.3f * g[1]) * 10.0f, d[1]) * 10.0f, in((x.z - 0.3f * g[2]) * 10.0f, d[2]) * 10.0f};
  const V h = {in(v.x - g[3], d[3]), in(v.y - g[4], d[4]), in(v.z - g[5], d[5])};
  float dh = t < POINTS ? d[6] * (1.0f / 0.3f) + d[7] * expf((s.p.h - s.low) * (-1.0f / 0.03f)) * (-1.0f / 0.03f) : 0.0f;
  const float all = total(dh);
  if (t == __ffs(__ballot_sync(~0u, t < POINTS && s.p.h == s.low)) - 1) dh = dh - all;  // the lowest point moves the heights of all
  a = a + up * dh;
  Force f = {a, cross(x, a), h, cross(x, h), cross(v, h)};
  if (t >= POINTS) f = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  dw = total(f.n);
  dup = total(t < POINTS ? x * dh : V{0, 0, 0});
  // the sums over the tree as in pull() of body.cuh (a shared function would change the compiled text of its kernels)
  Force sum = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
#pragma unroll
  for (int n = 0; n < MOST; ++n) sum = sum + from(f, has[n]);
  for (int l = LEVELS - 1; l; --l) {
    const Force far = from(sum, child0) + from(sum, child1);
    if (level == l) sum = sum + far;
  }
  const Frame& b = s.f;
  const V e = sum.n - cross(b.o, sum.h);
  dqd = dot(s.axis, e);
  dq = dot(s.axis, sum.m - cross(b.o, sum.g) + sum.k - cross(b.u, sum.h) - cross(b.w, e));
}
