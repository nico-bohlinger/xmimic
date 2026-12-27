// The imagined rollout of the policy update and its gradient, each as ONE call for XLA (switch "native", xmimic/chain.py).
// It launches the kernels of native/chain*.cuh and native/xmk.cpp and cuBLAS's products in the order of chain._rollout and chain._rollout_bwd, so the numbers are
// those of the switch "chain". What it saves: the inputs and cotangents of the policy's layers are computed where the weight gradients read them (no stacking
// afterwards), and XLA has two calls to compile, to store and to load instead of about 45 per step.
// The caller's stream may be recording a CUDA graph: nothing here waits, allocates or creates handles.
#include <cublas_v2.h>
#include <cuda.h>

#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
typedef unsigned short u16;

CUfunction xmf_kernel(int set, const char* name, std::string* error);  // native/xmf.cpp
typedef int (*RmsSilu)(CUstream, void* da, void* u, void* bias, void* gain, void* rs, void* out, int B, int N);  // native/xmk.cpp, da = nullptr: forward
typedef int (*BiasElu)(CUstream, void* da, void* in, void* bias, void* out, int B, int N);                       // da = nullptr: forward, in = the product; else in = elu's output
static RmsSilu rms_silu = nullptr;
static BiasElu bias_elu = nullptr;
static std::mutex MU, RECORDING;  // a cuBLAS handle serves one recording at a time
static std::map<CUcontext, cublasHandle_t> HANDLES;
constexpr int X = 76, J = 29, NU = 32, NF = 71, NH = 990, SEEN = 64, CODE = 32;  // numbers per row: state, action, action padded, features, history, see chain.py
constexpr size_t WORK = 32 << 20;                                                // cuBLAS's workspace, as XLA gives it

extern "C" void xmr_use(void* rms, void* elu) { rms_silu = (RmsSilu)rms; bias_elu = (BiasElu)elu; }

static cublasHandle_t handle() {
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) return nullptr;
  std::lock_guard<std::mutex> lock(MU);
  cublasHandle_t& h = HANDLES[ctx];
  if (!h && cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
  return h;
}

struct Call {  // the recording of one rollout
  CUstream stream;
  int set, B, H;
  cublasHandle_t blas = nullptr;
  std::string error;
  std::map<std::string, CUfunction> known;

  void fail(const std::string& what) { if (error.empty()) error = "xmr: " + what; }
  void run(const char* name, int blocks, int threads, int k, bool last, float most, std::vector<void*> data) {
    if (!error.empty()) return;
    CUfunction& f = known[name];
    if (!f && !(f = xmf_kernel(set, name, &error))) return fail("no kernel");
    int final = last;
    std::vector<void*> list;
    for (void*& p : data) list.push_back(&p);
    for (void* p : {(void*)&B, (void*)&k, (void*)&final, (void*)&most}) list.push_back(p);
    if (cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, stream, list.data(), nullptr) != CUDA_SUCCESS) fail(std::string("launch failed: ") + name);
  }
  void rows(const char* name, int k, bool last, float most, std::vector<void*> data) { run(name, (B * 32 + 127) / 128, 128, k, last, most, std::move(data)); }  // one warp per row
  // out [B, n] = in [B, m] * w [m, n], or with back: out [B, m] = in [B, n] * w^T
  void product(void* in, void* w, void* out, int m, int n, bool back) {
    if (!error.empty()) return;
    const float one = 1, zero = 0;
    if (cublasGemmEx(blas, back ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, back ? m : n, B, back ? n : m, &one, w, CUDA_R_16BF, n, in, CUDA_R_16BF, back ? n : m, &zero, out, CUDA_R_16BF, back ? m : n,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) fail("cuBLAS failed");
  }
  std::unique_lock<std::mutex> alone{RECORDING};
  bool open(void* work) {
    if (!rms_silu || !bias_elu) fail("the kernels of libxmk are not there (xmr_use)");
    blas = handle();
    if (!blas || cublasSetStream(blas, (cudaStream_t)stream) != CUBLAS_STATUS_SUCCESS || cublasSetWorkspace(blas, work, WORK) != CUBLAS_STATUS_SUCCESS) fail("no cuBLAS handle");
    return error.empty();
  }
  ffi::Error close() {
    if (blas) cublasSetWorkspace(blas, nullptr, 0);
    return error.empty() ? ffi::Error::Success() : ffi::Error::Internal(error);
  }
};

struct Arrays {  // the operands or results of a call, one after the other
  std::vector<ffi::AnyBuffer> all;
  size_t at = 0;
  template <class List> explicit Arrays(List& list) {
    for (size_t i = 0; i < list.size(); ++i) {
      if constexpr (std::is_same_v<List, ffi::RemainingArgs>) { auto b = list.template get<ffi::AnyBuffer>(i); if (b.has_value()) all.push_back(*b); }
      else { auto b = list.template get<ffi::AnyBuffer>(i); if (b.has_value()) all.push_back(**b); }
    }
  }
  char* next(int* first = nullptr, int* second = nullptr) {
    const auto& b = all.at(at++);
    if (first) *first = (int)b.dimensions()[0];
    if (second) *second = (int)b.dimensions()[1];
    return (char*)b.untyped_data();
  }
};
struct Layer { char *w, *b, *g; int in, out; };  // bf16 weights [in, out], bias, gain
static std::vector<Layer> layers(Arrays& in, int n, bool gains) {
  std::vector<Layer> l(n);
  for (int i = 0; i < n; ++i) { l[i].w = in.next(&l[i].in, &l[i].out); l[i].b = in.next(); l[i].g = gains && i < n - 1 ? in.next() : nullptr; }
  return l;
}
struct Scratch {  // parts of one array, 256-byte steps
  char *p, *end;
  char* take(size_t bytes) { char* q = p; p += (bytes + 255) / 256 * 256; return q; }
};

// operands: zh, Z, X, ft, ref, xi, xi_norm, body, scale, rr, noise, dq0, step, [first], (w, b) of the policy, (w, b, gain) of the world model
// results: states, actions, inputs of the policy's layers, per hidden layer of the world model (product, 1 / rms), its last product, scratch
static ffi::Error Forward(CUstream stream, int32_t set, int32_t steps, int32_t policy, int32_t model, int32_t see, ffi::RemainingArgs args, ffi::RemainingRets rets) {
  Arrays in(args), out(rets);
  Call c{stream, set, 0, steps};
  char *zh = in.next(&c.B), *Z = in.next(), *X0 = in.next(), *ft0 = in.next(), *ref = in.next(), *xi = in.next(), *xn = in.next(), *body = in.next(), *scale = in.next(), *rr = in.next(), *noise = in.next(),
       *dq0 = in.next(), *step = in.next(), *first = see ? in.next() : nullptr;
  const auto dec = layers(in, policy, false), wm = layers(in, model, true);
  const size_t B = c.B, H = steps;
  char *states = out.next(), *actions = out.next();
  std::vector<char*> inputs(policy), u(model), rs(model);
  for (auto& p : inputs) p = out.next();
  for (int i = 0; i < model; ++i) { u[i] = out.next(); if (i < model - 1) rs[i] = out.next(); }
  const auto& room = out.all.at(out.at);
  Scratch s{(char*)room.untyped_data(), (char*)room.untyped_data() + room.size_bytes()};
  char *work = s.take(WORK), *last_u = s.take(B * dec.back().out * 2), *wm_in = s.take(B * wm[0].in * 2), *ft = s.take(B * NF * 4), *sink = s.take(B * dec[0].in * 2), *hidden = s.take(B * wm[0].out * 2);
  for (const auto& l : wm) if (l.out > wm[0].out) c.fail("the first hidden layer has to be the widest");
  if (s.p > s.end) c.fail("too little scratch");
  if (!c.open(work)) return c.close();
  if (cuMemcpyDtoDAsync((CUdeviceptr)inputs[0], (CUdeviceptr)zh, B * dec[0].in * 2, stream) != CUDA_SUCCESS) c.fail("copy failed");
  for (size_t k = 0; k < H; ++k) {
    char *x = k ? states + (k - 1) * B * X * 4 : X0, *a = actions + k * B * J * 4, *f = k ? ft : ft0;
    for (int i = 0; i < policy; ++i) {
      const bool end = i == policy - 1;
      char* y = end ? last_u : inputs[i + 1] + k * B * dec[i].out * 2;
      c.product(inputs[i] + k * B * dec[i].in * 2, dec[i].w, y, dec[i].in, dec[i].out, false);
      if (!end && c.error.empty() && bias_elu(stream, nullptr, y, dec[i].b, y, c.B, dec[i].out)) c.fail("elu");
    }
    c.rows("xmc_act", k, false, 0, {last_u, ref, x, f, xi, xn, body, scale, a, wm_in});
    char* h = wm_in;
    for (int i = 0; i < model; ++i) {
      char* y = u[i] + k * B * wm[i].out * 2;
      c.product(h, wm[i].w, y, wm[i].in, wm[i].out, false);
      if (i < model - 1 && c.error.empty() && rms_silu(stream, nullptr, y, wm[i].b, wm[i].g, rs[i] + k * B * 4, h = hidden, c.B, wm[i].out)) c.fail("rms_silu");
    }
    const bool end = k == H - 1;
    std::vector<void*> data = {x, u.back() + k * B * wm.back().out * 2, wm.back().b, a, rr, noise, dq0, step, Z, inputs[0] + k * B * dec[0].in * 2};
    if (see) data.push_back(first);
    for (char* p : {states + k * B * X * 4, end ? sink : inputs[0] + (k + 1) * B * dec[0].in * 2, ft}) data.push_back(p);
    c.run("xmc_step", 5 * ((c.B + 63) / 64) + (c.B + 1) / 2 + c.B, 64, k, end, 0, data);
  }
  return c.close();
}

// operands: those of the forward call without zh, Z, ft and ref, then its results without the scratch, then the cotangents cX, rX, rA, rAp and the squared norm of every row of cX
// results: cotangent of the code (steps, B, 32), cotangents of the policy's products, scratch
static ffi::Error Backward(CUstream stream, int32_t set, int32_t steps, int32_t policy, int32_t model, int32_t see, float clip, float act_clip, ffi::RemainingArgs args, ffi::RemainingRets rets) {
  Arrays in(args), out(rets);
  Call c{stream, set, 0, steps};
  char *X0 = in.next(&c.B), *xi = in.next(), *body = in.next(), *scale = in.next(), *rr = in.next(), *noise = in.next(), *dq0 = in.next(), *step = in.next(), *first = see ? in.next() : nullptr;
  const auto dec = layers(in, policy, false), wm = layers(in, model, true);
  const size_t B = c.B, H = steps;
  char *states = in.next(), *actions = in.next();
  std::vector<char*> inputs(policy), u(model), rs(model), taps(policy);
  for (auto& p : inputs) p = in.next();
  for (int i = 0; i < model; ++i) { u[i] = in.next(); if (i < model - 1) rs[i] = in.next(); }
  char *cX = in.next(), *rX = in.next(), *rA = in.next(), *rAp = in.next(), *n = in.next(), *code = out.next();
  for (auto& p : taps) p = out.next();
  const auto& room = out.all.at(out.at);
  Scratch s{(char*)room.untyped_data(), (char*)room.untyped_data() + room.size_bytes()};
  char *work = s.take(WORK), *zero = s.p, *dw = s.take(B * wm[0].in * 2), *dh[2] = {s.take(B * NH * 2), s.take(B * NH * 2)}, *seen = s.take(B * SEEN * 4), *zero_end = s.p, *norm = s.take(B * 4),
       *next = s.take(B * X * 4), *gX = s.take(B * X * 4), *ga = s.take(B * J * 4), *rows = s.take(B * 4), *da = s.take(B * J * 4), *na = s.take(B * 4), *du = s.take(B * wm.back().out * 2),
       *d0 = s.take(B * dec[0].in * 2), *d1 = s.take(B * wm[0].out * 2), *d2 = s.take(B * wm[0].out * 2);
  if (s.p > s.end) c.fail("too little scratch");
  if (!c.open(work)) return c.close();
  if (cuMemsetD32Async((CUdeviceptr)zero, 0, (zero_end - zero) / 4, stream) != CUDA_SUCCESS) c.fail("set failed");  // nothing comes back from behind the last step
  for (int k = steps - 1, turn = 0; k >= 0; --k, turn ^= 1) {
    const bool last = k == steps - 1;
    char *x = k ? states + (k - 1) * B * X * 4 : X0, *a = actions + k * B * J * 4;
    std::vector<void*> data = {x, u.back() + k * B * wm.back().out * 2, wm.back().b, rr, step, last ? cX : next, dh[turn], dw, last ? n : norm, rX};
    if (see) data.push_back(seen);
    for (char* p : {gX, du, ga, rows}) data.push_back(p);
    c.run("xmc_step_bwd", (c.B + 31) / 32 + (c.B + 4) / 5, 160, k, false, clip, data);
    char* d = du;
    for (int i = model - 1; i >= 0; --i) {
      c.product(d, wm[i].w, i ? d1 : dw, wm[i].in, wm[i].out, true);
      if (i && c.error.empty() && rms_silu(stream, d1, u[i - 1] + k * B * wm[i - 1].out * 2, wm[i - 1].b, wm[i - 1].g, rs[i - 1] + k * B * 4, d = d2, c.B, wm[i - 1].out)) c.fail("rms_silu");
    }
    c.rows("xmc_act_bwd", k, last, 0, {x, a, xi, body, scale, dw, gX, ga, rows, rA, rAp, next, da, na, norm});  // norm: what step k - 1 has to clip, hist_bwd adds its own part
    c.rows("xmc_act_clip", k, false, act_clip, {da, na, taps[policy - 1] + k * B * dec[policy - 1].out * 2});
    for (int i = policy - 1; i >= 0; --i) {
      char* y = i ? taps[i - 1] + k * B * dec[i - 1].out * 2 : d0;
      c.product(taps[i] + k * B * dec[i].out * 2, dec[i].w, y, dec[i].in, dec[i].out, true);
      if (i && c.error.empty() && bias_elu(stream, y, inputs[i] + k * B * dec[i].in * 2, nullptr, y, c.B, dec[i].in)) c.fail("elu");
    }
    c.rows("xmr_code", k, false, 0, {d0, code});
    if (!k) break;
    data = {d0, dh[turn], rows, norm};
    if (see) for (char* p : {x, noise, dq0, step, first}) data.push_back(p);
    data.push_back(dh[turn ^ 1]), data.push_back(norm);
    if (see) data.push_back(seen);
    c.run("xmc_hist_bwd", c.B, see ? 160 : 128, k, last, 0, data);
  }
  return c.close();
}

// A cuBLAS handle for a card, made before any graph is recorded, in the context that XLA uses too. 0 = done.
extern "C" int xmr_ready(int card) {
  CUdevice dev;
  CUcontext ctx;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, card) != CUDA_SUCCESS || cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS || cuCtxPushCurrent(ctx) != CUDA_SUCCESS) return 1;
  bool made = handle() != nullptr;
  cuCtxPopCurrent(&ctx);
  return !made;
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XmrForward, Forward, ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Attr<int32_t>("set").Attr<int32_t>("steps").Attr<int32_t>("policy").Attr<int32_t>("model")
  .Attr<int32_t>("see").RemainingArgs().RemainingRets());
XLA_FFI_DEFINE_HANDLER_SYMBOL(XmrBackward, Backward, ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Attr<int32_t>("set").Attr<int32_t>("steps").Attr<int32_t>("policy").Attr<int32_t>("model")
  .Attr<int32_t>("see").Attr<float>("clip").Attr<float>("act_clip").RemainingArgs().RemainingRets());
