// The body features of the world model and their gradient (kernel text from xmimic/body_features.py), called from JAX programs through the XLA FFI.
// xmf_source registers a text under a number (a hash of it), which the calls carry as the attribute "set": texts never change, and the handlers only launch
// kernels on the stream XLA hands over, so XLA can record them into its command buffers.
#include <cuda.h>
#include <nvrtc.h>

#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "xla/ffi/api/ffi.h"
#include "xm_ptx_cache.hpp"

namespace ffi = xla::ffi;

struct Fns { CUfunction fwd, bwd; CUmodule module; std::map<std::string, CUfunction> more; };
struct Set { std::string src; std::vector<char> bin; bool is_cubin; bool cache_hit; int lanes, F, J, XI, smem_fwd; bool fast; std::map<CUcontext, Fns> fns; };
static std::mutex MU;
static std::map<int, Set*> SETS;
static std::string ERR;
static const int NX = 76;

static int compute_smem_fwd(int F, int J, int XI) {
  int SX = NX + 1, SA = J + 1;
  int SXI = XI + ((XI % 2 == 0) ? 1 : 0);
  int SO = F + ((F % 2 == 0) ? 1 : 0);
  if (SXI % 32 == 0) SXI += 1;
  if (SO % 32 == 0) SO += 1;
  return 32 * (SX + SA + SXI + SO) * 4;
}

extern "C" void xmf_source(int set, const char* text, int lanes, int f, int j, int xi, int fast) {
  std::lock_guard<std::mutex> lock(MU);
  const char* sh_env = getenv("XMK_XMF_SH");
  int smem_fwd = (lanes > 0 && sh_env != nullptr && sh_env[0] == '1') ? compute_smem_fwd(f, j, xi) : 0;
  if (!SETS.count(set)) SETS[set] = new Set{text, {}, false, false, lanes, f, j, xi, smem_fwd, fast != 0, {}};
}

static bool compile(Set* s) {
  CUdevice dev; int ma = 8, mi = 0;
  if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
    cuDeviceGetAttribute(&ma, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&mi, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  }
  for (int pass = 0; pass < 2; ++pass) {  // a card newer than this NVRTC takes the text for compute 9.0
    char arch[64]; snprintf(arch, sizeof arch, "--gpu-architecture=compute_%d%d", ma, mi);
    const char* opts[] = {arch, "--use_fast_math"};
    if (xm_ptx_cache::load_or_compile("xmf", s->src.c_str(), ma, mi, s->fast ? 2 : 1, opts, s->bin, s->is_cubin, s->cache_hit, ERR)) return true;
    if (ma < 10) return false;
    ma = 9; mi = 0;
  }
  return false;
}

static const Fns* get_locked(Set* s, CUcontext ctx) {
  auto it = s->fns.find(ctx);
  if (it != s->fns.end()) return &it->second;
  if (s->bin.empty() && !compile(s)) return nullptr;
  CUmodule m; Fns f;
  if (cuModuleLoadData(&m, s->bin.data()) != CUDA_SUCCESS || cuModuleGetFunction(&f.fwd, m, "xmf_fwd") != CUDA_SUCCESS ||
      cuModuleGetFunction(&f.bwd, m, "xmf_bwd") != CUDA_SUCCESS) { ERR = "xmf: loading the module failed"; return nullptr; }
  if (s->smem_fwd > 0 && cuFuncSetAttribute(f.fwd, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, s->smem_fwd) != CUDA_SUCCESS) {
    ERR = "xmf: setting dynamic shared memory failed";
    return nullptr;
  }
  f.module = m;
  return &(s->fns[ctx] = f);
}

static const Fns* get(int set, Set** out) {
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) { ERR = "xmf: no current CUDA context"; return nullptr; }
  std::lock_guard<std::mutex> lock(MU);
  auto at = SETS.find(set);
  if (at == SETS.end()) { ERR = "xmf: no kernel text with the number that this program asks for"; return nullptr; }
  Set* s = *out = at->second;
  return get_locked(s, ctx);
}

// Pre-populate the disk/memory CUBIN cache and current context module without a throwaway JAX JIT.
// Returns: 1 = cache hit, 0 = compiled+cached, -1 = error.
extern "C" int xmf_prewarm(int set) {
  xm_ptx_cache::ScopedCtx sc;
  if (!sc.ok) { ERR = "xmf: prewarm could not obtain CUDA context"; return -1; }
  std::lock_guard<std::mutex> lock(MU);
  auto at = SETS.find(set);
  if (at == SETS.end()) { ERR = "xmf: unknown kernel set"; return -1; }
  Set* s = at->second;
  if (get_locked(s, sc.ctx) == nullptr) return -1;
  return s->cache_hit ? 1 : 0;
}

extern "C" int xmf_last_cache_hit(int set) {
  std::lock_guard<std::mutex> lock(MU);
  auto at = SETS.find(set);
  if (at == SETS.end() || at->second->bin.empty()) return -1;
  return (at->second->cache_hit ? 1 : 0) | (at->second->is_cubin ? 2 : 0);
}

extern "C" const char* xmf_last_error() { return ERR.c_str(); }

static bool rows(const ffi::AnyBuffer& b, int B, int w) { return b.element_count() == (size_t)B * w && b.element_type() == ffi::DataType::F32; }

static ffi::Error FwdImpl(CUstream stream, int32_t set, ffi::AnyBuffer X, ffi::AnyBuffer A, ffi::AnyBuffer Xi, ffi::AnyBuffer C, ffi::Result<ffi::AnyBuffer> O) {
  Set* s = nullptr;
  const Fns* f = get(set, &s);
  if (f == nullptr) return ffi::Error::Internal(ERR);
  int B = (int)X.dimensions()[0];
  if (!rows(X, B, NX) || !rows(A, B, s->J) || !rows(Xi, B, s->XI) || !rows(C, 2, s->F) || !rows(*O, B, s->F)) return ffi::Error::InvalidArgument("xmf_fwd: operand shapes or types do not match");
  void *a0 = X.untyped_data(), *a1 = A.untyped_data(), *a2 = Xi.untyped_data(), *a3 = C.untyped_data(), *o0 = O->untyped_data();
  void* args[] = {&a0, &a1, &a2, &a3, &o0, &B};
  unsigned gx = s->lanes == 0 ? (unsigned)((B + 3) / 4) : (s->smem_fwd > 0 ? (unsigned)((B + 31) / 32) : (unsigned)(s->lanes * ((B + 31) / 32)));
  unsigned tx = s->lanes == 0 ? 128u : (s->smem_fwd > 0 ? (unsigned)(32 * s->lanes) : 32u);
  unsigned sh = s->lanes == 0 ? 0u : (unsigned)s->smem_fwd;
  if (cuLaunchKernel(f->fwd, gx, 1, 1, tx, 1, 1, sh, stream, args, nullptr) != CUDA_SUCCESS) return ffi::Error::Internal("xmf_fwd: launch failed");
  return ffi::Error::Success();
}

static ffi::Error BwdImpl(CUstream stream, int32_t set, ffi::AnyBuffer X, ffi::AnyBuffer A, ffi::AnyBuffer Xi, ffi::AnyBuffer C, ffi::AnyBuffer GO,
                          ffi::Result<ffi::AnyBuffer> GX, ffi::Result<ffi::AnyBuffer> GA) {
  Set* s = nullptr;
  const Fns* f = get(set, &s);
  if (f == nullptr) return ffi::Error::Internal(ERR);
  int B = (int)X.dimensions()[0];
  if (!rows(X, B, NX) || !rows(A, B, s->J) || !rows(Xi, B, s->XI) || !rows(C, 2, s->F) || !rows(GO, B, s->F) || !rows(*GX, B, NX) || !rows(*GA, B, s->J))
    return ffi::Error::InvalidArgument("xmf_bwd: operand shapes or types do not match");
  void *a0 = X.untyped_data(), *a1 = A.untyped_data(), *a2 = Xi.untyped_data(), *a3 = C.untyped_data(), *a4 = GO.untyped_data(),
       *o0 = GX->untyped_data(), *o1 = GA->untyped_data();
  void* args[] = {&a0, &a1, &a2, &a3, &a4, &o0, &o1, &B};
  if (cuLaunchKernel(f->bwd, s->lanes ? (B + 31) / 32 : (B + 3) / 4, 1, 1, s->lanes ? 32 * s->lanes : 128, 1, 1, 0, stream, args, nullptr) != CUDA_SUCCESS) return ffi::Error::Internal("xmf_bwd: launch failed");
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XmfFwd, FwdImpl, ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Attr<int32_t>("set")
  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(XmfBwd, BwdImpl, ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Attr<int32_t>("set")
  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

// A kernel of the text with the number ``set`` by its name.
CUfunction xmf_kernel(int set, const char* name, std::string* error) {
  Set* s = nullptr;
  Fns* f = const_cast<Fns*>(get(set, &s));
  if (f == nullptr) { *error = ERR; return nullptr; }
  std::lock_guard<std::mutex> lock(MU);
  CUfunction& fn = f->more[name];
  if (fn == nullptr && cuModuleGetFunction(&fn, f->module, name) != CUDA_SUCCESS) { fn = nullptr; *error = std::string("xmc: no kernel ") + name; }
  return fn;
}

// xmc: a kernel of native/chain.cuh or native/chain_step.cuh by its name. Its arguments are the operands, the results, the number of rows, the step k,
// whether it is the last one, and a bound. xmimic/chain.py knows the shapes and checks them.
static ffi::Error ChainImpl(CUstream stream, int32_t set, std::string_view kernel, int32_t blocks, int32_t threads, int32_t rows, int32_t k, int32_t last, float most,
                            ffi::RemainingArgs args, ffi::RemainingRets rets) {
  std::string error;
  CUfunction fn = xmf_kernel(set, std::string(kernel).c_str(), &error);
  if (fn == nullptr) return ffi::Error::Internal(error);
  void *data[24], *list[28];
  size_t n = 0;
  if (args.size() + rets.size() > 24) return ffi::Error::InvalidArgument("xmc: too many arrays");
  for (size_t i = 0; i < args.size(); ++i) { auto b = args.get<ffi::AnyBuffer>(i); if (!b.has_value()) return b.error(); data[n] = b->untyped_data(); list[n] = &data[n]; ++n; }
  for (size_t i = 0; i < rets.size(); ++i) { auto b = rets.get<ffi::AnyBuffer>(i); if (!b.has_value()) return b.error(); data[n] = (*b)->untyped_data(); list[n] = &data[n]; ++n; }
  list[n++] = &rows; list[n++] = &k; list[n++] = &last; list[n++] = &most;
  if (cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, list, nullptr) != CUDA_SUCCESS) return ffi::Error::Internal("xmc: launch failed: " + std::string(kernel));
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(Xmc, ChainImpl, ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Attr<int32_t>("set").Attr<std::string_view>("kernel").Attr<int32_t>("blocks")
  .Attr<int32_t>("threads").Attr<int32_t>("rows").Attr<int32_t>("k").Attr<int32_t>("last").Attr<float>("most").RemainingArgs().RemainingRets());
