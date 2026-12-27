// Disk cache for NVRTC-compiled PTX linked into native SASS CUBINs (shared by xmk.cpp and xmf.cpp).
// Enabled when XMIMIC_PTX_CACHE != "0" and either XMIMIC_PTX_CACHE_DIR or XMIMIC_AOT_CACHE_DIR is set.
#pragma once

#include <cuda.h>
#include <nvrtc.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace xm_ptx_cache {

inline std::string cache_dir() {
  const char* en = std::getenv("XMIMIC_PTX_CACHE");
  if (en != nullptr && en[0] == '0' && en[1] == '\0') return "";
  const char* pdir = std::getenv("XMIMIC_PTX_CACHE_DIR");
  if (pdir != nullptr && pdir[0] != '\0') return std::string(pdir);
  const char* adir = std::getenv("XMIMIC_AOT_CACHE_DIR");
  if (adir != nullptr && adir[0] != '\0') return std::string(adir) + "/ptx_cache";
  return "";
}

inline bool mkdirs(const std::string& path) {
  if (path.empty()) return false;
  std::string cur;
  cur.reserve(path.size());
  for (size_t i = 0; i < path.size(); ++i) {
    char c = path[i];
    cur.push_back(c);
    if ((c == '/' && i > 0) || i + 1 == path.size()) {
      if (::mkdir(cur.c_str(), 0775) != 0 && errno != EEXIST) return false;
    }
  }
  struct stat st;
  return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline void dual_hash(const void* data, size_t n, uint64_t& h1, uint64_t& h2) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  h1 = 14695981039346656037ULL;
  h2 = 0x243f6a8885a308d3ULL;
  for (size_t i = 0; i < n; ++i) {
    h1 ^= p[i];
    h1 *= 1099511628211ULL;
    h2 = splitmix64(h2 ^ (uint64_t(p[i]) + (i * 0x9e3779b9ULL)));
  }
}

inline void hash_str(uint64_t& h1, uint64_t& h2, const char* s, size_t n) {
  uint64_t a = 0, b = 0;
  dual_hash(s, n, a, b);
  h1 = splitmix64(h1 ^ a);
  h2 = splitmix64(h2 ^ b ^ n);
}

inline bool read_file(const std::string& path, std::vector<char>& out, bool ensure_nul) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  if (std::fseek(f, 0, SEEK_END) != 0) {
    std::fclose(f);
    return false;
  }
  long sz = std::ftell(f);
  if (sz <= 0 || std::fseek(f, 0, SEEK_SET) != 0) {
    std::fclose(f);
    return false;
  }
  out.resize(static_cast<size_t>(sz) + (ensure_nul ? 1 : 0));
  size_t rd = std::fread(out.data(), 1, static_cast<size_t>(sz), f);
  std::fclose(f);
  if (rd != static_cast<size_t>(sz)) {
    out.clear();
    return false;
  }
  if (ensure_nul && out[static_cast<size_t>(sz) - 1] != '\0') out[static_cast<size_t>(sz)] = '\0';
  else if (ensure_nul) out.resize(static_cast<size_t>(sz));
  return true;
}

inline bool write_file_atomic(const std::string& path, const void* data, size_t n) {
  size_t tid = std::hash<std::thread::id>{}(std::this_thread::get_id());
  char suffix[64];
  std::snprintf(suffix, sizeof suffix, ".tmp.%ld.%zx", static_cast<long>(::getpid()), tid);
  std::string tmp = path + suffix;
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (f == nullptr) return false;
  size_t wr = std::fwrite(data, 1, n, f);
  int fc = std::fflush(f);
  int cl = std::fclose(f);
  if (wr != n || fc != 0 || cl != 0) {
    std::remove(tmp.c_str());
    return false;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    return false;
  }
  return true;
}

inline bool link_ptx_to_cubin(const std::string& ptx, std::vector<char>& cubin_out) {
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) return false;
  CUlinkState link = nullptr;
  if (cuLinkCreate(0, nullptr, nullptr, &link) != CUDA_SUCCESS || link == nullptr) return false;
  size_t ptx_len = std::strlen(ptx.c_str()) + 1;
  if (ptx_len <= 1 || cuLinkAddData(link, CU_JIT_INPUT_PTX, const_cast<char*>(ptx.c_str()), ptx_len, "xm.ptx", 0, nullptr, nullptr) != CUDA_SUCCESS) {
    cuLinkDestroy(link);
    return false;
  }
  void* cubin = nullptr;
  size_t cubin_sz = 0;
  if (cuLinkComplete(link, &cubin, &cubin_sz) != CUDA_SUCCESS || cubin == nullptr || cubin_sz == 0) {
    cuLinkDestroy(link);
    return false;
  }
  const char* cb = static_cast<const char*>(cubin);
  cubin_out.assign(cb, cb + cubin_sz);
  cuLinkDestroy(link);
  return true;
}

inline std::string make_key_path(const std::string& dir, const char* tag, const char* src, int ma, int mi, int d_ma, int d_mi, int nopts,
                                 const char* const* opts, int nv_maj, int nv_min, int drv_ver) {
  size_t src_len = std::strlen(src);
  uint64_t h1 = 0x517cc1b727220a95ULL, h2 = 0xa0761d6478bd642fULL;
  hash_str(h1, h2, tag, std::strlen(tag));
  hash_str(h1, h2, src, src_len);
  std::string flag_tag;
  for (int i = 0; i < nopts; ++i) {
    if (opts[i] != nullptr) {
      hash_str(h1, h2, opts[i], std::strlen(opts[i]));
      flag_tag.push_back('_');
      for (const char* c = opts[i]; *c != '\0'; ++c) {
        if ((*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || (*c >= '0' && *c <= '9')) flag_tag.push_back(*c);
      }
    }
  }
  uint64_t fh1 = 0x123456789abcdef0ULL, fh2 = 0xfedcba9876543210ULL;
  hash_str(fh1, fh2, flag_tag.c_str(), flag_tag.size());
  char buf[512];
  std::snprintf(buf, sizeof buf, "%s/%s_sm%d%d_dev%d%d_nv%d_%d_drv%d_f%08x_%zu_%016llx_%016llx",
                dir.c_str(), tag, ma, mi, d_ma, d_mi, nv_maj, nv_min, drv_ver, static_cast<unsigned>(fh1 ^ fh2), src_len,
                static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h2));
  return std::string(buf);
}

inline bool load_or_compile(const char* tag, const char* src, int ma, int mi, int nopts, const char* const* opts,
                            std::vector<char>& out_bin, bool& out_is_cubin, bool& out_cache_hit, std::string& err) {
  out_bin.clear();
  out_is_cubin = false;
  out_cache_hit = false;

  int nv_maj = 0, nv_min = 0, drv_ver = 0;
  nvrtcVersion(&nv_maj, &nv_min);
  cuDriverGetVersion(&drv_ver);
  int d_ma = ma, d_mi = mi;
  CUdevice dev;
  if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
    cuDeviceGetAttribute(&d_ma, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&d_mi, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  }

  std::string dir = cache_dir();
  std::string base;
  if (!dir.empty()) {
    base = make_key_path(dir, tag, src, ma, mi, d_ma, d_mi, nopts, opts, nv_maj, nv_min, drv_ver);
    if (read_file(base + ".cubin", out_bin, false)) {
      out_is_cubin = true;
      out_cache_hit = true;
      return true;
    }
    if (read_file(base + ".ptx", out_bin, true)) {
      out_is_cubin = false;
      out_cache_hit = true;
      return true;
    }
  }

  nvrtcProgram prog;
  if (nvrtcCreateProgram(&prog, src, "xm_kernels.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) {
    err = std::string(tag) + ": nvrtcCreateProgram failed";
    return false;
  }
  if (nvrtcCompileProgram(prog, nopts, opts) != NVRTC_SUCCESS) {
    size_t ls = 0;
    nvrtcGetProgramLogSize(prog, &ls);
    std::string lg(ls, '\0');
    nvrtcGetProgramLog(prog, &lg[0]);
    nvrtcDestroyProgram(&prog);
    err = std::string(tag) + ": NVRTC compile failed: " + lg.substr(0, 2000);
    return false;
  }
  size_t ps = 0;
  nvrtcGetPTXSize(prog, &ps);
  std::string ptx(ps, '\0');
  nvrtcGetPTX(prog, &ptx[0]);
  nvrtcDestroyProgram(&prog);

  // With the disk cache off, preserve the original PTX -> cuModuleLoadData path.
  if (!base.empty() && link_ptx_to_cubin(ptx, out_bin)) {
    out_is_cubin = true;
    if (!base.empty() && mkdirs(dir)) write_file_atomic(base + ".cubin", out_bin.data(), out_bin.size());
    return true;
  }
  size_t ptx_bytes = std::strlen(ptx.c_str()) + 1;
  out_bin.assign(ptx.c_str(), ptx.c_str() + ptx_bytes);
  out_is_cubin = false;
  if (!base.empty() && mkdirs(dir)) write_file_atomic(base + ".ptx", out_bin.data(), out_bin.size());
  return true;
}

// Acquire a CUDA context on the current thread if none exists (used by prewarm helpers).
struct ScopedCtx {
  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  bool pushed = false;
  bool ok = false;
  ScopedCtx() {
    CUcontext cur = nullptr;
    if (cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur != nullptr) {
      ctx = cur;
      ok = true;
      return;
    }
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return;
    if (cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS || ctx == nullptr) return;
    if (cuCtxPushCurrent(ctx) != CUDA_SUCCESS) {
      cuDevicePrimaryCtxRelease(dev);
      ctx = nullptr;
      return;
    }
    pushed = true;
    ok = true;
  }
  ~ScopedCtx() {
    if (pushed) {
      CUcontext popped = nullptr;
      cuCtxPopCurrent(&popped);
      cuDevicePrimaryCtxRelease(dev);
    }
  }
};

}  // namespace xm_ptx_cache
