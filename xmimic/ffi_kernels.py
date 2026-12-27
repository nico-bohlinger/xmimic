"""Own CUDA kernels of the fast learner, called through the XLA FFI (native/xmk.cpp, built by native/build.sh).

The library is optional: without it (or on the CPU) ``available()`` is False and fast_nets uses its JAX forms of the same
math. The handlers are registered as command-buffer compatible, so XLA records their kernel launches into its CUDA graphs.
"""

from __future__ import annotations

import ctypes
import os
import threading

import jax
import jax.numpy as jnp
import numpy as np

_LIB = None
_ERR = None
MODE = "none"
BARRIER = False
BODY = None  # native/bin/libxmf.so
_LOCK = threading.Lock()
HANDLERS = []  # (library, symbol, name, traits) of everything registered here, for ahead.py


def _register_cmd_buffer(name: str, handler_addr: int) -> None:
    """Register an FFI handler for CUDA WITH the command-buffer trait. jaxlib 0.7.2's Python route refuses traits for the
    CUDA plugin ("The plugin does not support custom call traits"), but the plugin's PJRT FFI extension takes them: walk
    the extension list of GetPjrtApi() to the FFI extension (type 5: base + three function pointers) and call its
    register_handler (xla/pjrt/c/pjrt_c_api_ffi_extension.h, PJRT_FFI_Register_Handler_Args)."""
    import jax_plugins.xla_cuda12 as plug

    so = ctypes.CDLL(os.path.join(os.path.dirname(plug.__file__), "xla_cuda_plugin.so"))  # the handle JAX already holds
    so.GetPjrtApi.restype = ctypes.c_void_p
    api = so.GetPjrtApi()

    class Base(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("type", ctypes.c_int), ("next", ctypes.c_void_p)]

    class Args(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("target_name", ctypes.c_char_p), ("target_name_size", ctypes.c_size_t),
                    ("handler", ctypes.c_void_p), ("platform_name", ctypes.c_char_p), ("platform_name_size", ctypes.c_size_t),
                    ("traits", ctypes.c_uint32)]  # fmt: skip

    ext, seen = ctypes.cast(api + 8, ctypes.POINTER(ctypes.c_void_p))[0], []
    while ext:
        base = Base.from_address(ext)
        seen.append((base.type, base.struct_size))
        if base.type == 5 and base.struct_size == ctypes.sizeof(Base) + 3 * ctypes.sizeof(ctypes.c_void_p):
            break
        ext = base.next
    if not ext:
        raise RuntimeError(f"no PJRT FFI extension with register_handler (extensions: {seen})")
    fn = ctypes.cast(ext + ctypes.sizeof(Base) + 2 * ctypes.sizeof(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))[0]
    nm, pf = name.encode(), b"CUDA"
    args = Args(ctypes.sizeof(Args), nm, len(nm), handler_addr, pf, len(pf), 1)
    err = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(Args))(fn)(ctypes.byref(args))
    if err:
        raise RuntimeError(f"PJRT register_handler returned an error for {name}")


def _load():
    if _LIB is None and _ERR is None:
        with _LOCK:  # several programs are loaded at once
            _register()


def _register():
    global _LIB, _ERR, MODE
    if _LIB is not None or _ERR is not None:
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.environ.get("XMIMIC_FFI_LIB") or os.path.join(root, "native", "bin", "libxmk.so")
    try:
        if jax.default_backend() != "gpu":  # also initializes the backends, so the CUDA plugin is loaded
            raise RuntimeError("backend " + jax.default_backend())
        lib = ctypes.CDLL(path)
        _handlers = (
            ("xm_ln_silu_bwd", lib.XmLnSiluBwd),
            ("xm_step_fwd", lib.XmStepFwd),
            ("xm_step_bwd", lib.XmStepBwd),
            ("xm_step_wm_fwd", lib.XmStepWmFwd),
            ("xm_step_wm_bwd", lib.XmStepWmBwd),
            ("xm_step_sd_fwd", lib.XmStepSdFwd),
            ("xm_step_sd_bwd", lib.XmStepSdBwd),
            ("xm_step_wm_sd_fwd", lib.XmStepWmSdFwd),
            ("xm_step_wm_sd_bwd", lib.XmStepWmSdBwd),
            ("xm_rms_silu_fwd", lib.XmRmsSiluFwd),
            ("xm_rms_silu_bwd", lib.XmRmsSiluBwd),
            ("xm_rms_silu_bwdg", lib.XmRmsSiluBwdG),
            ("xm_bias_elu_fwd", lib.XmBiasEluFwd),
            ("xm_bias_elu_bwd", lib.XmBiasEluBwd),
            ("xm_gclip_bwd4", lib.XmGclipBwd4),
            ("xm_gclip_rms_bwd4", lib.XmGclipRmsBwd4),
            ("xm_gclip_med_scale", lib.XmGclipMedScale),
            ("xm_dec_to_wm_fwd", lib.XmDecToWmFwd),
            ("xm_dec_to_wm_bwd", lib.XmDecToWmBwd),
            ("xm_dec_to_wm_body_fwd", lib.XmDecToWmBodyFwd),
            ("xm_dec_to_wm_body_bwd", lib.XmDecToWmBodyBwd),
            ("xm_hn_shift_fwd", lib.XmHnShiftFwd),
            ("xm_hn_shift_bwd", lib.XmHnShiftBwd),
        )
        if os.environ.get("XMIMIC_FFI_NOCB", "0") == "1":
            for _nm, _sym in _handlers:
                jax.ffi.register_ffi_target(_nm, jax.ffi.pycapsule(_sym), platform="CUDA")
            MODE = "plain"
        else:
            for _nm, _sym in _handlers:
                _register_cmd_buffer(_nm, ctypes.cast(_sym, ctypes.c_void_p).value)
            MODE = "cmd_buffer"
            HANDLERS.extend((path, _sym.__name__, _nm, 1) for _nm, _sym in _handlers)
        # generation 12: the same copy handler under a second name WITHOUT the command-buffer trait. XLA cannot record it
        # into a CUDA graph, so it ends the graph before it and a new one starts after it (fast_nets.cb_barrier).
        global BARRIER
        try:
            jax.ffi.register_ffi_target("xm_barrier", jax.ffi.pycapsule(lib.XmStack), platform="CUDA")
            BARRIER = True
            HANDLERS.append((path, "XmStack", "xm_barrier", 0))
        except Exception as e:  # noqa: BLE001  (the other kernels stay usable)
            BARRIER = False
            print(f"xm_barrier not registered: {e!r}", flush=True)
        body = os.path.join(root, "native", "bin", "libxmf.so")
        if os.path.exists(body):  # the kernels of --wm_body: a stored program finds their names here, their text comes from body_features.load
            global BODY
            BODY = ctypes.CDLL(body)
            for _nm, _sym in (("xmf_fwd", BODY.XmfFwd), ("xmf_bwd", BODY.XmfBwd), ("xmc", BODY.Xmc), ("xmr_fwd", BODY.XmrForward), ("xmr_bwd", BODY.XmrBackward)):
                _register_cmd_buffer(_nm, ctypes.cast(_sym, ctypes.c_void_p).value)
                HANDLERS.append((body, _sym.__name__, _nm, 1))
            BODY.xmr_use(*(ctypes.cast(x, ctypes.c_void_p) for x in (lib.xmk_rms_silu, lib.xmk_bias_elu)))
            if "native" in os.environ.get("XMIMIC_FAST_OPTS", "").split(","):  # cuBLAS for native/rollout.cpp: impossible later, while XLA records a graph
                if any([BODY.xmr_ready(dev.local_hardware_id) for dev in jax.local_devices()]):
                    raise RuntimeError("xmr_ready: no cuBLAS handle")
        _LIB = lib
        # compile the kernels now and load them into the CUDA context of EVERY card (the module is per context), in a
        # program too small for a CUDA graph (not inside a stream capture).
        # This loader runs WHILE A TRAINING PROGRAM IS TRACED (fast_nets.py calls available() under jit): without
        # ensure_compile_time_eval the small program is staged into that trace as dead code and never runs, and the first
        # training call compiles the kernel text with NVRTC and loads the module inside the clock.
        if os.environ.get("XMIMIC_KERNELS_BESIDE", "1") == "1":  # stored programs need the names now and the code at their first call: they wait for it there (get_mod)
            threading.Thread(target=_compile, daemon=True).start()
        else:
            _compile()
    except Exception as e:  # noqa: BLE001  (no library, no GPU: the JAX forms are used)
        _LIB, _ERR = None, repr(e)
        print(f"[xmimic.ffi_kernels] WARNING: FFI library disabled ({_ERR})", flush=True)


def _compile():
    tiny = jax.jit(lambda *a: ln_silu_bwd(*a, rows_per_block=8, cpt=1))
    with jax.ensure_compile_time_eval():
        for dev in jax.devices():
            z = jax.device_put(np.zeros((8, 32), jnp.bfloat16), dev)
            v = jax.device_put(np.zeros((32,), np.float32), dev)
            jax.block_until_ready(tiny(z, z, v, v, v))


def available() -> bool:
    _load()
    return _LIB is not None and jax.default_backend() == "gpu"


def why_not() -> str:
    _load()
    return _ERR or ("ok, registered as " + MODE)


def pick_cpt(n: int, want: int | None = None) -> int:
    """Columns per thread for a layer of width n: the largest of 8, 4, 2, 1 (at most ``want``) that leaves whole warps.
    0 = the kernel does not take this width (the JAX form is used)."""
    want = want or int(os.environ.get("XMIMIC_FFI_CPT", "8"))
    for c in (8, 4, 2, 1):
        if c <= want and n % c == 0 and (n // c) % 32 == 0 and n // c <= 1024:
            return c
    return 0


def ln_silu_bwd(da, u, bd, g, lb, rows_per_block: int | None = None, cpt: int | None = None):
    """(dh bf16 (B,N), sums fp32 (3,N)) of native/xmk.cpp xm_ln_silu_bwd. sums = column sums of [bf16(dh), dy xh, dy]."""
    B, N = u.shape
    rb = rows_per_block or int(os.environ.get("XMIMIC_FFI_RB", "4"))
    nblk = -(-B // rb)
    out = (jax.ShapeDtypeStruct((B, N), jnp.bfloat16), jax.ShapeDtypeStruct((3, N), jnp.float32), jax.ShapeDtypeStruct((nblk, 3, N), jnp.float32))
    cpt = pick_cpt(N, cpt)  # columns per thread
    assert cpt > 0, f"xm_ln_silu_bwd does not take the width {N}"
    dh, sums, _ = jax.ffi.ffi_call("xm_ln_silu_bwd", out)(da, u, bd, g, lb, cpt=np.int32(cpt))
    return dh, sums


def can_rms(n: int) -> bool:
    """True when native/xmk.cpp xm_rms_silu_fwd / xm_rms_silu_bwd take a layer of width n (N=384 or multiple of 256)."""
    return (n == 384 or n % 256 == 0) and n <= 8192 and available()


def rms_silu_fwd(u, bd, g):
    """(a bf16 (B,N), rs fp32 (B)) of native/xmk.cpp xm_rms_silu_fwd: a = bf16(silu((f32(u) + bd) * rs * g)), rs = rsqrt(mean((u + bd)^2) + 1e-5)."""
    out = (jax.ShapeDtypeStruct(u.shape, jnp.bfloat16), jax.ShapeDtypeStruct(u.shape[:1], jnp.float32))
    return jax.ffi.ffi_call("xm_rms_silu_fwd", out)(u, bd, g)


def rms_silu_bwd(da, u, bd, g, rs):
    """dh bf16 (B,N) of native/xmk.cpp xm_rms_silu_bwd: the cotangent of u for the bf16 cotangent da of a."""
    return jax.ffi.ffi_call("xm_rms_silu_bwd", jax.ShapeDtypeStruct(u.shape, jnp.bfloat16))(da, u, bd, g, rs)


def rms_silu_bwdg(da, u, bd, g, rs):
    """(dh bf16 (B,N), dg fp32 (N)) of native/xmk.cpp xm_rms_silu_bwdg: the cotangent of u and the gain gradient for the bf16 cotangent da of a."""
    B, N = u.shape
    out = (jax.ShapeDtypeStruct((B, N), jnp.bfloat16), jax.ShapeDtypeStruct((N,), jnp.float32), jax.ShapeDtypeStruct(((B + 1) // 2, N), jnp.float32))
    dh, dg, _ = jax.ffi.ffi_call("xm_rms_silu_bwdg", out)(da, u, bd, g, rs)
    return dh, dg


STEP_J, STEP_X, STEP_Y, STEP_O, STEP_F, STEP_C = 29, 76, 70, 99, 71, 509


def can_stack(x) -> bool:
    """True when the copy handler XmStack of native/xmk.cpp takes arrays like ``x`` (library loaded, byte size a multiple of 16)."""
    return available() and x.size > 0 and (x.size * x.dtype.itemsize) % 16 == 0


def barrier_ok() -> bool:
    return available() and BARRIER


def barrier(x):
    """An identity copy of ``x`` that XLA cannot record into a CUDA graph (target xm_barrier, see _load). Bitwise the same
    values. Not differentiable (fast_nets.cb_barrier wraps it)."""
    out = jax.ShapeDtypeStruct((1,) + tuple(x.shape), x.dtype)
    return jax.ffi.ffi_call("xm_barrier", out)(x)[0]


def can_step(X, a) -> bool:
    """True when native/xmk.cpp xm_step_fwd / xm_step_bwd take this state layout (library loaded, 29 joints, one row axis)."""
    return available() and X.ndim == 2 and X.shape[-1] == STEP_X and a.shape[-1] == STEP_J and X.dtype == jnp.float32


def step_fwd(X, y, a, rr, nz, dq0, C, strapdown: bool = False):
    """(X1 (B,76), O (B,99), FT (B,71)) of native/xmk.cpp xm_step[_sd]_fwd (see tools/gen_step_kernel.py for the block)."""
    B = X.shape[0]
    f32 = jnp.float32
    out = (jax.ShapeDtypeStruct((B, STEP_X), f32), jax.ShapeDtypeStruct((B, STEP_O), f32), jax.ShapeDtypeStruct((B, STEP_F), f32))
    return jax.ffi.ffi_call("xm_step_sd_fwd" if strapdown else "xm_step_fwd", out)(X, y, a, rr, nz, dq0, C)


def step_bwd(X, y, rr, C, gX1, gO, gFT, strapdown: bool = False):
    """(dX (B,76), dy (B,70), da (B,29)): the reverse sweep of step_fwd for the cotangents of its three outputs."""
    B = X.shape[0]
    f32 = jnp.float32
    out = (jax.ShapeDtypeStruct((B, STEP_X), f32), jax.ShapeDtypeStruct((B, STEP_Y), f32), jax.ShapeDtypeStruct((B, STEP_J), f32))
    return jax.ffi.ffi_call("xm_step_sd_bwd" if strapdown else "xm_step_bwd", out)(X, y, rr, C, gX1, gO, gFT)


def step_wm_fwd(X, y, C, strapdown: bool = False):
    """(X1 (B,76), FT (B,71)) of lightweight WM-only step kernel (zero O/RR/NZ/DQ0/A)."""
    B, f32 = X.shape[0], jnp.float32
    out = (jax.ShapeDtypeStruct((B, STEP_X), f32), jax.ShapeDtypeStruct((B, STEP_F), f32))
    return jax.ffi.ffi_call("xm_step_wm_sd_fwd" if strapdown else "xm_step_wm_fwd", out)(X, y, C)


def step_wm_bwd(X, y, C, gX1, gFT, strapdown: bool = False):
    """(dX (B,76), dy (B,70)) of lightweight WM-only step kernel."""
    B, f32 = X.shape[0], jnp.float32
    out = (jax.ShapeDtypeStruct((B, STEP_X), f32), jax.ShapeDtypeStruct((B, STEP_Y), f32))
    return jax.ffi.ffi_call("xm_step_wm_sd_bwd" if strapdown else "xm_step_wm_bwd", out)(X, y, C, gX1, gFT)


def can_bias_elu(n: int) -> bool:
    return n >= 8 and (n % 8 == 0) and available()


def bias_elu_fwd(u, b):
    """bf16(elu(f32(u) + b)) via uint4-vectorized native/xmk.cpp xm_bias_elu_fwd_v8."""
    return jax.ffi.ffi_call("xm_bias_elu_fwd", jax.ShapeDtypeStruct(u.shape, jnp.bfloat16))(u, b)


def bias_elu_bwd(da, a):
    """bf16(f32(da) * (min(f32(a), 0) + 1)) via uint4-vectorized native/xmk.cpp xm_bias_elu_bwd_v8."""
    return jax.ffi.ffi_call("xm_bias_elu_bwd", jax.ShapeDtypeStruct(a.shape, jnp.bfloat16))(da, a)


def gclip_bwd4(g0, g1, g2, g3, k):
    """Fused O(B) exact-median row-norm clip for 4 2D fp32/bf16 carry leaves (zero (B,B) allocation)."""
    B = g0.shape[0]
    bf_mask = sum((1 << i) for i, x in enumerate((g0, g1, g2, g3)) if x.dtype == jnp.bfloat16)
    out = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (g0, g1, g2, g3)) + (
        jax.ShapeDtypeStruct((B,), jnp.float32),
        jax.ShapeDtypeStruct((B,), jnp.float32),
    )
    res = jax.ffi.ffi_call("xm_gclip_bwd4", out)(g0, g1, g2, g3, jnp.asarray(k, jnp.float32), bf_mask=np.int32(bf_mask))
    return res[:4]


def gclip_rms_bwd4(g0, g1, g2, g3, k):
    """Fused O(B) RMS row-norm clip for 4 2D fp32/bf16 carry leaves."""
    B = g0.shape[0]
    bf_mask = sum((1 << i) for i, x in enumerate((g0, g1, g2, g3)) if x.dtype == jnp.bfloat16)
    out = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (g0, g1, g2, g3)) + (
        jax.ShapeDtypeStruct((B,), jnp.float32),
        jax.ShapeDtypeStruct((B,), jnp.float32),
    )
    res = jax.ffi.ffi_call("xm_gclip_rms_bwd4", out)(g0, g1, g2, g3, jnp.asarray(k, jnp.float32), bf_mask=np.int32(bf_mask))
    return res[:4]


def gclip_med_scale(n, k):
    """Exact O(B) median clip scale s = min(1, k * median(n) / (n + 1e-30)) via 4-pass radix select."""
    return jax.ffi.ffi_call("xm_gclip_med_scale", jax.ShapeDtypeStruct(n.shape, jnp.float32))(n, jnp.asarray(k, jnp.float32))


def dec_to_wm_fwd(a_raw, gr, ft, a_m, a_inv, xi_norm):
    B, J, NF, NX = a_raw.shape[0], a_raw.shape[1], ft.shape[1], xi_norm.shape[1]
    out = (jax.ShapeDtypeStruct((B, J), jnp.float32), jax.ShapeDtypeStruct((B, NF + J + NX), jnp.bfloat16))
    return jax.ffi.ffi_call("xm_dec_to_wm_fwd", out)(a_raw, gr, ft, a_m, a_inv, xi_norm)


def dec_to_wm_bwd(da, dxw, a_inv, nf):
    B, J = da.shape[0], da.shape[1]
    out = (jax.ShapeDtypeStruct((B, J), jnp.float32), jax.ShapeDtypeStruct((B, nf), jnp.float32))
    return jax.ffi.ffi_call("xm_dec_to_wm_bwd", out)(da, dxw, a_inv)


def dec_to_wm_body_fwd(a, ft, a_m, a_inv, xi_norm, bf_out):
    B, J, NF, NX, NB = a.shape[0], a.shape[1], ft.shape[1], xi_norm.shape[1], bf_out.shape[1]
    out = jax.ShapeDtypeStruct((B, NF + J + NX + NB), jnp.bfloat16)
    return jax.ffi.ffi_call("xm_dec_to_wm_body_fwd", out)(a, ft, a_m, a_inv, xi_norm, bf_out)


def dec_to_wm_body_bwd(dxw, a_inv, nf, nb):
    B, J = dxw.shape[0], a_inv.shape[0]
    out = (
        jax.ShapeDtypeStruct((B, J), jnp.float32),
        jax.ShapeDtypeStruct((B, nf), jnp.float32),
        jax.ShapeDtypeStruct((B, nb), jnp.float32),
    )
    return jax.ffi.ffi_call("xm_dec_to_wm_body_bwd", out)(dxw, a_inv)


def hn_shift_fwd(hn, o1n):
    return jax.ffi.ffi_call("xm_hn_shift_fwd", jax.ShapeDtypeStruct(hn.shape, jnp.bfloat16))(hn, o1n)


def hn_shift_bwd(dhn1, d):
    B = dhn1.shape[0]
    out = (jax.ShapeDtypeStruct(dhn1.shape, jnp.bfloat16), jax.ShapeDtypeStruct((B, d), jnp.float32))
    return jax.ffi.ffi_call("xm_hn_shift_bwd", out)(dhn1)
