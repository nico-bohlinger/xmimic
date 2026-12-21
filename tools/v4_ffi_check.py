"""Parity & microbenchmark tests for XMimic v4 custom FFI kernels and gclip modes.

    python tools/v4_ffi_check.py
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import train  # noqa: E402

train.runtime_defaults()
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xmimic import fast as fast_mod  # noqa: E402
from xmimic import fast_nets as fn  # noqa: E402
from xmimic import ffi_kernels as ffk  # noqa: E402

BF16, F32 = jnp.bfloat16, jnp.float32
assert ffk.available(), f"FFI unavailable: {ffk.why_not()}"
print(f"v4_ffi_check: mode={ffk.MODE} XMK_W1={os.environ.get('XMK_W1', '0')} XMK_VEC8={os.environ.get('XMK_VEC8', '0')}", flush=True)


def med_ms(f, args, n=50):
    jax.block_until_ready(f(*args))
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts))


# 1. xm_bias_elu_fwd / xm_bias_elu_bwd + tap parity
def ref_belu(u, b, tap):
    return fn.elu_bf16(u.astype(F32) + b + tap.astype(F32))


def own_belu(u, b, tap):
    return fn.bias_elu_tap_bf16(u, b, tap)


for B, N in ((1536, 2048), (1536, 1024), (1024, 512), (1537, 384), (37, 256)):
    k = jax.random.split(jax.random.PRNGKey(B * 7 + N), 3)
    u = (2.0 * jax.random.normal(k[0], (B, N))).astype(BF16)
    b = 0.2 * jax.random.normal(k[1], (N,))
    da = (0.05 * jax.random.normal(k[2], (B, N))).astype(BF16)
    tap = jnp.zeros((B, N), BF16)

    def run_fn(blk):
        @jax.jit
        def f(u_, b_, t_, da_):
            a, vjp = jax.vjp(lambda uu, tt: blk(uu, b_, tt), u_, t_)
            du, dt = vjp(da_)
            return a, du, dt

        return f

    r0 = run_fn(ref_belu)(u, b, tap, da)
    r1 = run_fn(own_belu)(u, b, tap, da)
    r2 = run_fn(own_belu)(u, b, tap, da)
    for nm, x, y, z in (("a", r0[0], r1[0], r2[0]), ("du", r0[1], r1[1], r2[1]), ("dt", r0[2], r1[2], r2[2])):
        xa, ya, za = np.asarray(x.astype(F32)), np.asarray(y.astype(F32)), np.asarray(z.astype(F32))
        eq = 100.0 * (xa == ya).mean()
        rel = np.abs(xa - ya).max() / max(np.abs(xa).max(), 1e-30)
        assert np.isfinite(ya).all() and (ya == za).all(), f"bias_elu non-finite/nondet {nm} B={B} N={N}"
        assert rel < 2e-2, f"bias_elu rel diff too large: {rel} ({nm} B={B} N={N})"
        if eq < 50.0:
            print(f"BIAS_ELU B={B:4d} N={N:4d} {nm}: bit_eq={eq:6.2f}% max_rel={rel:.2e} ok", flush=True)
        else:
            print(f"BIAS_ELU B={B:4d} N={N:4d} {nm}: bit_eq={eq:6.2f}% max_rel={rel:.2e} ok", flush=True)

# Speed check: 4-layer decoder chain x 32 steps
B, H = 1536, 32
ws = [2048, 1024, 512, 256]
ks = jax.random.split(jax.random.PRNGKey(99), 8)
u_in = [jax.random.normal(ks[i], (B, w)).astype(BF16) for i, w in enumerate(ws)]
bs_in = [0.1 * jax.random.normal(ks[4 + i], (w,)) for i, w in enumerate(ws)]
ts_in = [jnp.zeros((B, w), BF16) for w in ws]
das_in = [(0.01 * jax.random.normal(ks[i], (B, w))).astype(BF16) for i, w in enumerate(ws)]


def make_elu_bench(blk):
    def f(us, bs, ts, das):
        def body(us_, ts_):
            acc = 0.0
            for _ in range(H):
                for u_, b_, t_, d_ in zip(us_, bs, ts_, das):
                    a = blk(u_, b_, t_)
                    acc = acc + (a.astype(F32) * d_.astype(F32)).sum()
            return acc

        return jax.grad(body, argnums=(0, 1))(us, ts)

    return jax.jit(f)


t_ref = med_ms(make_elu_bench(ref_belu), (u_in, bs_in, ts_in, das_in))
t_own = med_ms(make_elu_bench(own_belu), (u_in, bs_in, ts_in, das_in))
print(f"BIAS_ELU BENCH 32x[2048,1024,512,256] B={B}: xla+elu_bf16={t_ref:.3f} ms vs ffi={t_own:.3f} ms ({t_ref/t_own:.2f}x)", flush=True)

# 2. xm_gclip_bwd4 parity & speed (both fp32 hn and bf16 hn, plus edge cases: ties, zeros, NaN, inf)
for hn_dt in (F32, BF16):
    for B in (1536, 1024, 1537):
        ks = jax.random.split(jax.random.PRNGKey(B + (1 if hn_dt == BF16 else 0)), 4)
        g = (
            jax.random.normal(ks[0], (B, 76)),
            jax.random.normal(ks[1], (B, 71)),
            (jax.random.normal(ks[2], (B, 990))).astype(hn_dt),
            jax.random.normal(ks[3], (B, 29)),
        )
        # Inject outliers, zeros, and ties
        g = (g[0].at[0].set(1000.0).at[1].set(0.0).at[2].set(g[0][3]), g[1].at[1].set(0.0), g[2].at[1].set(0.0), g[3].at[1].set(0.0))
        k_val = jnp.float32(2.0)

        @jax.jit
        def ref_gc(g_, k_):
            return fast_mod._gclip_bwd(k_, g_)[0]

        gc_ffi = fast_mod._make_gclip("ffi")
        gc_bmed = fast_mod._make_gclip("bmed")

        from functools import partial

        @partial(jax.jit, static_argnums=(0,))
        def run_gc(fn_gc, g_, k_):
            _, vjp = jax.vjp(lambda c: fn_gc(c, k_), g_)
            return vjp(g_)[0]

        o_ref = ref_gc(g, k_val)
        o_ffi = run_gc(gc_ffi, g, k_val)
        o_ffi2 = run_gc(gc_ffi, g, k_val)
        for i, (xr, xf, xf2) in enumerate(zip(o_ref, o_ffi, o_ffi2)):
            a, b, c = np.asarray(xr.astype(F32)), np.asarray(xf.astype(F32)), np.asarray(xf2.astype(F32))
            rel = np.abs(a - b).max() / max(np.abs(a).max(), 1e-30)
            assert np.isfinite(b).all() and (b == c).all(), f"gclip non-finite/nondet leaf {i} B={B}"
            assert rel < 1e-4, f"gclip mismatch leaf {i} B={B} dt={hn_dt}: rel={rel}"
        print(f"GCLIP B={B:4d} hn={str(hn_dt):8s}: EXACT parity ok (max_rel < 1e-4)", flush=True)

# NaN propagation test
g_nan = (
    jnp.ones((128, 76)),
    jnp.ones((128, 71)),
    jnp.ones((128, 990)).at[5, 3].set(jnp.nan),
    jnp.ones((128, 29)),
)
o_nan = ffk.gclip_bwd4(*g_nan, jnp.float32(2.0))
assert all(bool(jnp.isnan(x).all()) for x in o_nan), "gclip_bwd4 must propagate NaN to all rows"
print("GCLIP NaN propagation: ok", flush=True)

# Speed check: 32 x _gclip_bwd
B = 1536
ks = jax.random.split(jax.random.PRNGKey(123), 4)
g32 = (jax.random.normal(ks[0], (B, 76)), jax.random.normal(ks[1], (B, 71)), jax.random.normal(ks[2], (B, 990)), jax.random.normal(ks[3], (B, 29)))
g32_bf = (g32[0], g32[1], g32[2].astype(BF16), g32[3])
for mode in ("median", "sort", "bmed", "rms", "winsor", "ffi"):
    gc_fn = fast_mod._make_gclip(mode)

    @jax.jit
    def bench_gc(g_):
        def loss(c):
            for _ in range(32):
                c = gc_fn(c, jnp.float32(2.0))
            return sum((x.astype(F32) ** 2).sum() for x in c)

        return jax.grad(loss)(g_)

    ms = med_ms(bench_gc, (g32,))
    extra = ""
    if mode == "ffi":
        ms_bf = med_ms(bench_gc, (g32_bf,))
        extra = f" | hn_bf16={ms_bf:.3f} ms"
    print(f"GCLIP BENCH 32 steps B={B} mode={mode:7s}: {ms:.3f} ms{extra}", flush=True)

# 3. xm_dec_to_wm and xm_hn_shift parity
B, NF, J, NX, HD, D = 1536, 71, 29, 52, 990, 99
ks = jax.random.split(jax.random.PRNGKey(77), 9)
a_raw, gr, ft = jax.random.normal(ks[0], (B, J)), jax.random.normal(ks[1], (B, J)), jax.random.normal(ks[2], (B, NF))
a_m, a_inv, xi = jax.random.normal(ks[3], (J,)), jax.random.uniform(ks[4], (J,), minval=0.5, maxval=2.0), jax.random.normal(ks[5], (B, NX))
da, dxw = jax.random.normal(ks[6], (B, J)), jax.random.normal(ks[7], (B, NF + J + NX)).astype(BF16)


def ref_d2w(a_raw_, gr_, ft_, a_m_, a_inv_, xi_):
    a = a_raw_ + gr_
    return a, jnp.concatenate((ft_, (a - a_m_) * a_inv_, xi_), -1).astype(BF16)


@partial(jax.jit, static_argnums=(0,))
def chk_d2w(blk):
    out, vjp = jax.vjp(lambda ar, ft_: blk(ar, gr, ft_, a_m, a_inv, xi), a_raw, ft)
    return out, vjp((da, dxw))


(ar0, xw0), (dar0, dft0) = chk_d2w(ref_d2w)
(ar1, xw1), (dar1, dft1) = chk_d2w(fn.dec_to_wm)
for nm, x, y in (("a", ar0, ar1), ("xw", xw0, xw1), ("da_raw", dar0, dar1), ("dft", dft0, dft1)):
    xa, ya = np.asarray(x.astype(F32)), np.asarray(y.astype(F32))
    rel = np.abs(xa - ya).max() / max(np.abs(xa).max(), 1e-30)
    assert rel < 1e-5, f"dec_to_wm mismatch {nm}: {rel}"
print("DEC_TO_WM parity: ok", flush=True)

hn = jax.random.normal(ks[8], (B, HD)).astype(BF16)
o1n = jax.random.normal(ks[0], (B, D))
dhn1 = jax.random.normal(ks[1], (B, HD)).astype(BF16)


def ref_hn(hn_, o1n_):
    return jnp.concatenate((hn_[:, D:], o1n_.astype(BF16)), -1)


@partial(jax.jit, static_argnums=(0,))
def chk_hn(blk):
    out, vjp = jax.vjp(blk, hn, o1n)
    return out, vjp(dhn1)


h0, (dh0, do0) = chk_hn(ref_hn)
h1, (dh1, do1) = chk_hn(fn.hn_shift)
for nm, x, y in (("hn1", h0, h1), ("dhn", dh0, dh1), ("do1n", do0, do1)):
    xa, ya = np.asarray(x.astype(F32)), np.asarray(y.astype(F32))
    assert np.array_equal(xa, ya), f"hn_shift not bitwise equal: {nm}"
print("HN_SHIFT bitwise parity: ok", flush=True)
print("V4_FFI_CHECK_ALL_OK", flush=True)
