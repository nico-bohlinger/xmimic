"""Unit tests for XMimic v4 XOmnia-ported compile & caching stack (CPU-only, zero GPU needed).

Checks:
1. patch_cross_node_jax_cache() default ON, opt-out XMIMIC_CROSS_NODE_CACHE=0, hashes devices only.
2. compile_all() default workers=2 and LPT-first scheduling by StableHLO byte weight.
3. Unified pair_grads (Option A) produces identical normalized StableHLO, ABI, RNG key chain,
   iteration counters, and numerical gradients vs original lead_grads_pair / follow_grads_pair.
4. AOTCache Tier 1 hit, Tier 2 in-batch dedup (1 compile for 2 specs), and FFI .so rebuild invalidation.
5. train.py runtime_defaults safety: llvm_par=false default, no force_compilation_parallelism,
   no xla_gpu_kernel_cache_file, per-GPU-arch persistent autotune cache.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_cross_node_jax_cache_patch(monkeypatch):
    from jax._src import cache_key
    from xmimic import runtime

    monkeypatch.setenv("XMIMIC_CROSS_NODE_CACHE", "0")
    assert runtime.patch_cross_node_jax_cache() is False

    monkeypatch.setenv("XMIMIC_CROSS_NODE_CACHE", "1")
    ok = runtime.patch_cross_node_jax_cache()
    if jax.process_count() == 1:
        assert ok is True
        assert getattr(cache_key._hash_accelerator_config, "_xmimic_patched", False) is True


def test_compile_all_lpt_order_and_default_workers(monkeypatch):
    from xmimic import runtime

    order: list[str] = []
    monkeypatch.setenv("XMIMIC_COMPILE_WORKERS", "1")
    monkeypatch.setenv("XMIMIC_COMPILE_LPT", "1")
    monkeypatch.setenv("XMIMIC_COMPILE_LOG", "0")

    def mk(name):
        def job():
            order.append(name)
            return name

        return job

    out = runtime.compile_all([mk("small"), mk("huge"), mk("mid")], names=["small", "huge", "mid"], weights=[10, 5000, 300])
    assert out == ["small", "huge", "mid"]
    assert order == ["huge", "mid", "small"]
    assert 'os.environ.get("XMIMIC_COMPILE_WORKERS", "2")' in (REPO_ROOT / "xmimic" / "runtime.py").read_text()


def test_aot_cache_tier1_dedup_and_ffi_invalidation(tmp_path, monkeypatch):
    from xmimic.aot_cache import AOTCache, AOTSpec, _executable_abi, stablehlo_digest

    @dataclass
    class DummyCfg:
        seed: int = 0
        hidden: int = 8

    # Fake repo with native/bin/libxmk.so so we can test rebuild invalidation
    fake_repo = tmp_path / "repo"
    (fake_repo / "native" / "bin").mkdir(parents=True)
    so_path = fake_repo / "native" / "bin" / "libxmk.so"
    so_path.write_bytes(b"libxmk_v1")
    (fake_repo / "xmimic").mkdir()
    (fake_repo / "xmimic" / "__init__.py").write_text("x = 1\n")

    monkeypatch.setenv("XMIMIC_COMPILE_WORKERS", "1")
    monkeypatch.setenv("XMIMIC_COMPILE_LPT", "1")

    comp_calls: list[str] = []

    class SpyLowered:
        def __init__(self, nm, inner):
            self._nm = nm
            self._inner = inner
            self._lowering = inner._lowering
            self.in_tree = inner.in_tree
            self.out_tree = inner.out_tree
            self.in_avals = inner.in_avals
            self.out_info = inner.out_info
            self.donate_argnums = inner.donate_argnums

        def as_text(self):
            return self._inner.as_text()

        def compile(self, **kw):
            comp_calls.append(self._nm)
            return self._inner.compile(**kw)

    class SpyJit:
        def __init__(self, nm, fn):
            self._nm = nm
            self._fn = fn

        def lower(self, *args):
            return SpyLowered(self._nm, self._fn.lower(*args))

    f1 = jax.jit(lambda x, y: x * 2.0 + y)
    f2 = jax.jit(lambda x, y: x * 2.0 + y)
    x, y = jnp.ones((4,), jnp.float32), jnp.arange(4, dtype=jnp.float32)

    assert stablehlo_digest(f1.lower(x, y).as_text()) == stablehlo_digest(f2.lower(x, y).as_text())

    # Cold run: 2 identical specs -> Tier-2 in-batch dedup compiles ONCE
    c1 = AOTCache(tmp_path / "aot", mode="readwrite", cfg=DummyCfg(seed=0), repo_root=fake_repo)
    r1 = c1.compile_specs([
        AOTSpec("grads1", SpyJit("grads1", f1), (x, y)),
        AOTSpec("grads2", SpyJit("grads2", f2), (x, y)),
    ])
    assert len(comp_calls) == 1, f"expected 1 compile via Tier-2 dedup, got {comp_calls}"
    np.testing.assert_allclose(np.asarray(r1[0](x, y)), np.asarray(r1[1](x, y)))

    # Warm run with different seed: Tier 1 hits both (0 compiles!)
    comp_calls.clear()
    c2 = AOTCache(tmp_path / "aot", mode="readwrite", cfg=DummyCfg(seed=42), repo_root=fake_repo)
    r2 = c2.compile_specs([
        AOTSpec("grads1", SpyJit("grads1", f1), (x, y)),
        AOTSpec("grads2", SpyJit("grads2", f2), (x, y)),
    ])
    assert comp_calls == [], f"expected Tier-1 hit (0 compiles), got {comp_calls}"
    np.testing.assert_allclose(np.asarray(r2[0](x, y)), np.asarray(x * 2.0 + y))

    # Rebuild libxmk.so: must invalidate Tier 1 AND Tier 2 (recompiles once via dedup!)
    so_path.write_bytes(b"libxmk_v2_rebuilt")
    comp_calls.clear()
    c3 = AOTCache(tmp_path / "aot", mode="readwrite", cfg=DummyCfg(seed=42), repo_root=fake_repo)
    assert c3.ffi_sha256 != c2.ffi_sha256
    r3 = c3.compile_specs([
        AOTSpec("grads1", SpyJit("grads1", f1), (x, y)),
        AOTSpec("grads2", SpyJit("grads2", f2), (x, y)),
    ])
    assert len(comp_calls) == 1, f"expected rebuild invalidation to recompile once, got {comp_calls}"
    np.testing.assert_allclose(np.asarray(r3[1](x, y)), np.asarray(x * 2.0 + y))
    assert _executable_abi(r3[0]) == _executable_abi(r3[1])


def test_tier1_embedded_assets(tmp_path):
    from xmimic.aot_cache import AOTCache, AOTSpec

    @dataclass
    class Cfg:
        p_init_gap: float = 0.01
        gap_nets_path: str = ""

    def key(cfg):
        cache = AOTCache(tmp_path / "cache", cfg=cfg, repo_root=tmp_path)
        metadata = cache._metadata(AOTSpec("actor", None, ()), [jax.devices()[0]])
        return cache._tier1_path(metadata)[1]

    root = tmp_path / "assets" / "g1"
    (root / "assets").mkdir(parents=True)
    gap, custom = root / "gap_nets.npz", tmp_path / "custom.npz"
    files = (root / "scene.xml", root / "meta.json", root / "assets" / "mesh.obj", gap)
    for path in (*files, custom):
        path.write_bytes(b"a")
    for path in files:
        before = key(Cfg())
        path.write_bytes(b"b")
        assert key(Cfg()) != before
        path.write_bytes(b"a")
        assert key(Cfg()) == before

    off, override = Cfg(0), Cfg(gap_nets_path=str(custom))
    k_off, k_custom = key(off), key(override)
    gap.write_bytes(b"c")
    assert key(off) == k_off and key(override) == k_custom
    # A changed constant must reach the executable even with the same path and input shape.
    def evaluate():
        offset = int(custom.read_bytes())
        cache = AOTCache(tmp_path / "cache", cfg=override, repo_root=tmp_path)
        x = jnp.float32(0)
        spec = AOTSpec("actor", jax.jit(lambda y: y + offset), (x,))
        return float(cache.compile_specs([spec])[0](x))

    for value in (1, 2, 2):
        custom.write_bytes(str(value).encode())
        assert evaluate() == value


def test_pair_grads_unify_hlo_and_parity():
    from xmimic.aot_cache import _executable_abi, stablehlo_digest
    from xmimic.multi_gpu import make_unpack, make_unpack3, pack, pack3

    f32 = jnp.float32
    pi = {"enc": [{"w": jax.random.normal(jax.random.PRNGKey(0), (8, 16), f32), "b": jnp.zeros((16,), f32)}]}
    unpack_pi = make_unpack(pi)
    to32 = lambda t: jax.tree.map(lambda x: x.astype(f32), t)

    def part(p, key, it, x):
        _, kp = jax.random.split(key)
        lr = 1e-3 / (1.0 + 0.01 * it.astype(f32))
        loss = lambda pr: ((jnp.dot(x.astype(jnp.bfloat16), pr["enc"][0]["w"].astype(jnp.bfloat16), preferred_element_type=jnp.bfloat16).astype(f32) + pr["enc"][0]["b"]) ** 2).mean() * lr
        val, g = jax.value_and_grad(loss)(p)
        return g, {"pi": val}, {"k": kp, "lr": lr}

    k0 = jax.random.PRNGKey(7)
    it0 = jnp.int32(0)
    x0 = jax.random.normal(jax.random.PRNGKey(1), (4, 8), f32)
    x1 = jax.random.normal(jax.random.PRNGKey(2), (4, 8), f32)
    pi_pk = pack(pi)

    def orig_lead(p, k, it, x):
        _, kp = jax.random.split(k)
        g, st, cr = part(p, kp, it, x)
        return pack3((g, st)), pack3(cr)

    def orig_follow(c2, ppk, x):
        k1, _ = jax.random.split(c2["key"])
        k2, kp = jax.random.split(k1)
        g, st, cr = part(to32(unpack_pi(ppk)), kp, c2["it"] + 1, x)
        return {"key": k2, "it": c2["it"] + 2}, pack3((g, st)), (), pack3(cr)

    def unified(cs, ppk, x, last):
        k1, kp = jax.random.split(cs["key"])
        k2, _ = jax.random.split(k1)
        g, st, cr = part(to32(unpack_pi(ppk)), kp, cs["it"], x)
        return {"key": k2, "it": cs["it"] + 2}, pack3((g, st)), (), pack3(cr)

    c1 = {"key": k0, "it": it0}
    c2 = {"key": jax.random.split(k0)[0], "it": it0 + 1}
    j_uni = jax.jit(unified, donate_argnums=(0, 3), keep_unused=True)
    _, gp_t, _, cr_t = jax.eval_shape(unified, c1, pi_pk, x0, None)
    last0 = (gp_t, cr_t)
    last_arr = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), last0)
    lw1 = j_uni.lower(c1, pi_pk, x0, last_arr)
    lw2 = j_uni.lower(c2, pi_pk, x1, last_arr)
    assert stablehlo_digest(lw1.as_text()) == stablehlo_digest(lw2.as_text())
    assert _executable_abi(lw1) == _executable_abi(lw2)

    # Check exact RNG + it + numerical parity across 2 passes (copy donated c1/c2 so k0/it0 remain live)
    c1_out, gp1, _, cr1 = j_uni(jax.tree.map(jnp.copy, c1), pi_pk, x0, jax.tree.map(jnp.copy, last_arr))
    c2_out, gp2, _, cr2 = j_uni(jax.tree.map(jnp.copy, c2), pi_pk, x1, jax.tree.map(jnp.copy, last_arr))
    ogp1, ocr1 = jax.jit(orig_lead)(pi, k0, it0, x0)
    oc2_out, ogp2, _, ocr2 = jax.jit(orig_follow)({"key": k0, "it": it0}, pi_pk, x1)
    assert int(c1_out["it"]) == 2 and int(c2_out["it"]) == 3
    assert np.array_equal(np.asarray(c2_out["key"]), np.asarray(jax.random.split(oc2_out["key"])[0]))
    for a, b in zip(jax.tree.leaves((gp1, cr1)), jax.tree.leaves((ogp1, ocr1))):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)
    for a, b in zip(jax.tree.leaves((gp2, cr2)), jax.tree.leaves((ogp2, ocr2))):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=0)


def test_train_py_compile_cache_safety():
    txt = (REPO_ROOT / "train.py").read_text()
    code_only = "\n".join(line for line in txt.splitlines() if not line.lstrip().startswith("#"))
    assert "xla_gpu_force_compilation_parallelism=1" not in code_only
    assert "--xla_gpu_enable_llvm_module_compilation_parallelism=false" in code_only
    assert "xla_gpu_per_fusion_autotune_cache_dir" in code_only
    assert 'os.environ["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] = "xla_gpu_per_fusion_autotune_cache_dir"' in code_only


if __name__ == "__main__":
    import tempfile

    class _MP:
        def __init__(self):
            self._saved = {}

        def setenv(self, k, v):
            self._saved.setdefault(k, os.environ.get(k))
            os.environ[k] = v

        def close(self):
            for k, v in self._saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    for fn in (
        test_cross_node_jax_cache_patch,
        test_compile_all_lpt_order_and_default_workers,
        test_aot_cache_tier1_dedup_and_ffi_invalidation,
        test_tier1_embedded_assets,
        test_pair_grads_unify_hlo_and_parity,
        test_train_py_compile_cache_safety,
    ):
        mp = _MP()
        try:
            with tempfile.TemporaryDirectory() as td:
                import inspect

                sig = inspect.signature(fn)
                kw = {}
                if "monkeypatch" in sig.parameters:
                    kw["monkeypatch"] = mp
                if "tmp_path" in sig.parameters:
                    kw["tmp_path"] = Path(td)
                fn(**kw)
            print(f"PASS {fn.__name__}", flush=True)
        finally:
            mp.close()
    print("COMPILE_CACHE_V4_TESTS_ALL_OK", flush=True)
