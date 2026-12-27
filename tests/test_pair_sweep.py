"""CPU checks for per-role cache reuse in paired AWLL."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from xmimic import aot_cache as ac, sym
from xmimic.config import Config

ENV = dict(XMIMIC_PAIR="1", XMIMIC_UNIFY_PAIR_GRADS="1", XMIMIC_PAIR_SWEEP="1", XMIMIC_DYNAMIC_DECAY="1")
CFG = Config(layout="AWLL", learner="fast", physics="nabla", ens_members=1,
             lr_decay_fix=1, warmup_wm_batches=128, wm_step_gamma=0.92)
ROLES = ("init", "warm", "actor1", "wm", "grads1", "crit1", "grads2", "apply", "crit2", "wm_prefit",
         "test", "screen_book", *(f"{stage}{i}" for stage in ("screen_full", "screen_short", "real_pass") for i in range(3)),
         "awll_messages", "symmetry", "start", "unknown")


def test_stage_boundaries():
    def changed(field, env=ENV, cfg=CFG):
        a = ac._structural_cfg(cfg)
        b = {**a, field: a[field] + 1}
        return {n for n in ROLES if ac._stage_config(a, env, n) != ac._stage_config(b, env, n)}

    for field in ac._WM_FIT:
        assert changed(field) == {"wm", "wm_prefit", "start", "unknown"}
    for field in ac._PI_FIT:
        assert changed(field) == {"apply", "start", "unknown"}
    for field in ("pi_white", "pi_white_every", "pi_white_parity", "wm_ema", "wm_window", "pi_body_stencil"):
        assert changed(field) == set(ROLES)
    for field in ("wm_decay_at", "wm_decay_len"):
        assert "wm_prefit" not in changed(field)
        assert "wm_prefit" in changed(field, dict(ENV, XMIMIC_DYNAMIC_DECAY="0"))
    for name in ("XMIMIC_PAIR", "XMIMIC_UNIFY_PAIR_GRADS", "XMIMIC_PAIR_SWEEP"):
        assert changed("wm_step_gamma", {k: v for k, v in ENV.items() if k != name}) == set(ROLES)
    for other in (dict(layout="1GPU"), dict(ens_members=2), dict(physics="mjwarp"), dict(learner="reference")):
        assert changed("wm_step_gamma", cfg=replace(CFG, **other)) == set(ROLES)


def test_symmetry_stamp(tmp_path, monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("XMIMIC_AOT_CACHE", "readwrite")
    monkeypatch.setenv("XMIMIC_AOT_CACHE_DIR", str(tmp_path))
    x = jnp.arange(4.0)
    motion = SimpleNamespace(root_p=x, rest_fp16=x, clip_id=x, clip_end=x, num_frames=4)
    xm = SimpleNamespace(cfg=CFG, motion=motion, ref=x, layout=SimpleNamespace(center=x, scale=x))
    with patch.object(sym, "check") as check:
        sym.check_cached(xm, {"map": x})
        xm.cfg = replace(CFG, wm_step_gamma=0.90, pi_ema_warm=20.0)
        sym.check_cached(xm, {"map": x})
        assert check.call_count == 1
        next((tmp_path / "checks").glob("symmetry_*.ok")).write_bytes(b"bad")
        sym.check_cached(xm, {"map": x})
        sym.check_cached(xm, {"map": x + 1})
        motion.clip_end = x + 1
        sym.check_cached(xm, {"map": x + 1})
        xm.cfg = replace(xm.cfg, wm_hidden="64,64")
        sym.check_cached(xm, {"map": x + 1})
        assert check.call_count == 5


def test_reuse_reloads_only_unchanged_programs(tmp_path, monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    x = jnp.arange(8.0)
    traces = []

    def launch(cfg):
        def program(name, multiplier):
            @jax.jit
            def step(arg):
                traces.append(name)
                return arg * multiplier
            return ac.AOTSpec(name, step, (x,))

        knobs = {"wm": cfg.wm_step_gamma, "wm_prefit": cfg.wm_step_gamma ** 2, "grads1": 2.0, "apply": cfg.pi_beta1}
        cache = ac.AOTCache(tmp_path, cfg=cfg, repo_root=tmp_path)
        specs = [program(name, multiplier) for name, multiplier in knobs.items()]
        traces.clear()
        for compiled, expected in zip(cache.compile_specs(specs), knobs.values()):
            np.testing.assert_array_equal(compiled(x), x * expected)
        return set(traces)

    assert launch(CFG) == {"wm", "wm_prefit", "grads1", "apply"}
    assert launch(replace(CFG, wm_step_gamma=0.90)) == {"wm", "wm_prefit"}
    assert launch(replace(CFG, wm_step_gamma=0.90, pi_beta1=0.71)) == {"apply"}
    assert not launch(CFG)
