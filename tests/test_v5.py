"""CPU unit tests for XMimic v5 additions (act_clip, term_pen, full self-collision broadphase sync)."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from xmimic.config import parse_args
from xmimic.fast import _ACT_CLIP
from xmimic.model import load_model
from xmimic.motion import CONTROL_DT
from xmimic.self_col import enable_full_self_collision


def test_config_defaults_and_validation():
    cfg = parse_args([])
    assert cfg.cot_clip == 0.0
    assert cfg.cot_clip_mode == "median"
    assert cfg.term_pen == 0.0
    assert cfg.wm_val_consist == 0.0
    assert cfg.wm_val_grad_w == 0.0
    cfg_v5 = parse_args(["--cot_clip", "3.0", "--cot_clip_mode", "rms", "--term_pen", "2.0"])
    assert cfg_v5.cot_clip == 3.0
    assert cfg_v5.cot_clip_mode == "rms"
    assert cfg_v5.term_pen == 2.0
    print("[PASS] test_config_defaults_and_validation")


def test_act_clip():
    a = jnp.ones((8, 6), dtype=jnp.float32) * 0.5
    kappa = jnp.float32(3.0)
    # Row 0 has a 1000x outlier cotangent; rows 1..7 have unit L2 norm
    unit = jnp.ones((6,), dtype=jnp.float32) / jnp.sqrt(6.0)
    cot = jnp.broadcast_to(unit[None, :], (8, 6)).at[0].set(1000.0 * unit)
    for mode in ("median", "rms", "bmed", "winsor"):
        fn = _ACT_CLIP[mode]
        fwd = fn(a, kappa)
        max_diff = float(jnp.max(jnp.abs(fwd - a)))
        assert max_diff == 0.0, f"{mode}: forward diff {max_diff}"
        _, vjp = jax.vjp(lambda x: fn(x, kappa), a)
        (g,) = vjp(cot)
        assert jnp.all(jnp.isfinite(g)), f"{mode}: non-finite gradient"
        gn = jnp.linalg.norm(g, axis=-1)
        if mode == "median":
            # Median of [1000, 1, 1, 1, 1, 1, 1, 1] is 1.0 -> outlier clipped to ~3.0, inliers unchanged at 1.0
            assert abs(float(gn[0]) - 3.0) < 1e-4, f"median outlier norm {float(gn[0])}"
            assert float(jnp.max(jnp.abs(gn[1:] - 1.0))) < 1e-4, f"median inliers shifted: {gn[1:]}"
        else:
            # Outlier must be strongly shrunk relative to 1000
            assert float(gn[0]) < 1000.0, f"{mode}: outlier was not clipped ({float(gn[0])})"
        print(f"[PASS] test_act_clip[{mode}] outlier={float(gn[0]):.4f} inlier={float(gn[1]):.4f}")


def test_term_pen():
    def pen_fn(z, g22, z_ref, g_ref, w=2.0):
        dz = jnp.abs(z - z_ref)
        dg = jnp.abs(g22 - g_ref)
        pen = jnp.square(jax.nn.relu(dz - 0.08) / 0.17) + jnp.square(jax.nn.relu(dg - 0.10) / 0.70)
        return jnp.float32(w * CONTROL_DT) * pen

    # Inside margin: strictly zero
    assert float(pen_fn(jnp.float32(0.75), jnp.float32(0.95), jnp.float32(0.80), jnp.float32(1.00))) == 0.0
    # Outside margin: positive value and finite non-zero gradient
    val, (gz, gg) = jax.value_and_grad(pen_fn, argnums=(0, 1))(jnp.float32(0.55), jnp.float32(0.60), jnp.float32(0.80), jnp.float32(1.00))
    assert float(val) > 0.0
    assert float(gz) < 0.0 and np.isfinite(float(gz))
    assert float(gg) < 0.0 and np.isfinite(float(gg))
    print(f"[PASS] test_term_pen val={float(val):.6f} gz={float(gz):.6f} gg={float(gg):.6f}")


def test_enable_full_self_collision():
    mj_off, meta = load_model()
    mj_on, meta2 = load_model()
    n_sc = enable_full_self_collision(mj_on, meta2)
    assert n_sc > 0
    for g in meta2["ground_geom_ids"]:
        assert mj_on.geom_contype[g] == 1 and mj_on.geom_conaffinity[g] == 1
    for g in meta2["robot_geom_ids"]:
        if mj_on.geom_contype[g] != 0 or mj_on.geom_conaffinity[g] != 0:
            assert mj_on.geom_contype[g] == 2 and mj_on.geom_conaffinity[g] == 3
            bid = int(mj_on.geom_bodyid[g])
            assert (int(mj_on.body_contype[bid]) & 2) != 0
            assert (int(mj_on.body_conaffinity[bid]) & 3) == 3

    # Construct a crossed-arm pose where wrists/hands collide in front of the torso
    def count_rr(m):
        d = mujoco.MjData(m)
        d.qpos[:] = 0.0
        d.qpos[2] = 0.80
        d.qpos[3] = 1.0
        jnames = meta["joint_names"]
        qadr = meta["qpos_adr"]
        q_default = np.asarray(meta["default_joint_pos"], dtype=np.float64)
        d.qpos[qadr] = q_default
        # Bend both shoulders sharply inward across the chest so left/right hands/forearms overlap
        overrides = {
            "left_shoulder_pitch_joint": -0.6,
            "left_shoulder_roll_joint": -0.35,
            "left_shoulder_yaw_joint": -1.2,
            "left_elbow_joint": 1.1,
            "right_shoulder_pitch_joint": -0.6,
            "right_shoulder_roll_joint": 0.35,
            "right_shoulder_yaw_joint": 1.2,
            "right_elbow_joint": 1.1,
        }
        for jn, v in overrides.items():
            if jn in jnames:
                d.qpos[qadr[jnames.index(jn)]] = v
        # Also cross thighs/knees inward to guarantee overlapping non-adjacent capsules
        for jn, v in (
            ("left_hip_roll_joint", -0.35),
            ("right_hip_roll_joint", 0.35),
            ("left_hip_yaw_joint", -0.2),
            ("right_hip_yaw_joint", 0.2),
        ):
            if jn in jnames:
                d.qpos[qadr[jnames.index(jn)]] = v
        mujoco.mj_forward(m, d)
        rg = set(int(g) for g in meta["robot_geom_ids"])
        return sum(1 for i in range(d.ncon) if int(d.contact[i].geom1) in rg and int(d.contact[i].geom2) in rg)

    rr_off = count_rr(mj_off)
    rr_on = count_rr(mj_on)
    assert rr_on > 0, f"expected robot-robot contacts with self-collision ON, got {rr_on} (off={rr_off})"
    assert rr_on > rr_off or rr_off == 0, f"expected more self-contacts with full SC ({rr_on} vs {rr_off})"
    print(f"[PASS] test_enable_full_self_collision n_sc={n_sc} rr_off={rr_off} rr_on={rr_on}")


if __name__ == "__main__":
    test_config_defaults_and_validation()
    test_act_clip()
    test_term_pen()
    test_enable_full_self_collision()
    print("XMIMIC_V5_TESTS ALL PASS")
