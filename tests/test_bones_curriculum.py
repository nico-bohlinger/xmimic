"""CPU unit tests for xmimic/bones_curriculum.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic import bones_curriculum as bc


def test_category_order():
    names = ("zeta", "jump_M", 'étude "a"')
    # Golden digest from MimicNow tools/prepare_curricula.py::names_digest(names).
    data = {"format": "bones_categories_v1", "motion_count": 3,
            "motion_names_sha256": "6dbfebf8b415313bd626beab44e472b78b68764e7e8bfbcce39354632bbb6fe9",
            "clip_family_ids": [2, 1, 0], "clip_group_ids": [0, 1, 0]}
    field = "clip_family_ids"
    assert bc.category_ids(data, names, field) == [2, 1, 0]
    with np.testing.assert_raises(ValueError):
        bc.category_ids(data, names[::-1], field)
    for change in ({"format": "bad"}, {"motion_count": 2}, {"motion_names_sha256": None},
                   {field: [0, 1]}, {field: [0, -1, 2]}, {field: None}):
        with np.testing.assert_raises(ValueError):
            bc.category_ids({**data, **change}, names, field)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "categories.json")
        with open(path, "w") as f:
            json.dump(data, f)
        assert bc.load_cluster_index(path, names)[2] == 2
        with np.testing.assert_raises(ValueError):
            bc.load_cluster_index(path, names[::-1])
    print("[PASS] test_category_order")


def test_cluster_sampler():
    names = [f"c{i}" for i in range(10)]
    with tempfile.TemporaryDirectory() as td:
        jp = os.path.join(td, "cats.json")
        with open(jp, "w") as f:
            json.dump({"categories": {"walk": ["c0", "c1", "c2"], "jump": ["c3", "c4", "c5", "c6"]}}, f)
        off, clips, nc, w = bc.load_cluster_index(jp, names)
        assert nc == 3  # walk, jump, overflow(c7,c8,c9)
        assert len(clips) == 10 and abs(w.sum() - 1.0) < 1e-6
        cs = jnp.arange(10, dtype=jnp.int32) * 100
        ce = cs + jnp.asarray([2, 31, 50, 51, 101, 29, 32, 33, 60, 80], jnp.int32) - 1
        f, cid = bc.sample_cluster_frames(jax.random.PRNGKey(0), jnp.asarray(off), jnp.asarray(clips), cs, ce, 512)
        assert bool(jnp.all(f >= cs[cid])) and bool(jnp.all(f < ce[cid]))
    print("[PASS] test_cluster_sampler")


def test_review_pool_drift_lead_and_thompson():
    bin_clip = np.asarray([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int32)
    bin_start = np.asarray([0, 50, 100, 150, 200, 250, 300, 350, 400], dtype=np.int32)
    clip_start = np.asarray([0, 150, 250], dtype=np.int32)
    clip_end = np.asarray([149, 249, 449], dtype=np.int32)
    # Clip 0 calm; clip 1 fails at bin 4 (frame 200 -> lead 150 -> clamped to clip_start 150);
    # clip 2 drifts high body_err (0.30m) at bin 8 (frame 400 -> lead 150 -> frame 250)
    margin = np.asarray([0.1, 0.2, 0.1, 0.3, 1.0, 0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    body = np.asarray([0.02, 0.03, 0.02, 0.04, 0.10, 0.02, 0.03, 0.05, 0.30], dtype=np.float32)
    pool = bc.build_review_segments(bin_clip, bin_start, clip_start, clip_end, margin, body, lead_frames=150)
    assert int(pool["count"]) == 2
    assert set(pool["clips"].tolist()) == {1, 2}
    # Check anchor frames lead BEFORE failure/drift
    for cid, fr in zip(pool["clips"].tolist(), pool["frames"].tolist()):
        if cid == 1:
            assert fr == 150
        elif cid == 2:
            assert fr == 250

    a, b = jnp.asarray(pool["alpha"]), jnp.asarray(pool["beta"])
    idx = bc.thompson_sample_review(jax.random.PRNGKey(1), a, b, 64)
    assert idx.shape == (64,) and bool(jnp.all((idx >= 0) & (idx < 2)))
    a1, b1 = bc.thompson_update(a, b, jnp.asarray([0, 0, 1]), jnp.asarray([1, 1, 0]))
    assert float(a1[0]) > float(a1[1]) and float(b1[1]) > float(b1[0])
    assert bc.review_share_for_phase(100.0, 300.0) == 0.0
    assert bc.review_share_for_phase(300.0, 300.0) == 0.60
    print("[PASS] test_review_pool_drift_lead_and_thompson")


def test_start_memory():
    sm = bc.StartMemory(capacity=8, qpos_dim=36, qvel_dim=35, j_dim=29)
    mem = sm.init()
    qpos = jnp.arange(5 * 36, dtype=jnp.float32).reshape(5, 36)
    qvel = jnp.zeros((5, 35), jnp.float32)
    ap = jnp.zeros((5, 29), jnp.float32)
    f = jnp.asarray([10, 20, 30, 40, 50], jnp.int32)
    valid = jnp.asarray([True, False, True, False, True])
    mem = sm.push(mem, qpos, qvel, ap, f, valid)
    assert int(mem["size"]) == 3 and int(mem["ptr"]) == 3
    assert set(np.asarray(mem["f"][:3]).tolist()) == {10, 30, 50}
    s = sm.sample(jax.random.PRNGKey(2), mem, 16)
    assert s["qpos"].shape == (16, 36) and bool(s["has_data"])
    print("[PASS] test_start_memory")


def test_masked_thompson_and_sim_hooks():
    # Verify thompson_sample_review respects active_count and thompson_update_masked ignores -1 padding
    cap = 8
    alpha = jnp.full((cap,), 2.0, jnp.float32)
    beta = jnp.full((cap,), 1.0, jnp.float32)
    idx = bc.thompson_sample_review(jax.random.PRNGKey(7), alpha, beta, 128, active_count=jnp.int32(3))
    assert bool(jnp.all((idx >= 0) & (idx < 3))), f"sampled inactive slot: {idx}"

    # Update with pool_idx=[-1, 0, 1, -1], active_mask=[True, True, False, False] -> slot 7 must NEVER be touched!
    a1, b1 = bc.thompson_update_masked(
        alpha, beta, jnp.asarray([-1, 0, 1, -1], jnp.int32),
        jnp.asarray([True, True, True, False]),
        jnp.asarray([True, True, False, False]),
        decay=0.99,
    )
    assert float(a1[7]) == float(alpha[7] * 0.99) and float(b1[7]) == float(jnp.maximum(1.0, beta[7] * 0.99)), "padding -1 corrupted last slot!"
    assert float(a1[0]) > float(a1[1]) and float(a1[1]) == float(alpha[1] * 0.99)
    # Inactive mask leaves alpha/beta strictly unchanged (no spurious decay)
    a2, b2 = bc.thompson_update_masked(alpha, beta, jnp.asarray([-1, 0], jnp.int32), jnp.asarray([True, True]), jnp.asarray([False, False]), decay=0.9)
    assert bool(jnp.all(a2 == alpha)) and bool(jnp.all(b2 == beta))

    # End-to-end Sim O(1) curriculum check (rev_share=0 pre-t1, P_init skipped on carried states)
    import types
    from xmimic import compact_motion as cm
    from xmimic import model as xmodel
    from xmimic.kin import Kinematics
    from xmimic.mdp import MDP
    from xmimic.sim import Sim
    from xmimic.rot import quat_to_mat

    if not (xmodel.ASSETS / "assets" / "meshes").is_dir():
        print("[SKIP] test_masked_thompson_and_sim_hooks (no meshes)")
        return
    mj, meta = xmodel.load_model(full_sc=False, train_friction=0.3)
    kin = Kinematics(meta)
    feet = [meta["tracked_bodies"].index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    mdp = MDP(kin, meta["default_joint_pos"], feet, 1 + len(meta["joint_names"]) + 3)
    lengths = [60, 80, 100, 120]
    states = np.zeros((sum(lengths), 76), np.float32)
    states[:, 2] = 0.78
    states[:, 3:12] = np.eye(3, dtype=np.float32).reshape(1, 9)
    mo = cm.from_arrays(states, lengths, names=[f"c{i}" for i in range(4)])

    # Track calls to separate_legs_p_init_sparse using a monkeypatch to assert carried states have mask=False
    import xmimic.gap_nets as gn
    seen_masks = []
    orig_sep = gn.separate_legs_p_init_sparse

    def spy_sep(nets, q, lo, hi, mask, start_gap=0.01, steps=12, cap=128):
        seen_masks.append(np.asarray(mask))
        return q, jnp.zeros((q.shape[0],), jnp.bool_)

    gn.separate_legs_p_init_sparse = spy_sep
    try:
        sim = Sim(mj, meta, 16, mdp, gap_nets=object(), p_init_gap=0.01,
                  bones_curriculum=1, review_share=0.6, review_carried_share=1.0,
                  review_pool_cap=8, start_mem_cap=32)
        _, st = sim.init(jax.random.PRNGKey(0), mo)
        # Pre-t1: rev_share=0 -> env_pool_idx must all be -1, bin_G must be dummy (1,)
        assert st["bin_G"].shape == (1,) and bool(jnp.all(st["env_pool_idx"] == -1))
        assert st["rev_frames"].shape == (8,) and st["start_mem"]["qpos"].shape[0] == 32

        # Seed StartMemory with carried states pointing at frame 0 (clip_start!) + activate review pool with share=1.0
        sm_mem = sim._start_mem.push(
            st["start_mem"], st["data"].qpos[:4], st["data"].qvel[:4], st["a_prev"][:4],
            jnp.zeros((4,), jnp.int32), jnp.ones((4,), bool),
        )
        st2 = {
            **st,
            "start_mem": sm_mem,
            "rev_frames": st["rev_frames"].at[:2].set(jnp.asarray([0, 60], jnp.int32)),
            "rev_active": jnp.int32(2),
            "rev_share": jnp.float32(1.0),
        }
        seen_masks.clear()
        st3 = sim.reset_masked(mo, st2, jnp.ones((16,), bool), jax.random.PRNGKey(1))
        # Since review_share=1.0 and review_carried_share=1.0 and StartMemory is populated, ALL 16 worlds are carried -> P_init mask MUST be all False!
        assert len(seen_masks) == 1 and not np.any(seen_masks[0]), f"P_init ran on carried states! {seen_masks[0]}"
        assert bool(jnp.all(st3["env_pool_idx"] >= 0)) and bool(jnp.all(jnp.isfinite(st3["data"].qpos)))
    finally:
        gn.separate_legs_p_init_sparse = orig_sep
    print("[PASS] test_masked_thompson_and_sim_hooks")


if __name__ == "__main__":
    test_category_order()
    test_cluster_sampler()
    test_review_pool_drift_lead_and_thompson()
    test_start_memory()
    test_masked_thompson_and_sim_hooks()
    print("BONES_CURRICULUM_TESTS ALL PASS")
