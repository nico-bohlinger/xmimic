"""CPU unit tests for XMimic v6 core BONES modules (compact_motion.py + gap_nets.py)."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic import compact_io
from xmimic import compact_motion as cm
from xmimic import gap_nets as gn
from xmimic.rot import quat_to_mat


def _make_synthetic_store(lengths):
    rng = np.random.default_rng(7)
    total = int(sum(lengths))
    states = np.zeros((total, 76), dtype=np.float32)
    off = 0
    for c_idx, L in enumerate(lengths):
        # Give each clip a wildly distinct root_p offset so any cross-clip leak jumps out immediately
        base_p = np.array([100.0 * c_idx, -50.0 * c_idx, 0.78], dtype=np.float32)
        t = np.linspace(0.0, 1.0, L, dtype=np.float32)[:, None]
        states[off : off + L, :3] = base_p + t * np.array([1.0, 0.5, 0.0], np.float32)
        quat = rng.normal(size=(L, 4)).astype(np.float32)
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        states[off : off + L, 3:12] = np.asarray(quat_to_mat(jnp.asarray(quat))).reshape(L, 9)
        states[off : off + L, 12:18] = rng.normal(scale=0.3, size=(L, 6)).astype(np.float32)
        states[off : off + L, 18:47] = rng.normal(scale=0.2, size=(L, 29)).astype(np.float32)
        states[off : off + L, 47:76] = rng.normal(scale=0.5, size=(L, 29)).astype(np.float32)
        off += L
    return states, cm.from_arrays(states, lengths, names=[f"c{i}_L{L}" for i, L in enumerate(lengths)])


def test_bins_and_no_dead_edges():
    lengths = [2, 29, 31, 32, 33, 50, 51, 101]
    _, m = _make_synthetic_store(lengths)
    expected_bins = [1, 1, 1, 1, 1, 1, 1, 2]
    assert m.num_bins == sum(expected_bins), f"got {m.num_bins}, expected {sum(expected_bins)}"
    # Every bin's sampled frames must satisfy bin_start <= f <= clip_end - 1 strictly
    all_bins = jnp.arange(m.num_bins, dtype=jnp.int32)
    for rep in range(8):
        bins_rep = jnp.repeat(all_bins, 64)
        f = cm.sample_bin_frames_safe(m, bins_rep, jax.random.PRNGKey(rep))
        cids = m.bin_clip[bins_rep]
        c_end = m.clip_end[cids]
        assert bool(jnp.all(f >= m.bin_start[bins_rep]))
        assert bool(jnp.all(f < c_end)), f"landed on clip_end: L={lengths}"
    # Specifically verify L=51 and L=101 do not create dead trailing bins
    b_l51 = int((m.bin_clip == 6).sum())
    b_l101 = int((m.bin_clip == 7).sum())
    assert b_l51 == 1 and b_l101 == 2, f"L=51 bins={b_l51}, L=101 bins={b_l101}"
    print(f"[PASS] test_bins_and_no_dead_edges num_bins={m.num_bins} L=51->{b_l51} L=101->{b_l101}")


def test_goal_window_parity_and_no_cross_clip():
    lengths = [2, 29, 31, 32, 33, 50, 51, 101]
    states, m = _make_synthetic_store(lengths)
    H, K = 32, 10
    # Include frame 0 of every clip plus near-end frames of L=51 and L=101
    starts = []
    for i, L in enumerate(lengths):
        s, e = int(m.clip_start[i]), int(m.clip_end[i])
        starts.extend([s, max(s, e - 1), max(s, e - 5)])
    first = jnp.asarray(starts, dtype=jnp.int32)
    G_win, R_win, valid = m.goal_window(first, H, K)
    assert G_win.shape == (H + 1, len(starts), K * 73)
    assert R_win.shape == (H + 1, len(starts), 3, 3)

    # Compare every (t, b) against single-step goal() AND verify zero cross-clip leak in dp
    max_err = 0.0
    for t in range(H + 1):
        ft = jnp.minimum(first + t, m.clip_end[m.clip_id[first]])
        g_ref = m.goal(ft, K)
        err = float(jnp.max(jnp.abs(G_win[t] - g_ref)))
        max_err = max(max_err, err)
        # dp norm inside one clip must never jump by 50 m (cross-clip base offset is >= 100 m)
        dp_all = G_win[t].reshape(-1, K, 73)[..., :3]
        assert float(jnp.max(jnp.abs(dp_all))) < 5.0, f"cross-clip leak at t={t}: max |dp|={float(jnp.max(jnp.abs(dp_all)))}"
    assert max_err < 1e-5, f"goal_window mismatch vs goal(): {max_err}"
    # Verify valid mask matches first + t <= clip_end
    exp_valid = (first[None, :] + jnp.arange(H + 1)[:, None]) <= m.clip_end[m.clip_id[first]][None, :]
    assert bool(jnp.all(valid == exp_valid))
    # Memory footprint check: 166 B/frame
    bpf = (m.root_p.nbytes + m.rest_fp16.nbytes + m.clip_id.nbytes + m.frame_bin.nbytes) / m.num_frames
    assert abs(bpf - 166.0) < 1e-6, f"bytes/frame={bpf}"
    print(f"[PASS] test_goal_window_parity_and_no_cross_clip max_err={max_err:.2e} bpf={bpf:.0f}")


def test_sample_valid_starts_safe():
    # Case 1: Mix of short and long clips where fewer than B of 2B are valid
    lengths = [2, 29, 31, 32, 33, 50, 51, 101]
    _, m = _make_synthetic_store(lengths)
    H, B = 32, 8
    # Only 2 of 16 candidates satisfy f + 32 <= clip_end
    cands = jnp.asarray([0, 2, 10, 40, 70, 100, 130, 170, 200, 240, 280, int(m.clip_start[7]), 2, 10, 40, int(m.clip_start[7]) + 10], jnp.int32)
    sel, nv = cm.sample_valid_starts_safe(m, cands, jax.random.PRNGKey(0), B, H)
    assert sel.shape == (B,) and int(nv) >= 2
    assert bool(jnp.all(cands[sel] + H <= m.clip_end[m.clip_id[cands[sel]]])), "invalid start slipped through!"

    # Case 2: All short clips (L <= 32) -> 0 valid starts -> graceful fallback, no NaNs/OOB
    _, ms = _make_synthetic_store([2, 29, 31, 32])
    cands_s = jnp.arange(16, dtype=jnp.int32) % ms.num_frames
    sel_s, nv_s = cm.sample_valid_starts_safe(ms, cands_s, jax.random.PRNGKey(1), B, H)
    assert int(nv_s) == 0 and sel_s.shape == (B,)
    assert bool(jnp.all((sel_s >= 0) & (sel_s < len(cands_s))))
    print(f"[PASS] test_sample_valid_starts_safe n_valid_mix={int(nv)} n_valid_short={int(nv_s)}")


def test_gap_nets_parity():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gz = os.path.join(root, "assets", "g1", "gap_nets.npz")
    rf = os.path.join(root, "assets", "g1", "gap_nets_ref.npz")
    assert os.path.exists(gz) and os.path.exists(rf), "run tools/convert_gap_nets.py first"
    nets = gn.load_gap_nets(gz, dtype=jnp.float32)
    ref = np.load(rf)
    q = jnp.asarray(ref["q"], jnp.float32)

    g_leg = gn.leg_gap(nets, q, compute_dtype=jnp.float32)
    _, dg_leg = gn.leg_gap_and_grad(nets, q[:, nets["leg_joints"]])
    g_body = gn.body_gap(nets, q, compute_dtype=jnp.float32, keep_only=True)
    q_sep, moved = gn.separate_legs_p_init(nets, q, jnp.asarray(ref["lo29"]), jnp.asarray(ref["hi29"]), start_gap=0.01, steps=12)

    e_leg = float(jnp.max(jnp.abs(g_leg - jnp.asarray(ref["g_leg"]))))
    e_dg = float(jnp.max(jnp.abs(dg_leg - jnp.asarray(ref["dg_leg"]))))
    e_body = float(jnp.max(jnp.abs(g_body - jnp.asarray(ref["g_body"]))))
    e_sep = float(jnp.max(jnp.abs(q_sep - jnp.asarray(ref["q_sep"]))))
    assert e_leg < 1e-5, f"leg_gap max err {e_leg}"
    assert e_dg < 1e-4, f"leg_gap grad max err {e_dg}"
    assert e_body < 1e-5, f"body_gap max err {e_body}"
    assert bool(jnp.all(moved == jnp.asarray(ref["moved"])))
    assert e_sep < 1e-4, f"P_init max err {e_sep}"

    # Verify non-moved rows are bitwise unchanged and moved rows achieve >= 0.01 m gap
    unch = ~moved
    assert float(jnp.max(jnp.abs(q_sep[unch] - q[unch]))) == 0.0
    g_after = gn.leg_gap(nets, q_sep, compute_dtype=jnp.float32)
    assert bool(jnp.all(g_after[moved] >= 0.009)), f"post P_init min gap {float(g_after[moved].min())}"

    # Verify admissibility shortcut (floor == margin skips q29_ref identically)
    c_skip = gn.admissibility_cost(nets, q, q29_ref=None, margin=0.01, floor=0.01, weight=0.1, compute_dtype=jnp.float32)
    c_full = gn.admissibility_cost(nets, q, q29_ref=q * 0.5, margin=0.01, floor=0.01, weight=0.1, compute_dtype=jnp.float32)
    assert float(jnp.max(jnp.abs(c_skip - c_full))) == 0.0
    c_leg = gn.leg_clearance_cost(nets, q, margin=0.05, weight=1.0, compute_dtype=jnp.float32)
    assert bool(jnp.all(c_leg >= 0.0)) and bool(jnp.all(c_skip >= 0.0))
    # Verify sparse P_init matches dense on: (a) empty mask, (b) sparse mask <= cap, (c) overflow > cap
    lo29, hi29 = jnp.asarray(ref["lo29"]), jnp.asarray(ref["hi29"])
    q_zero, m_zero = gn.separate_legs_p_init_sparse(nets, q, lo29, hi29, jnp.zeros((q.shape[0],), jnp.bool_), cap=16)
    assert int(m_zero.sum()) == 0 and float(jnp.max(jnp.abs(q_zero - q))) == 0.0
    mask_sp = jnp.zeros((q.shape[0],), jnp.bool_).at[jnp.arange(0, q.shape[0], max(1, q.shape[0] // 10))].set(True)
    # Include at least one moved row inside sparse mask
    moved_idx = jnp.nonzero(moved, size=1)[0][0]
    mask_sp = mask_sp.at[moved_idx].set(True)
    q_sp, m_sp = gn.separate_legs_p_init_sparse(nets, q, lo29, hi29, mask_sp, start_gap=0.01, steps=12, cap=16)
    assert bool(jnp.all(m_sp == (moved & mask_sp)))
    q_exp = jnp.where((moved & mask_sp)[:, None], q_sep, q)
    assert float(jnp.max(jnp.abs(q_sp - q_exp))) < 1e-6
    q_ov, m_ov = gn.separate_legs_p_init_sparse(nets, q, lo29, hi29, jnp.ones((q.shape[0],), jnp.bool_), start_gap=0.01, steps=12, cap=4)
    assert bool(jnp.all(m_ov == moved)) and float(jnp.max(jnp.abs(q_ov - q_sep))) < 1e-6
    # Regression test: ONLY row 0 active & violating (padding fill_value=0 must not clobber row 0)
    q_r0 = q.at[0].set(q[moved_idx])
    qs_r0, ms_r0 = gn.separate_legs_p_init(nets, q_r0, lo29, hi29, start_gap=0.01, steps=12)
    mask_r0 = jnp.zeros((q.shape[0],), jnp.bool_).at[0].set(True)
    q_sp0, m_sp0 = gn.separate_legs_p_init_sparse(nets, q_r0, lo29, hi29, mask_r0, start_gap=0.01, steps=12, cap=16)
    assert bool(m_sp0[0]) and int(m_sp0.sum()) == 1, "row-0 violating mask clobbered!"
    assert float(jnp.max(jnp.abs(q_sp0[0] - qs_r0[0]))) < 1e-6, f"row-0 clobbered! diff={float(jnp.max(jnp.abs(q_sp0[0] - qs_r0[0])))}"
    assert float(jnp.max(jnp.abs(q_sp0[1:] - q_r0[1:]))) == 0.0
    print(f"[PASS] test_gap_nets_parity leg={e_leg:.2e} dg={e_dg:.2e} body={e_body:.2e} sep={e_sep:.2e} moved={int(moved.sum())} sparse_ok=1 row0_ok=1")


def test_e2e_compact_store_load_and_prior():
    """Verify load_bones_store() on synthetic MimicNow format + full_sc XML + action_prior_rho=0.25 parity."""
    import json
    import tempfile
    import mujoco
    from xmimic import model as xmodel
    from xmimic import nets

    lengths = [2, 29, 31, 32, 33, 50, 51, 101]
    states, _ = _make_synthetic_store(lengths)
    with tempfile.TemporaryDirectory() as td:
        np.save(os.path.join(td, "states.npy"), states)
        off = 0
        motions = []
        for i, L in enumerate(lengths):
            motions.append({
                "name": f"seed_d__{i}",
                "filename": f"clip_{i}.csv",
                "start": off,
                "end_inclusive": off + L - 1,
                "resampled_frames": L,
            })
            off += L
        with open(os.path.join(td, "library.json"), "w") as f:
            json.dump({"state_width": 76, "states_sha256": "deadbeef1234", "motions": motions}, f)
        m = cm.load_bones_store(td)
        assert len(m.names) == len(lengths) and m.num_frames == int(sum(lengths)) and m.num_bins == 9
        assert m.is_compact is True and m.library_sha256 == "deadbeef1234"
        # Filter test
        fl = os.path.join(td, "keep.txt")
        with open(fl, "w") as f:
            f.write("seed_d__1\nseed_d__7\n")
        mf = cm.load_bones_store(td, clip_list=fl)
        assert len(mf.names) == 2 and mf.num_frames == 29 + 101 and mf.num_bins == 3
        # Pre-packed compact/ preadv loader parity test
        cdir = os.path.join(td, "compact")
        os.makedirs(cdir)
        for name in compact_io.ARRAYS:
            np.save(os.path.join(cdir, f"{name}.npy"), np.asarray(getattr(m, name)))
        with open(os.path.join(cdir, "meta.json"), "w") as f:
            json.dump({"names": list(m.names), "num_frames": m.num_frames, "num_bins": m.num_bins,
                       "num_joints": m.num_joints, "library_sha256": m.library_sha256}, f)
        mc = cm.load_bones_store(td)
        assert mc.is_compact is True and mc.num_frames == m.num_frames and mc.names == m.names
        assert float(jnp.max(jnp.abs(mc.root_p - m.root_p))) == 0.0
        assert float(jnp.max(jnp.abs(mc.rest_fp16 - m.rest_fp16))) == 0.0
        assert bool(jnp.all(mc.frame_bin == m.frame_bin))

    # Verify ref_prior rho=0 vs rho=0.25 matches exact formula
    J = 29
    g = jnp.zeros((4, 10 * 73), jnp.float32).at[:, 15 : 15 + J].set(0.2).at[:, 15 + J : 15 + 2 * J].set(0.5)  # qd_ref = 5.0 rad/s
    q0 = jnp.full((J,), 0.05, jnp.float32)
    alpha = jnp.full((J,), 0.5, jnp.float32)
    kd_kp = jnp.full((J,), 0.04, jnp.float32)
    p0 = nets._ref_prior(g, (15, q0, alpha), J)
    p25 = nets._ref_prior(g, (15, q0, alpha, 0.25, kd_kp), J)
    exp0 = (0.2 - 0.05) / 0.5
    exp25 = (0.2 - 0.05 + 0.25 * 0.04 * 5.0) / 0.5
    assert float(jnp.max(jnp.abs(p0 - exp0))) < 1e-6
    assert float(jnp.max(jnp.abs(p25 - exp25))) < 1e-6

    # Verify full_sc XML compiles cleanly when meshes present (skip gracefully if absent)
    if (xmodel.ASSETS / "assets" / "meshes").is_dir():
        mj, meta_t = xmodel.load_model(full_sc=True, train_friction=0.3)
        gg = meta_t.get("ground_geom_ids", [0])
        rg = meta_t["robot_geom_ids"]
        assert np.allclose(mj.geom_friction[gg, 0], 0.3)
        assert np.allclose(mj.geom_friction[rg, 0], 1.0)
    print("[PASS] test_e2e_compact_store_load_and_prior")


def test_sym_check_compact():
    """Verify sym.check runs cleanly on CompactMotion."""
    import types
    from xmimic import algorithm as alg
    from xmimic import model as xmodel
    from xmimic import sym
    from xmimic.config import Config
    from xmimic.kin import Kinematics
    from xmimic.mdp import MDP, inv_dim, obs_dim
    from xmimic.sim import XiLayout

    if not (xmodel.ASSETS / "assets" / "meshes").is_dir():
        print("[SKIP] test_sym_check_compact (no meshes)")
        return
    cfg = Config()
    cfg.pi_sym = 1
    cfg.wm_sym = 1
    cfg.critic_sym = 1
    mj, meta = xmodel.load_model(trust_xml=False, full_sc=False)
    J = len(meta["joint_names"])
    kin = Kinematics(meta)
    feet = [meta["tracked_bodies"].index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    layout = XiLayout(meta)
    mdp = MDP(kin, meta["default_joint_pos"], feet, layout.dim, obs_mode=cfg.obs_mode)
    _, mo = _make_synthetic_store([29, 51, 101])
    fake_xm = types.SimpleNamespace(
        cfg=cfg,
        J=J,
        meta=meta,
        kin=kin,
        layout=layout,
        mdp=mdp,
        motion=mo,
        mirror=alg.Mirror(meta["joint_names"], layout, meta=meta, mj_model=mj),
        goal_dim=mo.goal_dim(cfg.goal_frames),
        obs_dim=obs_dim(J),
        critic_in=inv_dim(J) + mdp.critic_extra + mo.goal_dim(cfg.goal_frames),
        wm_in=inv_dim(J) + J + layout.dim,
        wm_out=12 + 2 * J,
        ref=(cm.GOAL_Q_OFFSET, np.asarray(meta["default_joint_pos"], np.float32), np.asarray(meta["action_scale"], np.float32)),
    )
    maps = sym.build(fake_xm)
    sym.check(fake_xm, maps, verbose=False)
    print("[PASS] test_sym_check_compact")


if __name__ == "__main__":
    test_bins_and_no_dead_edges()
    test_goal_window_parity_and_no_cross_clip()
    test_sample_valid_starts_safe()
    test_gap_nets_parity()
    test_e2e_compact_store_load_and_prior()
    test_sym_check_compact()
    print("BONES_V6_TESTS ALL PASS")
