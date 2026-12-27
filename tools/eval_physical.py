"""Reward-independent physical metrics evaluator for XMimic runs.

Evaluates XMimic checkpoints using the XMimic simulator (MuJoCo Warp, eval_mode=True,
all LAFAN1 clips) and records both reward and reward-independent physical error metrics
over alive steps:
  - norm_return, n_failed
  - joint_mae_rad, joint_rmse_rad
  - body_pos_err_m
  - xy_drift_mean_m, xy_drift_end_m, xy_drift_p90_m
  - action_rate_l2, action_rate_mae
  - optional all_sc_pct (when --full_sc 1 enables synchronized robot-robot broadphase masks)

Usage:
  python tools/eval_physical.py <run_dir> [<run_dir2> ...] [--reps 1] [--max_ckpts 1] [--full_sc 0]
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import inspect
import json
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _load_enable_full_self_collision(repo_root: str):
    try:
        from xmimic.self_col import enable_full_self_collision
        return enable_full_self_collision
    except ImportError:
        path = os.path.join(repo_root, "xmimic", "self_col.py")
        spec = importlib.util.spec_from_file_location("_xmimic_v5_self_col", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load self_col fallback from {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.enable_full_self_collision


def _pick_ckpts(run_dir: str, max_ckpts: int) -> list[str]:
    files = sorted(glob.glob(os.path.join(run_dir, "ckpt_*.npz")))
    if not files:
        files = sorted(glob.glob(os.path.join(run_dir, "ckpt", "*.npz")))
    if not files:
        return []
    if max_ckpts <= 0 or len(files) <= max_ckpts:
        return files
    if max_ckpts == 1:
        return [files[-1]]
    idxs = sorted({round(i * (len(files) - 1) / (max_ckpts - 1)) for i in range(max_ckpts)})
    return [files[i] for i in idxs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="XMimic run directories")
    ap.add_argument("--xmimic_root", default="", help="Path containing xmimic package")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max_ckpts", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--full_sc", type=int, default=0, help="1: enable full robot-robot self-collision and log all_sc_pct")
    ap.add_argument("--out", default="eval_physical.jsonl")
    ap.add_argument("--data_dir", default="", help="Override LAFAN1 motion dir if needed")
    args = ap.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root_add = args.xmimic_root or repo_root
    if root_add not in sys.path:
        sys.path.insert(0, root_add)

    import jax
    import jax.numpy as jnp
    import numpy as np

    from xmimic import nets
    from xmimic.evaluate import load_ckpt
    from xmimic.kin import Kinematics
    from xmimic.mdp import MAX_STEP_REWARD, MDP
    from xmimic.model import load_model
    from xmimic.motion import GOAL_Q_OFFSET, load_motion
    from xmimic.sim import Sim

    for run_dir in args.runs:
        files = _pick_ckpts(run_dir, args.max_ckpts)
        if not files:
            print(f"[phys_eval] SKIP (no ckpts): {run_dir}", flush=True)
            continue
        cks = [load_ckpt(f) for f in files]
        cfg = cks[0][2].get("args", {})
        nets.configure(cfg)
        motion_dir = args.data_dir or cfg.get("motion_dir") or cfg.get("data_dir")
        if not motion_dir:
            motion_dir = os.path.join(repo_root, "data", "lafan1_g1")
        mj, meta = load_model()
        n_sc = 0
        robot_gmask = None
        if args.full_sc:
            enable_full_self_collision = _load_enable_full_self_collision(repo_root)
            n_sc = enable_full_self_collision(mj, meta)
            gmask = np.zeros(mj.ngeom, dtype=bool)
            for gid in meta["robot_geom_ids"]:
                if mj.geom_contype[gid] != 0 or mj.geom_conaffinity[gid] != 0:
                    gmask[int(gid)] = True
            robot_gmask = jnp.asarray(gmask)
        kin = Kinematics(meta)
        feet = [meta["tracked_bodies"].index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
        motion = load_motion(motion_dir, kin, feet)
        C = len(motion.names)
        K, Hh = int(cfg.get("goal_frames", 10)), int(cfg.get("hist", 1))
        obs_mode = cfg.get("obs_mode", "default")
        ref = (GOAL_Q_OFFSET, jnp.asarray(meta["default_joint_pos"], jnp.float32), jnp.asarray(meta["action_scale"], jnp.float32))
        M, R = len(cks), args.reps
        N = M * R * C

        params = jax.tree.map(lambda *x: jnp.stack(x), *[c[0] for c in cks])
        bufs = jax.tree.map(lambda *x: jnp.stack(x), *[c[1] for c in cks])
        sim = Sim(mj, meta, N, None, eval_mode=True)
        _mdp_has_obs_mode = "obs_mode" in inspect.signature(MDP.__init__).parameters
        sim.mdp = MDP(kin, meta["default_joint_pos"], feet, sim.layout.dim, **({"obs_mode": "default"} if _mdp_has_obs_mode else {}))
        obs_mdp = sim.mdp if (obs_mode == "default" or not _mdp_has_obs_mode) else MDP(kin, meta["default_joint_pos"], feet, sim.layout.dim, obs_mode=obs_mode)
        clip_of = jnp.arange(N) % C
        model_b, st = sim.init(jax.random.PRNGKey(0), motion)
        st = sim.reset_masked(motion, st, jnp.ones(N, bool), jax.random.PRNGKey(1), frames=motion.clip_start[clip_of])
        clip_end = motion.clip_end[clip_of]
        o = obs_mdp.obs(motion, sim.state(st["data"]), st["a_prev"], st["xi"], st["f"])
        z = jnp.zeros(N, jnp.float32)
        carry = {
            "st": st,
            "hist": jnp.broadcast_to(o[:, None], (N, Hh, o.shape[-1])),
            "ret": z,
            "alive_cnt": z,
            "j_mae_sum": z,
            "j_mse_sum": z,
            "bpos_sum": z,
            "xyd_sum": z,
            "xyd_last": z,
            "arate_l2_sum": z,
            "arate_mae_sum": z,
            "sc_sum": z,
            "first": jnp.ones((), bool),
        }

        def act(p, b, h, g):
            return nets.pi_apply(p, b, h, g, ref)

        @jax.jit
        def run(carry, model_b, motion):
            def step(cr, _):
                st = cr["st"]
                S_pre = sim.state(st["data"])
                o = obs_mdp.obs(motion, S_pre, st["a_prev"], st["xi"], st["f"])
                h = jnp.where(cr["first"], cr["hist"], jnp.concatenate((cr["hist"][:, 1:], o[:, None]), 1))
                g = motion.goal(st["f"], K)
                a = jax.vmap(act)(params, bufs, h.reshape(M, R * C, *h.shape[1:]), g.reshape(M, R * C, -1)).reshape(N, -1)
                alive = ~st["done_eval"]
                alive_f = alive.astype(jnp.float32)
                da = a - st["a_prev"]
                ar_l2 = jnp.linalg.norm(da, axis=-1)
                ar_mae = jnp.abs(da).mean(-1)
                f_pre = st["f"]
                st1, out = sim.step_core(model_b, motion, st, a)
                f1 = jnp.minimum(f_pre + 1, clip_end)
                S1 = sim.state(st1["data"])
                p1, R1, v1, w1, q1, qd1 = S1
                dq = q1 - motion.q[f1]
                j_mae = jnp.abs(dq).mean(-1)
                j_mse = jnp.square(dq).mean(-1)
                bp, _, _, _ = sim.mdp.kin.forward(p1, R1, v1, w1, q1, qd1)
                rp, _, _, ref_bp = sim.mdp._anchored_ref(motion, p1, R1, f1)
                bpos = jnp.linalg.norm(bp - ref_bp, axis=-1).mean(-1)
                xyd = jnp.linalg.norm(p1[:, :2] - rp[:, :2], axis=-1)
                if args.full_sc and robot_gmask is not None:
                    d1 = st1["data"]
                    con = d1._impl.contact
                    g1_c = con.geom[..., 0]
                    g2_c = con.geom[..., 1]
                    dist_c = con.dist
                    wid_c = con.worldid
                    ncon = d1._impl.nacon
                    idx_c = jnp.arange(g1_c.shape[-1])
                    valid_c = (idx_c < ncon) & (dist_c <= 0.0)
                    rr = valid_c & robot_gmask[jnp.clip(g1_c, 0, mj.ngeom - 1)] & robot_gmask[jnp.clip(g2_c, 0, mj.ngeom - 1)]
                    wid_s = jnp.clip(wid_c, 0, N - 1)
                    sc_any = (jnp.zeros((N,), jnp.int32).at[wid_s].add(rr.astype(jnp.int32)) > 0).astype(jnp.float32)
                else:
                    sc_any = jnp.zeros((N,), jnp.float32)
                st1 = {**st1, "f": jnp.minimum(st1["f"], clip_end - 1)}
                return {
                    "st": st1,
                    "hist": h,
                    "ret": cr["ret"] + jnp.where(alive, out["r"], 0.0),
                    "alive_cnt": cr["alive_cnt"] + alive_f,
                    "j_mae_sum": cr["j_mae_sum"] + jnp.where(alive, j_mae, 0.0),
                    "j_mse_sum": cr["j_mse_sum"] + jnp.where(alive, j_mse, 0.0),
                    "bpos_sum": cr["bpos_sum"] + jnp.where(alive, bpos, 0.0),
                    "xyd_sum": cr["xyd_sum"] + jnp.where(alive, xyd, 0.0),
                    "xyd_last": jnp.where(alive, xyd, cr["xyd_last"]),
                    "arate_l2_sum": cr["arate_l2_sum"] + jnp.where(alive, ar_l2, 0.0),
                    "arate_mae_sum": cr["arate_mae_sum"] + jnp.where(alive, ar_mae, 0.0),
                    "sc_sum": cr["sc_sum"] + jnp.where(alive, sc_any, 0.0),
                    "first": jnp.zeros((), bool),
                }, None

            carry, _ = jax.lax.scan(step, carry, None, length=args.chunk)
            return carry, carry["st"]["done_eval"].all()

        t0 = time.time()
        n_steps = 0
        while True:
            carry, all_done = run(carry, model_b, motion)
            n_steps += args.chunk
            if bool(all_done):
                break
        dt_s = time.time() - t0

        cnt = np.maximum(np.asarray(carry["alive_cnt"]).reshape(M, R, C), 1.0)
        ret = np.asarray(carry["ret"]).reshape(M, R, C)
        failed = np.asarray(carry["st"]["failed_eval"]).reshape(M, R, C)
        clip_len = np.asarray(motion.clip_end - motion.clip_start + 1)
        norm = ret / ((clip_len - 1) * MAX_STEP_REWARD)
        j_mae = np.asarray(carry["j_mae_sum"]).reshape(M, R, C) / cnt
        j_rmse = np.sqrt(np.asarray(carry["j_mse_sum"]).reshape(M, R, C) / cnt)
        bpos = np.asarray(carry["bpos_sum"]).reshape(M, R, C) / cnt
        xyd_m = np.asarray(carry["xyd_sum"]).reshape(M, R, C) / cnt
        xyd_e = np.asarray(carry["xyd_last"]).reshape(M, R, C)
        ar_l2 = np.asarray(carry["arate_l2_sum"]).reshape(M, R, C) / cnt
        ar_mae = np.asarray(carry["arate_mae_sum"]).reshape(M, R, C) / cnt
        sc_pct = 100.0 * np.asarray(carry["sc_sum"]).reshape(M, R, C) / cnt

        out_path = os.path.join(run_dir, args.out)
        with open(out_path, "w", encoding="utf-8") as fh:
            for m, (fp, (_, _, mt)) in enumerate(zip(files, cks)):
                rec = {
                    "ckpt": os.path.basename(fp),
                    "iteration": int(mt["iteration"]),
                    "train_wall_min": float(mt["wall_time"] / 60.0),
                    "reps": int(R),
                    "clips": int(C),
                    "full_sc": int(args.full_sc),
                    "n_sc_geoms": int(n_sc),
                    "norm_return": float(norm[m].mean()),
                    "n_failed": float(failed[m].sum(-1).mean()),
                    "joint_mae_rad": float(j_mae[m].mean()),
                    "joint_rmse_rad": float(j_rmse[m].mean()),
                    "body_pos_err_m": float(bpos[m].mean()),
                    "xy_drift_mean_m": float(xyd_m[m].mean()),
                    "xy_drift_end_m": float(xyd_e[m].mean()),
                    "xy_drift_p90_m": float(np.percentile(xyd_e[m], 90)),
                    "action_rate_l2": float(ar_l2[m].mean()),
                    "action_rate_mae": float(ar_mae[m].mean()),
                    "all_sc_pct": float(sc_pct[m].mean()),
                    "eval_s": float(dt_s),
                }
                fh.write(json.dumps(rec) + "\n")
                sc_str = f" allSC={rec['all_sc_pct']:.2f}%" if args.full_sc else ""
                print(
                    f"[phys_eval] {os.path.basename(run_dir)} it={rec['iteration']:5d} ({rec['train_wall_min']:5.2f}m) "
                    f"ret={rec['norm_return']:.4f} fail={rec['n_failed']:.2f}/{C} "
                    f"j_mae={rec['joint_mae_rad']:.4f}rad bpos={rec['body_pos_err_m']:.4f}m "
                    f"xy_m={rec['xy_drift_mean_m']:.3f}m xy_end={rec['xy_drift_end_m']:.3f}m(p90={rec['xy_drift_p90_m']:.3f}) "
                    f"arate_l2={rec['action_rate_l2']:.3f}{sc_str}",
                    flush=True,
                )
        print(f"[phys_eval] DONE {run_dir}: {n_steps} steps in {dt_s:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
