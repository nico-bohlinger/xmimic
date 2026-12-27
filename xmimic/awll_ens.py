"""AWLL-Ens: 4-GPU zero-sync independent-learner action-averaged ensemble trainer.

Layout on 4 GPUs (devA, devW, devL1, devL2):
  devA  : 15,360-env simulator + replay buffer; executes mean or env-sharded split actions of K in {2, 4} members
  devW  : replay replica + shared world-model updates (no critic offload)
  devL1 : M = K // 2 independent policy+critic members (even indices: 0[, 2])
  devL2 : M = K // 2 independent policy+critic members (odd indices: 1[, 3])

Zero gradient, policy, or critic synchronization between devL1 and devL2.
With XMIMIC_STACK_EXPORT=1, tools/time_bones.py times a single stacked ckpt_{it:06d}.npz.
Otherwise checkpoints write ckpt_{it:06d}_m{m}.npz (exact export_policy format) plus ckpt_{it:06d}_ens.json
and ens_clock.jsonl (with fsync on files and directory).
"""

from __future__ import annotations

import concurrent.futures
from functools import cache, partial
import json
import os
from pathlib import Path
import queue
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import buffer as rb
from . import contact_count, nets
from .aot_cache import AOTCache, AOTSpec
from .multi_gpu import (
    ACTOR_KEYS_AWL,
    StepCounts,
    learner_options,
    make_unpack,
    make_unpack3,
    pack,
    pack3,
    sds,
)
from .runtime import compile_all, dump_wm_state, export_policy, freeze_gc, test_inputs, write_json
from .screen import Screen

MEMBER_KEYS = ("pi", "opt_pi", "avg", "avg_n", "nonfinite", "critic", "opt_v", "critic_b")


def _export_group(path, averages, info, history, goals, actions):
    """One timed policy file. Each member keeps its own weights and input statistics."""
    count = info["ens_members"]
    if len(averages) != count or len(actions) != count or count not in (2, 4):
        raise ValueError("Incomplete policy group")
    group = jax.tree.map(lambda *arrays: np.stack(arrays), *averages)
    member = {key: info[key] for key in ("iteration", "sim_steps", "wall_time")}
    member.update(seed=info["args"]["seed"], sha256=None)
    meta = dict(info, members=[dict(member, ens_member=i) for i in range(count)])
    action = np.mean(np.stack(actions), axis=0, dtype=np.float32)
    export_policy(str(path), group, meta, (history, goals, action))
    _fsync_file_and_dir(path)


def _fsync_file_and_dir(path: Path):
    with path.open("rb") as f:
        os.fsync(f.fileno())
    d = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(d)
    finally:
        os.close(d)


def _atomic_write_json(path: Path, obj: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_file_and_dir(path)


def _extract_member(src: dict, key, it):
    out = {k: src[k] for k in MEMBER_KEYS}
    out["key"] = key
    out["it"] = it
    return out


def _avg_member_tree(member: dict):
    return jax.tree.map(jnp.copy, member["avg"])


def _assemble_ordered(res_l1: tuple, res_l2: tuple) -> tuple:
    """Interleave devL1 (even members) and devL2 (odd members) into canonical 0..K-1 order."""
    out = []
    for a, b in zip(res_l1, res_l2):
        out.append(a)
        out.append(b)
    return tuple(out)


def combine_host_learner_stats(sl1_vals: list[dict], sl2_vals: list[dict]) -> dict:
    """Combine learner 1 and learner 2 stats on host (avoids cross-device JAX ops)."""
    def _mean_key(key: str) -> float:
        return float(np.mean([0.5 * (float(a[key]) + float(b[key])) for a, b in zip(sl1_vals, sl2_vals)]))

    return {
        "pi": _mean_key("pi"),
        "v": _mean_key("v"),
        "ir": _mean_key("ir"),
        "gn": _mean_key("gn"),
        "surv": _mean_key("surv"),
        "lr": float(sl1_vals[-1]["lr"]),
        "pi_lr": float(sl1_vals[-1]["pi_lr"]),
        "nonfinite": int(float(sl1_vals[-1]["nonfinite"]) + float(sl2_vals[-1]["nonfinite"])),
    }


def _setup_ens_line(cfg, devs, compile_s, t_proc, t_c, k):
    print(
        f"setup {t_c - t_proc:.1f} s | layout AWLL-Ens(K={k}, collect={cfg.ens_collect}): {devs[:cfg.gpus]} | "
        f"aot compile {compile_s:.1f} s (excluded from the training clock)",
        flush=True,
    )
    write_json(
        os.path.join(cfg.log_dir, "compile.json"),
        {"compile_s": compile_s, "ens_members": k, "ens_collect": cfg.ens_collect},
    )


def run_awll_ens(cfg, xm, consts, carry, devs, prober, hand_off, set_focus, meta, extra_cols, t_proc, quick=None):
    assert cfg.gpus >= 4 and len(devs) >= 4, "AWLL-Ens requires 4 GPUs"
    assert cfg.ens_members in (2, 4), f"unsupported ens_members={cfg.ens_members}"
    assert prober is None, "AWLL-Ens does not use eprobe prober"
    k = cfg.ens_members
    m_per = k // 2
    devA, devW, devL1, devL2 = devs[0], devs[1], devs[2], devs[3]
    put = partial(jax.device_put, may_alias=False)
    f32 = jnp.float32
    n_max = int(np.ceil(1.0 / cfg.utd - 1e-9))
    wm_key = "wm_avg" if cfg.wm_ema > 0.0 else "wm"

    @cache
    def motion_on(dev):
        return jax.device_put({"motion": consts["motion"]}, dev)

    unpack_pi, unpack_wm = make_unpack(carry["pi"]), make_unpack(carry["wm"])

    # Build K independent policy+critic members (member 0 from carry, 1..K-1 freshly initialized with distinct keys)
    base_key = carry["key"]
    it0 = carry["it"]
    members_init = [_extract_member(carry, jax.random.fold_in(base_key, 7), it0)]
    for m_idx in range(1, k):
        m_dict = xm.init_member(jax.random.fold_in(base_key, 1000 + m_idx), carry["pi_b"])
        members_init.append(_extract_member(m_dict, jax.random.fold_in(base_key, 2000 + m_idx), it0))

    cA = {kk: carry[kk] for kk in ACTOR_KEYS_AWL}
    cA["key"], cA["it"] = base_key, it0
    cW = put(
        {
            "buf": carry["buf"],
            **{kk: carry[kk] for kk in ("wm", "wm_avg", "opt_wm") if kk in carry},
            "key": jax.random.fold_in(base_key, 11),
            "it": it0,
        },
        devW,
    )
    consts_L1 = motion_on(devL1)
    consts_L2 = motion_on(devL2)
    cL1 = put(tuple(members_init[0::2]), devL1)
    cL2 = put(tuple(members_init[1::2]), devL2)

    pack_j = jax.jit(pack)
    p1_pk0 = tuple(pack_j(m["pi"]) for m in cL1)
    p2_pk0 = tuple(pack_j(m["pi"]) for m in cL2)
    pis_pk0 = put(_assemble_ordered(p1_pk0, p2_pk0), devA)

    def actor(consts_in, cA_in, pis_pk, n):
        it = cA_in["it"]
        key, k_c, k_b = jax.random.split(cA_in["key"], 3)
        acc = cA_in["step_acc"] + 1.0 / cfg.utd
        n_dev = jnp.floor(acc).astype(jnp.int32)
        ptr0 = cA_in["buf"]["ptr"]
        pis = tuple(unpack_pi(p) for p in pis_pk)
        tmp = {**cA_in, "key": key, "step_acc": acc - n, "pi": pis}
        tmp, cstats = xm.collect(consts_in, tmp, k_c, n)
        tmp = xm.decay_tick(tmp, it, cstats)
        idx = (ptr0 + jnp.arange(n_max)) % tmp["buf"]["s"].shape[0]
        msg_w = {
            "rows": {kk: tmp["buf"][kk][idx] for kk in rb.FIELDS},
            "n": jnp.asarray(n, jnp.int32),
            "wm_b": jax.tree.map(lambda x: x + 0, tmp["wm_b"]),
        }
        if cfg.hard_follow > 0 and cfg.hard_slots > 0:
            msg_w["bin_fail"] = tmp["env"]["bin_fail"] + 0
        fw_pi = xm._follow_w(tmp["env"]) if (cfg.hard_follow_pi > 0 and cfg.hard_slots > 0) else None
        k_bs = jax.random.split(k_b, k)
        batches = [
            xm.sample_policy_batch(consts_in, tmp["buf"], k_bs[i], fw=fw_pi, practice=tmp["env"].get("practice"), update=it)
            for i in range(k)
        ]
        pi_b_cp = jax.tree.map(lambda x: x + 0, tmp["pi_b"])
        dec_cp = tmp["decay_at"] + 0
        msg_l1 = {"batches": tuple(batches[0::2]), "pi_b": pi_b_cp, "decay_at": dec_cp}
        msg_l2 = {"batches": tuple(batches[1::2]), "pi_b": pi_b_cp, "decay_at": dec_cp}
        out = {kk: tmp[kk] for kk in cA_in}
        out["it"] = it + 1
        stats = {
            "n_coll": jnp.asarray(n, f32),
            **cstats,
            "sim_steps": tmp["sim_steps"],
            "decay_at": tmp["decay_at"].astype(f32),
            "n_mismatch": (n_dev != n).astype(f32),
        }
        return out, msg_w, msg_l1, msg_l2, stats

    def wm_learner(cW_in, msg_w):
        it = cW_in["it"]
        lr = xm.lr_at(it.astype(f32))
        key, k_w = jax.random.split(cW_in["key"])
        buf = cW_in["buf"]
        idx = (buf["ptr"] + jnp.arange(n_max)) % buf["s"].shape[0]
        buf = {
            **buf,
            **{kk: buf[kk].at[idx].set(msg_w["rows"][kk]) for kk in rb.FIELDS},
            "ptr": (buf["ptr"] + msg_w["n"]) % buf["s"].shape[0],
            "size": jnp.minimum(buf["size"] + msg_w["n"], buf["s"].shape[0]),
        }
        wm_in_cr = {"buf": buf, "wm": cW_in["wm"], "wm_b": msg_w["wm_b"], "opt_wm": cW_in["opt_wm"]}
        if "bin_fail" in msg_w:
            wm_in_cr["env"] = {"bin_fail": msg_w["bin_fail"]}
        tmp, wstats = xm.wm_updates(wm_in_cr, k_w, xm.wm_lr(lr, it))
        out, wm = {"buf": tmp["buf"], "wm": tmp["wm"], "opt_wm": tmp["opt_wm"], "key": key, "it": it + 1}, tmp["wm"]
        if cfg.wm_ema > 0.0:
            out["wm_avg"] = xm.wm_average(cW_in["wm_avg"], wm, it)
            wm = xm.wm_for_policy(out["wm_avg"], wm, it)
        msg_wm = {"wm": pack(wm), "wm_b": jax.tree.map(lambda x: x + 0, msg_w["wm_b"])}
        return out, msg_wm, {"wm": wstats["wm"][-1], "wm8": wstats["wm8"][-1]}

    def ens_learner(consts_in, cL_tuple, msg_l, msg_wm):
        wm = unpack_wm(msg_wm["wm"])
        wm_b = msg_wm["wm_b"]
        pi_b = msg_l["pi_b"]
        decay_at = msg_l["decay_at"].astype(f32)
        new_members = []
        pis_out = []
        stat_list = []
        for j in range(m_per):
            cm = cL_tuple[j]
            it = cm["it"]
            itf = it.astype(f32)
            lr = xm.lr_at(itf)
            pi_lr = lr * xm.pi_mult(itf, decay_at)
            crit_lr = xm.critic_lr(lr)
            key, k_p = jax.random.split(cm["key"])
            tmp = {**cm, "key": key, "wm": wm, "wm_b": wm_b, "pi_b": pi_b}
            tmp, pstats = xm.policy_update(consts_in, tmp, k_p, crit_lr, pi_lr, batch=msg_l["batches"][j], critic_out=False)
            nm = {kk: tmp[kk] for kk in MEMBER_KEYS}
            nm["key"] = key
            nm["it"] = it + 1
            new_members.append(nm)
            pis_out.append(pack(tmp["pi"]))
            stat_list.append({**pstats, "lr": lr, "pi_lr": pi_lr, "nonfinite": tmp["nonfinite"].astype(f32)})
        mean_stats = {kk: sum(s[kk] for s in stat_list) / jnp.float32(m_per) for kk in stat_list[0]}
        mean_stats["nonfinite"] = sum(s["nonfinite"] for s in stat_list)
        mean_stats["lr"] = stat_list[0]["lr"]
        mean_stats["pi_lr"] = stat_list[0]["pi_lr"]
        return tuple(new_members), tuple(pis_out), mean_stats

    flat_c = os.environ.get("XMIMIC_FLAT_CONSTS", "0") == "1"
    consts_A = consts
    _c_def = None
    if flat_c:
        _c_leaves, _c_def = jax.tree.flatten(consts)
        consts_A = tuple(_c_leaves)

    sched = StepCounts(cfg.utd, float(jax.device_get(cA["step_acc"])))
    prog = quick.loading() if quick else None
    aot = None if quick else AOTCache.from_env(xm, cfg)

    def _actor_raw(c_in, cA_in, pis_pk, n):
        c_full = jax.tree.unflatten(_c_def, c_in) if flat_c else c_in
        return actor(c_full, cA_in, pis_pk, n)

    def actor_pk(c_in, cA_in, pis_pk, n):
        out, mw, ml1, ml2, sa = _actor_raw(c_in, cA_in, pis_pk, n)
        return out, pack3(mw), pack3((ml1, sa)), pack3(ml2)

    def wm_pk(cW_in, mw_p):
        out, mwm, sw = wm_learner(cW_in, un_w(mw_p))
        return out, pack3(mwm), sw

    def l1_pk(consts_in, cL_t, ml_p, mwm_p):
        return ens_learner(consts_in, cL_t, un_l1_stats(ml_p)[0], un_wm(mwm_p))

    def l2_pk(consts_in, cL_t, ml_p, mwm_p):
        return ens_learner(consts_in, cL_t, un_l2(ml_p), un_wm(mwm_p))

    screened = cfg.bones_curriculum == 2 and cfg.practice_screen_enabled and xm.sim.practice is not None
    built = None
    if screened:
        motions = {devA: xm.motion, devL1: consts_L1["motion"], devL2: consts_L2["motion"]}
        on = [d for d in devs[: cfg.gpus] if d in motions]
        screen_kw = {"motions": {d: motions[d] for d in on}, "width": int(os.environ.get("XMIMIC_SCREEN_WIDTH", "16384"))}
        built = quick.pool.submit(Screen, xm, **screen_kw) if quick else None

    pack_wm_init = jax.jit(lambda w, wb: pack3({"wm": pack(w), "wm_b": wb}))

    lopts = learner_options(cfg)
    specs, jobs, jnames, jw = [], [], [], []

    def _add_job(nm, fn, *args, kw=None, dev=None, static_argnums=()):
        jnames.append(nm)
        if quick or aot is not None:
            specs.append(AOTSpec(nm, fn, args, static_argnums=static_argnums, compile_kwargs=kw, target_devices=None if dev is None else [dev]))
            return
        lw = fn.lower(*args)
        try:
            jw.append(len(lw.as_text()))
        except Exception:
            jw.append(0)
        jobs.append(partial(lw.compile, **kw) if kw else lw.compile)

    warm_in = {**cA, "pi": unpack_pi(pis_pk0[0])}

    # Tracing the actor also initializes the physics engine. On a hit QuickStart already
    # attached its library, so load both unpackers with the training programs.
    if prog is None:
        mw_t, ml1_t, ml2_t, sa_t = jax.eval_shape(partial(_actor_raw, n=sched.counts[0]), consts_A, cA, pis_pk0)[1:]
        mwm_t = jax.eval_shape(wm_learner, cW, sds(mw_t, devW))[1]
        un_w = make_unpack3(mw_t)
        un_l1_stats = make_unpack3((ml1_t, sa_t))
        un_l2 = make_unpack3(ml2_t)
        un_wm = make_unpack3(mwm_t)

        mw_aval = jax.eval_shape(pack3, mw_t)
        ml1_aval = jax.eval_shape(pack3, (ml1_t, sa_t))
        ml2_aval = jax.eval_shape(pack3, ml2_t)
        mwm_aval = jax.eval_shape(pack3, mwm_t)

        _add_job("ens_warm", xm.make_warmup(cfg.warmup_steps), consts, warm_in, dev=devA)
        for n in sched.counts:
            _add_job(f"ens{k}_{cfg.ens_collect}_actor{n}", jax.jit(actor_pk, static_argnums=(3,), donate_argnums=(1,)), consts_A, cA, pis_pk0, n, dev=devA, static_argnums=(3,))
        _add_job("ens_wm", jax.jit(wm_pk, donate_argnums=(0,)), cW, sds(mw_aval, devW), kw=lopts, dev=devW)
        _add_job(f"ens{k}_l1", jax.jit(l1_pk, donate_argnums=(1,)), consts_L1, cL1, sds(ml1_aval, devL1), sds(mwm_aval, devL1), kw=lopts, dev=devL1)
        _add_job(f"ens{k}_l2", jax.jit(l2_pk, donate_argnums=(1,)), consts_L2, cL2, sds(ml2_aval, devL2), sds(mwm_aval, devL2), kw=lopts, dev=devL2)

        _add_job("ens_stats", jax.jit(lambda m: un_l1_stats(m)[1]), sds(ml1_aval, devL1), dev=devL1)
        if screened:
            _add_job("ens_wm_b", jax.jit(lambda m: un_wm(m)["wm_b"]), sds(mwm_aval, devL1), dev=devL1)

    if screened:
        scr_obj = built.result() if built is not None else Screen(xm, **screen_kw)
        if prog is None:
            avg_pi_tmpl = tuple(m["avg"][0] for m in members_init)
            avg_pib_tmpl = members_init[0]["avg"][1]
            screen_in = jax.eval_shape(lambda *x: x, (avg_pi_tmpl, avg_pib_tmpl, carry["wm"], carry["wm_b"]), carry["env"]["practice"])
            for sp in scr_obj.specs(*screen_in):
                jnames.append(sp.name)
                if quick or aot is not None:
                    specs.append(sp)
                else:
                    jw.append(0)
                    jobs.append(sp.fn.lower(*sp.args).compile)

    t_c = time.time()
    if quick:
        vector = quick.test_spec(xm)
        if prog is None:
            prog = quick.compile(xm, [*specs, vector])
    else:
        out_raw = aot.compile_specs(specs) if aot is not None else compile_all(jobs, names=jnames, weights=jw)
        prog = dict(zip(jnames, out_raw)) if not isinstance(out_raw, dict) else out_raw
    un_sa = prog["ens_stats"]
    warm_c = prog["ens_warm"]
    act_c = {n: prog[f"ens{k}_{cfg.ens_collect}_actor{n}"] for n in sched.counts}
    wm_c = prog["ens_wm"]
    l1_c = prog[f"ens{k}_l1"]
    l2_c = prog[f"ens{k}_l2"]
    if screened:
        un_wm_b = prog["ens_wm_b"]
        scr_obj.ready(prog)
    _setup_ens_line(cfg, devs, time.time() - t_c, t_proc, t_c, k)

    # Checkpoint writer (atomic export_policy + ens.json + ens_clock.jsonl)
    cpu = jax.devices("cpu")[0]
    if quick:
        test_oh, test_g = jax.device_get(prog["test"](*vector.args))
    else:
        make_test_fn, test_args = test_inputs(xm, cfg)
        test_oh, test_g = jax.device_get(jax.jit(make_test_fn)(*test_args))
    test_oh_c, test_g_c = jax.device_put(test_oh, cpu), jax.device_put(test_g, cpu)
    test_act = jax.jit(lambda avg, oh, g: nets.pi_apply(avg[0], avg[1], oh, g, xm.ref), backend="cpu")
    ckpt_pool = concurrent.futures.ThreadPoolExecutor(1)
    ckpt_futs = []
    source_states = getattr(xm.motion, "library_sha256", None) or getattr(xm.motion, "states_sha256", None)
    args_meta = dict(meta)
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    clock_path = log_dir / "ens_clock.jsonl"
    _atomic_write_json(
        log_dir / "ens_meta.json",
        {"ens_members": k, "ens_collect": cfg.ens_collect, "layout": "AWLL-Ens", "args": args_meta},
    )

    def _write_ckpt(it_c, wall_c, sim_steps_c, avg_hosts):
        info = {
            "iteration": int(it_c),
            "wall_time": float(wall_c),
            "sim_steps": float(sim_steps_c),
            "args": args_meta,
            "ens_members": int(k),
            "ens_collect": cfg.ens_collect,
        }
        if source_states:
            info["training_states_sha256"] = source_states
        actions = [
            np.asarray(jax.device_get(test_act(jax.device_put(avg, cpu), test_oh_c, test_g_c)), np.float32)
            for avg in avg_hosts
        ]
        if os.environ.get("XMIMIC_STACK_EXPORT") == "1":
            path = log_dir / f"ckpt_{it_c:06d}.npz"
            _export_group(path, avg_hosts, info, test_oh, test_g, actions)
            print(f"[ckpt] it={it_c} K={k} {path.name}", flush=True)
            return
        member_files = []
        for m_idx, (avg_h, test_a) in enumerate(zip(avg_hosts, actions)):
            fname = f"ckpt_{it_c:06d}_m{m_idx}.npz"
            fpath = log_dir / fname
            export_policy(str(fpath), avg_h, dict(info, ens_member=m_idx), (test_oh, test_g, test_a))
            _fsync_file_and_dir(fpath)
            member_files.append(fname)
        ens_path = log_dir / f"ckpt_{it_c:06d}_ens.json"
        ens_obj = {
            "iteration": int(it_c),
            "wall_time": float(wall_c),
            "sim_steps": float(sim_steps_c),
            "ens_members": int(k),
            "ens_collect": cfg.ens_collect,
            "members": member_files,
        }
        _atomic_write_json(ens_path, ens_obj)
        elapsed_total = time.time() - t_proc
        with clock_path.open("a") as cf:
            cf.write(
                json.dumps(
                    {
                        "event": "checkpoint",
                        "iteration": int(it_c),
                        "elapsed_s": elapsed_total,
                        "wall_time": float(wall_c),
                        "file": ens_path.name,
                        "members": member_files,
                    }
                )
                + "\n"
            )
            cf.flush()
            os.fsync(cf.fileno())
        print(f"[ckpt] it={it_c} t={wall_c:.2f}s total={elapsed_total:.2f}s K={k} {ens_path.name}", flush=True)

    # Warmup on devA and sync replay buffer to devW
    freeze_gc()
    t0 = time.time()
    cA_w, _ = warm_c(consts, warm_in)
    cA = {kk: cA_w[kk] for kk in ACTOR_KEYS_AWL + ("key", "it")}
    cW = {**cW, "buf": put(cA["buf"], devW)}
    jax.block_until_ready((cA["it"], cW["buf"]["ptr"]))

    # Actor background thread
    q_pi, q_msg = queue.Queue(), queue.Queue()
    actor_state = {"cA": cA, "error": None}

    def actor_loop():
        try:
            while True:
                pi_in = q_pi.get()
                if pi_in is None:
                    return
                pi_dev = put(pi_in, devA)
                c_next, mw_p, ml1_p, ml2_p = act_c[sched.next()](consts_A, actor_state["cA"], pi_dev)
                actor_state["cA"] = c_next
                q_msg.put((put(mw_p, devW), put(ml1_p, devL1), put(ml2_p, devL2)))
        except Exception as e:
            actor_state["error"] = e
            q_msg.put(None)

    thA = threading.Thread(target=actor_loop, daemon=True)
    thA.start()

    init_wm_msg = pack_wm_init(jax.device_get(cW[wm_key]), jax.device_get(cA["wm_b"]))
    msg_wm1 = put(init_wm_msg, devL1)
    msg_wm2 = put(init_wm_msg, devL2)

    # Prime actor -1; do NOT run wm_c yet so it=1 applies msg_w exactly once.
    q_pi.put(pis_pk0)
    res0 = q_msg.get()
    if res0 is None:
        raise actor_state["error"]
    msg_w, msg_l1, msg_l2 = res0
    sa_cur = un_sa(msg_l1)

    exW = concurrent.futures.ThreadPoolExecutor(1)
    exL2 = concurrent.futures.ThreadPoolExecutor(1)

    def wm_round(mw_in):
        nonlocal cW
        cW, mwm_p, sw = wm_c(cW, mw_in)
        return put(mwm_p, devL1), put(mwm_p, devL2), sw

    def l2_round(cL_in, ml_in, mwm_in):
        return l2_c(consts_L2, cL_in, ml_in, mwm_in)

    # Queue actor 0 ahead of learners (exact count: 1 primed + (iterations - 1) in loop = iterations total)
    if cfg.iterations > 1:
        q_pi.put(pis_pk0)

    bc_on = screened
    bc_state = {"t1": False, "last_screen": -1e9, "screen_it": -1, "due": ""}
    real_iters = set(cfg.real_passes())
    acc_stats = []
    t_log, it_log = time.time(), 0
    n_mismatch = 0.0
    csv_path = log_dir / "train_log.csv"
    csv_f = csv_path.open("w")
    csv_cols = ("iteration", "wall_min", "sim_steps", "wm", "wm8", "pi", "v", "ir", "gn", "surv", "ep_len", "term_frac", "it_per_s", "lr", "pi_lr", "nonfinite")
    csv_f.write(",".join(csv_cols) + "\n")
    csv_f.flush()

    stop = False
    for it in range(1, cfg.iterations + 1):
        do_screen_pass = False
        deferred_pi = None
        if bc_on and it < cfg.iterations and (it % cfg.log_every == 0 or it in cfg.practice_updates()):
            elapsed_bc = time.time() - t0
            bc_state["due"] = cfg.screen_due(it, elapsed_bc, bc_state["last_screen"], bc_state["screen_it"])
            do_screen_pass = bool(bc_state["due"])

        fW = exW.submit(wm_round, msg_w)
        f2 = exL2.submit(l2_round, cL2, msg_l2, msg_wm2)
        cL1, p1_out, sL1 = l1_c(consts_L1, cL1, msg_l1, msg_wm1)
        cL2, p2_out, sL2 = f2.result()
        msg_wm1_n, msg_wm2_n, sW = fW.result()

        # Record stats for the batch just trained on (no cross-device JAX additions).
        sim_steps_trained = sa_cur["sim_steps"]
        acc_stats.append((sL1, sL2, sW, sa_cur))

        pis_pk = _assemble_ordered(p1_out, p2_out)
        if it < cfg.iterations - 1 and not stop:
            if do_screen_pass:
                deferred_pi = pis_pk
            else:
                q_pi.put(pis_pk)

        if it < cfg.iterations:
            res = q_msg.get()
            if res is None:
                raise actor_state["error"]
            msg_w, msg_l1, msg_l2 = res
            sa_cur = un_sa(msg_l1)
        msg_wm1, msg_wm2 = msg_wm1_n, msg_wm2_n

        if it % cfg.log_every == 0 or it == cfg.iterations or stop:
            jax.block_until_ready((sL1["pi"], sL2["pi"]))
            now = time.time()
            ips = (it - it_log) / max(now - t_log, 1e-6)
            t_log, it_log = now, it
            sl1_vals = [jax.device_get(x[0]) for x in acc_stats]
            sl2_vals = [jax.device_get(x[1]) for x in acc_stats]
            sw_vals = [jax.device_get(x[2]) for x in acc_stats]
            sa_vals = [jax.device_get(x[3]) for x in acc_stats if x[3] is not None]
            acc_stats = []
            ep_len = 0.0
            term_frac = 0.0
            sim_steps_v = 0.0
            if sa_vals:
                nd = float(sum(float(a["n_done"]) for a in sa_vals))
                ep_len = float(sum(float(a["ep_len_sum"]) for a in sa_vals)) / max(nd, 1.0)
                term_frac = float(sum(float(a["term_sum"]) for a in sa_vals)) / max(nd, 1.0)
                sim_steps_v = float(sa_vals[-1]["sim_steps"])
                n_mismatch += float(sum(float(a["n_mismatch"]) for a in sa_vals))
            comb = combine_host_learner_stats(sl1_vals, sl2_vals)
            row = {
                "iteration": it,
                "wall_min": (now - t0) / 60.0,
                "sim_steps": sim_steps_v,
                "wm": float(np.mean([float(x["wm"]) for x in sw_vals])),
                "wm8": float(np.mean([float(x["wm8"]) for x in sw_vals])),
                **comb,
                "ep_len": ep_len,
                "term_frac": term_frac,
                "it_per_s": ips,
            }
            csv_f.write(",".join(f"{row[cc]:.6g}" if isinstance(row[cc], float) else str(row[cc]) for cc in csv_cols) + "\n")
            csv_f.flush()
            print(
                f"it {it} | {row['wall_min']:.2f} min | wm {row['wm']:.4f} e8 {row['wm8']:.4f} | "
                f"pi {row['pi']:.3f} v {row['v']:.4f} imag_r {row['ir']:.3f} surv {row['surv']:.3f} | "
                f"ep_len {row['ep_len']:.1f} term {row['term_frac']:.2f} | {ips:.2f} it/s | pi_lr {row['pi_lr']:.2e}",
                flush=True,
            )

        if (cfg.ckpt_every > 0 and it % cfg.ckpt_every == 0) or it == cfg.iterations:
            now = time.time()
            avgs_ord = _assemble_ordered(tuple(_avg_member_tree(m) for m in cL1), tuple(_avg_member_tree(m) for m in cL2))
            avg_hosts = [jax.device_get(a) for a in avgs_ord]
            sim_steps_c = float(jax.device_get(sim_steps_trained))
            ckpt_futs.append(ckpt_pool.submit(_write_ckpt, it, now - t0, sim_steps_c, avg_hosts))

        if do_screen_pass and not stop:
            jax.block_until_ready(actor_state["cA"]["it"])
            avgs_ord = _assemble_ordered(tuple(_avg_member_tree(m) for m in cL1), tuple(_avg_member_tree(m) for m in cL2))
            avg_pis = tuple(put(a[0], devA) for a in avgs_ord)
            avg_pib = put(avgs_ord[0][1], devA)
            wm_cur = put(cW[wm_key], devA)
            wm_b_cur = put(un_wm_b(msg_wm1), devA)
            jax.block_until_ready((*avg_pis, avg_pib, wm_cur, wm_b_cur))
            t_s, due = time.time(), bc_state["due"]
            env_a = actor_state["cA"]["env"]
            actor_state["cA"]["env"] = {**env_a, "practice": scr_obj.book(env_a["practice"], (avg_pis, avg_pib, wm_cur, wm_b_cur), due)}
            print(f"[screen] t={t_s - t0:.1f}s it={it} {due} falls={scr_obj.falls} dt={time.time() - t_s:.2f}s", flush=True)
            if it in real_iters:
                t_r = time.time()
                real_sc = scr_obj.real_scores()
                real = scr_obj.real.book((avg_pis, avg_pib), real_sc, played=scr_obj.played)
                env_a = actor_state["cA"]["env"]
                extra_real = jax.device_put(real, devA)
                actor_state["cA"]["env"] = {**env_a, "practice": {**env_a["practice"], **extra_real}}
                print(f"[real] t={t_r - t0:.1f}s it={it} {scr_obj.real.report} dt={time.time() - t_r:.2f}s", flush=True)
                _k_ov = min(5184, len(scr_obj.own))
                _top_h = set(scr_obj.own[np.argsort(-scr_obj.high[scr_obj.own], kind="stable")[:_k_ov]].tolist())
                _top_r = set(scr_obj.own[np.argsort(-scr_obj.rank_high[scr_obj.own], kind="stable")[:_k_ov]].tolist())
                print(
                    f"[real_rank] it={it} mode={scr_obj.rank_mode()} top{_k_ov}_overlap={len(_top_h & _top_r)}/{_k_ov} "
                    f"played={int(scr_obj.real.played.sum())} fell={int(scr_obj.real.fell.sum())} "
                    f"close={int((~scr_obj.real.fell & (scr_obj.real.margin > 0.7)).sum())}",
                    flush=True,
                )
            bc_state["screen_it"] = it
            if due != "watch":
                bc_state["last_screen"] = time.time() - t0
            if deferred_pi is not None:
                q_pi.put(deferred_pi)

    q_pi.put(None)
    thA.join()
    exW.shutdown(wait=True)
    exL2.shutdown(wait=True)
    for fu in ckpt_futs:
        fu.result()
    ckpt_pool.shutdown(wait=True)
    csv_f.close()
    print(f"done: {cfg.iterations} iterations in {(time.time() - t0) / 60:.2f} min", flush=True)
    if cfg.physics == "nabla":
        contact_count.report()
    print(f"collection counts: host schedule != device step_acc in {int(n_mismatch)} iterations", flush=True)
    if os.environ.get("XMIMIC_DUMP_WM") == "1":
        wm_fin = jax.device_get(cW["wm"])
        wm_avg_fin = jax.device_get(cW["wm_avg"]) if "wm_avg" in cW else None
        if screened:
            wm_b_fin = jax.device_get(un_wm_b(msg_wm1))
        else:
            # Warm starts skip tracing. Only take shapes from the actor, which may be ahead.
            spec = {"wm": jax.eval_shape(pack, cW[wm_key]), "wm_b": actor_state["cA"]["wm_b"]}
            wm_b_fin = make_unpack3(spec)(jax.device_get(msg_wm1))["wm_b"]
        wm_path = str(log_dir / "wm_final.npz")
        dump_wm_state(
            wm_path, wm_fin, wm_avg_fin, wm_b_fin,
            {"iteration": int(cfg.iterations), "layout": "AWLL-Ens", "ens_members": int(k), "ens_collect": cfg.ens_collect, "wm_ema": float(cfg.wm_ema), "args": args_meta},
        )
        print(f"[wm_dump] saved {wm_path} (it={cfg.iterations}, has_avg={wm_avg_fin is not None})", flush=True)
