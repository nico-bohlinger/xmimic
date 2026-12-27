"""The 1GPU layout: everything on one GPU, ``log_every`` (50) iterations per compiled XLA program.

Every buffer is donated and nothing returns to the host inside a program; the LR-decay trigger is evaluated on the device.
The host dispatches program k+1 before it logs program k, and checkpoints are written from a background thread, so the
GPU never waits for Python. Compilation happens before the training clock starts.
"""

from __future__ import annotations

import dataclasses
from functools import partial
import os
import pickle
import threading
import time

import jax
import jax.numpy as jnp

from . import contact_count, early, put, trainer_class
from .aot_cache import AOTCache, AOTSpec
from .card_copy import to_card
from .config import Config
from .real_pass import from_average
from .runtime import RunLog, compile_all, freeze_gc, learner_options, patch_cross_node_jax_cache, run_pipelined, write_json
from .screen import Screen
from .startup import QuickStart


def _load_screen_cls(path_hint: str = ""):
    import importlib.util

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_path = os.path.join(root, "tools", "bones_screen.py")
    cands = [path_hint, default_path] if path_hint else [default_path]
    for p in cands:
        if p and os.path.exists(p):
            import sys

            spec = importlib.util.spec_from_file_location("xmimic_bones_screen", p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod.Screen, p
    raise FileNotFoundError(f"bones_screen.py not found (tried {cands})")


def _update_review_pool(screen, xm, cfg, carry, bc_np, elapsed: float, it: int):
    import numpy as np
    from . import bones_curriculum as bc

    t_s = time.time()
    avg_pi, avg_pi_b = carry["avg"]
    wm, wm_b = carry["wm"], carry["wm_b"]
    jax.block_until_ready((avg_pi, wm))
    margin, body_err = screen(avg_pi, avg_pi_b, wm, wm_b)
    pool = bc.build_review_segments(
        bc_np["bin_clip"], bc_np["bin_start"], bc_np["clip_start"], bc_np["clip_end"],
        margin, body_err, lead_frames=cfg.screen_lead_frames, max_pool=cfg.review_pool_cap,
    )
    cap = cfg.review_pool_cap
    n_act = int(pool["count"])
    n_fail_wm = int((np.maximum.reduceat(np.asarray(margin), bc_np["first_bin"]) >= 1.0).sum())
    rf = np.zeros((cap,), np.int32)
    ra = np.full((cap,), 2.0, np.float32)
    rb = np.full((cap,), 1.0, np.float32)
    rf[:n_act] = pool["frames"][:n_act]
    ra[:n_act] = pool["alpha"][:n_act]
    rb[:n_act] = pool["beta"][:n_act]
    env = carry["env"]
    dev = next(iter(env["rev_frames"].devices()))
    env = {
        **env,
        "rev_frames": jax.device_put(rf, dev),
        "rev_alpha": jax.device_put(ra, dev),
        "rev_beta": jax.device_put(rb, dev),
        "rev_active": jax.device_put(np.int32(n_act), dev),
        "rev_share": jax.device_put(np.float32(cfg.review_share), dev),
    }
    dt = time.time() - t_s
    print(f"[screen] t={elapsed:.1f}s it={it} risky={n_act} fails_wm={n_fail_wm} pool={cap} share={cfg.review_share:.2f} dt={dt:.2f}s", flush=True)
    return {**carry, "env": env}


def run(cfg: Config, read=None):
    """``read``: a read of the packed motion store that runs already (compact_io.prefetch)."""
    os.makedirs(cfg.log_dir, exist_ok=True)
    env_rec = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("XM_", "XMIMIC_", "XMK_", "XLA_")) or k == "CUDA_VISIBLE_DEVICES"}
    meta = {**dataclasses.asdict(cfg), "gpus": cfg.gpus, "_env": env_rec}
    write_json(os.path.join(cfg.log_dir, "args.json"), meta)
    t_proc = time.time()
    patch_cross_node_jax_cache()  # include the network and reset initialization JITs
    quick = QuickStart(cfg, read) if QuickStart.possible(cfg, read) else None
    if read is not None:
        jax.devices()
        read.place(to_card)
    xm = trainer_class(cfg)(cfg, compact_read=read, lazy_engine=quick is not None)
    screened = xm.sim.practice is not None and (cfg.practice_screen_enabled or cfg.real_alone)
    key, programs = put.key(cfg.seed), quick.loading() if quick else None
    traced, test, going = programs is None, None, threading.Event()
    if traced:
        going.set()

    def build():  # the tables of the screen take the interpreter lock for 1 s, so they wait for the first iterations to be on their way
        going.wait()
        return Screen(xm)

    built = quick.pool.submit(build) if quick and screened else None
    if quick:  # the state comes out of a program too
        consts, init = xm.consts(xm.motion), quick.init_spec(xm, key)
        vector = quick.test_spec(xm) if traced else None
    else:
        consts, carry = xm.init(key)
        jax.block_until_ready(carry)
    print(f"setup {time.time() - t_proc:.1f} s | motion {xm.motion.num_frames} frames, {xm.motion.num_bins} bins | "
          f"goal {xm.goal_dim} critic_in {xm.critic_in} wm_in {xm.wm_in} | devices {jax.devices()}", flush=True)
    # compile the programs, side by side, before the training clock starts (from the persistent cache: a load)
    t_c = time.time()
    warm, chunks = xm.make_warmup(cfg.warmup_steps), {"chunk": xm.make_chunk(cfg.log_every)}
    late = cfg.late_horizon()
    if late:  # a second training program, for the iterations from late[0] on
        chunks["chunk_late"] = xm.make_chunk(cfg.log_every, late=True)
    options = learner_options(cfg) if cfg.physics == "nabla" else {}  # of the training programs
    aot = AOTCache.from_env(xm, cfg) if not quick else None
    if quick:
        if traced:
            shape = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), jax.eval_shape(init.fn, *init.args))
            chunk, *others = [AOTSpec(name, program, (consts, shape), compile_kwargs=options) for name, program in chunks.items()]
            specs = [chunk, AOTSpec("warm", warm, (consts, shape)), init, vector, *others]
            programs = quick.compile(xm, specs + (built.result().specs((*shape["avg"], shape["wm"], shape["wm_b"]), shape["env"]["practice"]) if built else []))
        def test():  # for the first checkpoint, in its thread
            if threading.current_thread() is not threading.main_thread():
                going.wait()
            return programs["test"](*(vector or quick.test_spec(xm)).args)

        warm, carry = programs["warm"], programs["init"](*init.args)
        chunks = {name: lambda *args, name=name: programs[name](*args) for name in chunks}  # the largest programs: they may load until their first call
        screen = quick.pool.submit(lambda: built.result().ready(programs)) if built else None
    elif aot is not None and cfg.physics == "nabla" and cfg.bones_store:
        # Warm-up restores the scan carry's input structure. init() strips weak types.
        carry_aval = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), carry)
    else:
        carry_aval = jax.eval_shape(warm, consts, carry)[0]
    if aot is not None:
        if cfg.physics == "mjwarp" and cfg.phys_call == "thin":
            # Ensure Warp call_descriptors are registered even on an AOT tier1 hit.
            jax.eval_shape(chunks["chunk"], consts, carry_aval)
        warm, *compiled = aot.compile_specs([
            AOTSpec("warm", warm, (consts, carry), target_devices=[jax.local_devices()[0]]),
            *(AOTSpec(name, program, (consts, carry_aval), compile_kwargs=options, target_devices=[jax.local_devices()[0]]) for name, program in chunks.items()),
        ])
        chunks = dict(zip(chunks, compiled))
    elif not quick:
        lw_warm = warm.lower(consts, carry)
        lw_chunks = [program.lower(consts, carry_aval) for program in chunks.values()]
        warm, *compiled = compile_all(
            [lw_warm.compile, *(partial(lw.compile, **options) for lw in lw_chunks)],
            names=["warm", *chunks],
            weights=[len(lw.as_text()) for lw in (lw_warm, *lw_chunks)],
        )
        chunks = dict(zip(chunks, compiled))
    compile_s = time.time() - t_c
    print(f"aot compile: {compile_s:.1f} s (excluded from the training clock)", flush=True)
    write_json(os.path.join(cfg.log_dir, "compile.json"), {"compile_s": compile_s})

    log = None
    if cfg.clock_prime >= 1:  # the run log's set-up work before the clock (it needs only the shape of the averaged policy)
        t_p = time.time()
        log = RunLog(xm, cfg, t_p, carry["avg"], meta, test=test)
        if cfg.clock_prime >= 2:  # first-call work of all programs on a scratch copy of the state (the real state and its
            # random keys are not touched): kernel loads, the first graph capture, first allocations
            scratch = jax.tree.map(jnp.copy, carry)
            scratch, _ = warm(consts, scratch)
            for chunk in chunks.values():
                scratch, st_p, avg_p = chunk(consts, scratch)
                jax.block_until_ready((st_p, avg_p))
            del scratch, st_p, avg_p
        print(f"clock prime {cfg.clock_prime}: {time.time() - t_p:.1f} s (excluded from the training clock)", flush=True)
        write_json(os.path.join(cfg.log_dir, "prime.json"), {"prime_s": time.time() - t_p, "clock_prime": cfg.clock_prime})
    early.record()
    freeze_gc(collect=traced)
    t0 = time.time()  # the training clock
    carry, _ = warm(consts, carry)
    jax.block_until_ready(carry)
    print(f"warm-up: {cfg.warmup_steps} collection steps {time.time() - t0:.1f} s", flush=True)
    if log is None:
        log = RunLog(xm, cfg, t0, carry["avg"], meta, test=test)
    else:
        log.t0, log.t_log = t0, time.time()
    state = {"carry": carry, "it": 0, "t1": False, "last_screen": -1e9, "screen": None, "screen_it": -1}
    if path := os.environ.get("XMIMIC_STATE_FROM"):  # an ending: go on from the end of another run (XMIMIC_STATE_TO)
        with open(path, "rb") as f:
            state["it"], host = pickle.load(f)
        same = jax.tree.map(lambda a, b: a.shape == b.shape and a.dtype == b.dtype, host, carry)
        assert all(jax.tree.leaves(same)), "the state of another configuration"
        state["carry"] = jax.device_put(host)
        print(f"[state] goes on at it={state['it']} from {path}", flush=True)
    if not quick:
        screen = Screen.in_background(xm, (*carry["avg"], carry["wm"], carry["wm_b"]), carry["env"]["practice"]) if screened else None
    del carry
    bc_np = None
    if cfg.bones_curriculum == 1:
        import numpy as np

        bclip = np.asarray(xm.motion.bin_clip)
        bc_np = {
            "bin_clip": bclip,
            "bin_start": np.asarray(xm.motion.bin_start),
            "clip_start": np.asarray(xm.motion.clip_start),
            "clip_end": np.asarray(xm.motion.clip_end),
            "first_bin": np.flatnonzero(np.diff(bclip, prepend=-1)),
        }

    def dispatch():
        if cfg.bones_curriculum == 1:
            elapsed = time.time() - t0
            ret = float(getattr(log, "last_sim_r", float("nan")))
            if not state["t1"]:
                if elapsed >= cfg.review_min_sec and ((ret == ret and ret >= cfg.review_start_ret) or elapsed >= cfg.review_start_sec):
                    state["t1"] = True
                    print(f"[curriculum] t1 triggered at t={elapsed:.1f}s it={state['it']} sim_r={ret:.3f}", flush=True)
            if state["t1"] and (elapsed - state["last_screen"]) >= cfg.screen_every_sec:
                if state["screen"] is None:
                    ScreenCls, sp = _load_screen_cls(cfg.wm_screen_path)
                    print(f"[curriculum] loading Screen from {sp}", flush=True)
                    scr = ScreenCls(xm.motion, xm.mdp, xm.layout, cfg, (xm.ref[1], xm.ref[2]), width=32768)
                    scr.ref = xm.ref  # preserve action_prior_rho tuple
                    state["screen"] = scr
                state["carry"] = _update_review_pool(state["screen"], xm, cfg, state["carry"], bc_np, elapsed, state["it"])
                state["last_screen"] = time.time() - t0
        if screen is not None and (due := cfg.screen_due(state["it"], time.time() - t0, state["last_screen"], state["screen_it"])):
            t_s, c, scr = time.time(), state["carry"], screen.result()
            practice = scr.book(c["env"]["practice"], (*c["avg"], c.get("wm_avg", c["wm"]), c["wm_b"]), due)
            state["carry"] = {**c, "env": {**c["env"], "practice": practice}}
            state["screen_it"] = state["it"]
            if due != "watch":
                state["last_screen"] = time.time() - t0
            print(f"[screen] t={t_s - t0:.1f}s it={state['it']} {due} falls={scr.falls} dt={time.time() - t_s:.2f}s", flush=True)
        if state["it"] in cfg.real_passes():  # after a screen at the same iteration, with its scores
            t_s, c, scr = time.time(), state["carry"], screen.result()
            real = scr.real.book(c["avg"], scr.real.scores(xm.sim.practice, cfg.practice_real_rare), scr.played) if cfg.real_alone else scr.real.book(c["avg"], scr.high[scr.played])
            state["carry"] = {**c, "env": {**c["env"], "practice": {**c["env"]["practice"], **real}}}
            if cfg.practice_real_from_avg:
                state["carry"] = from_average(state["carry"])
            if cfg.pi_hold:
                state["carry"]["hold"] = scr.real.hold(c["avg"])
            print(f"[real] t={t_s - t0:.1f}s it={state['it']} {scr.real.report} dt={time.time() - t_s:.2f}s", flush=True)
        if state["it"] == cfg.real_second()[0]:  # the list changes, the policy goes on as it is
            t_s, c, scr = time.time(), state["carry"], screen.result()
            state["carry"] = {**c, "env": {**c["env"], "practice": {**c["env"]["practice"], **scr.real.second(c["avg"])}}}
            print(f"[real] t={t_s - t0:.1f}s it={state['it']} second look {scr.real.report} dt={time.time() - t_s:.2f}s", flush=True)
        if late and state["it"] == late[0]:
            print(f"[horizon] t={time.time() - t0:.1f}s it={state['it']} from here on {late[1]} imagined steps, {late[2]} rollouts", flush=True)
        chunk = chunks["chunk_late" if late and state["it"] >= late[0] else "chunk"]
        going.set()  # the first call may still wait for its program, and then prepares itself on the card
        state["carry"], st, avg_flat = chunk(consts, state["carry"])
        state["it"] += cfg.log_every
        return state["it"], st, avg_flat

    it = run_pipelined(dispatch, log, cfg.iterations, cfg.max_minutes)
    print(f"done: {it} iterations in {(time.time() - t0) / 60:.2f} min", flush=True)
    if path := os.environ.get("XMIMIC_STATE_TO"):
        with open(path, "wb") as f:
            pickle.dump((state["it"], jax.device_get(state["carry"])), f, protocol=5)
        print(f"[state] it={state['it']} written to {path}", flush=True)
    if cfg.practice_real_at and screen is not None:  # after the clock: the last checkpoint is on the disk
        screen.result().real.save(cfg.log_dir, (*cfg.real_passes(), cfg.real_second()[0]), state["carry"]["env"]["practice"])
    contact_count.report()
    if quick:
        quick.plan()
