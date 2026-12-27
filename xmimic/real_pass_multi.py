"""Passes of chosen clips through the real simulator during a run (--practice_real_at): which of them does the present policy lose?

The clips play from their first frame with the averaged policy, without noise and without randomization, one world per clip. The pass
has the engine and the number of worlds of the training, but its own states, so the worlds of the training stay as they are. The
training step cannot take this over: noise, randomized resets, the replay buffer and the practice rule are compiled into it.
Its contacts are those of the training: without --full_sc 1 the robot does not touch itself, and falls by self-contact stay unseen."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import os

import jax
import jax.numpy as jnp
import numpy as np

from . import nets
from .algorithm import pi_apply_ens
from .aot_cache import AOTSpec
from .mdp import TERM_HEIGHT, TERM_TILT
from .rot import mat_to_quat, mm3, mv3, tr3, yaw_mat
from .sim import LeanData, _set_cols

CLOSE = 0.9  # a margin that puts a clip at the head of the next pass


def moment_clip_stops(kinds, clip_start, clip_end, played=None, max_steps: int = 1000, tail: int = 30):
    """Return (clips, stops) for all non-twin clips containing any ``kinds > 0`` frame.

    Each clip runs for ``min(clip_len, last_moment_rel + tail, max_steps)`` control steps.
    """
    k = np.asarray(kinds, np.uint8)
    cs = np.asarray(clip_start, np.int64)
    ce = np.asarray(clip_end, np.int64)
    n = len(cs)
    if k.ndim != 1 or n == 0 or len(ce) != n or max_steps <= 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    rep = np.arange(n, dtype=np.int32) if played is None else np.asarray(played, np.int32)
    nz = np.flatnonzero(k > 0)
    if len(nz) == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    order = np.argsort(cs, kind="stable")
    cs_s = cs[order]
    pos = np.clip(np.searchsorted(cs_s, nz, side="right") - 1, 0, n - 1)
    cid = order[pos]
    valid = (nz >= cs[cid]) & (nz <= ce[cid])
    if not valid.any():
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    nz, cid = nz[valid], cid[valid]
    last_m = np.full(n, -1, np.int64)
    np.maximum.at(last_m, rep[cid], nz - cs[cid])
    own = (rep == np.arange(n)) & (last_m >= 0) & (ce > cs)
    clips = np.flatnonzero(own).astype(np.int32)
    if len(clips) == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    stops = np.minimum(np.minimum(ce[clips] - cs[clips], last_m[clips] + int(tail)), int(max_steps)).astype(np.int32)
    stops = np.maximum(stops, 1)
    return clips, stops


def _moment_stops_from_compact(moments_rows, clip_start, clip_end, played=None, max_steps: int = 1000, tail: int = 30):
    """Fallback using ``compact/moments.npy`` rows ``[kind, clip_id, first_rel, last_rel]``."""
    rows = np.asarray(moments_rows, np.int64)
    cs = np.asarray(clip_start, np.int64)
    ce = np.asarray(clip_end, np.int64)
    n = len(cs)
    if rows.ndim != 2 or rows.shape[1] < 4 or n == 0 or max_steps <= 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    rep = np.arange(n, dtype=np.int32) if played is None else np.asarray(played, np.int32)
    cid, last_rel = rows[:, 1], rows[:, 3]
    valid = (rows[:, 0] > 0) & (rows[:, 0] <= 6) & (cid >= 0) & (cid < n) & (last_rel >= 0)
    if not valid.any():
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    cid, last_rel = cid[valid], last_rel[valid]
    last_m = np.full(n, -1, np.int64)
    np.maximum.at(last_m, rep[cid], last_rel)
    own = (rep == np.arange(n)) & (last_m >= 0) & (ce > cs)
    clips = np.flatnonzero(own).astype(np.int32)
    if len(clips) == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    stops = np.minimum(np.minimum(ce[clips] - cs[clips], last_m[clips] + int(tail)), int(max_steps)).astype(np.int32)
    stops = np.maximum(stops, 1)
    return clips, stops


def plan_chunks(clips, stops, width: int, n_devices: int):
    """Sort clips by stop length descending, pack into chunks of size ``<= width``, and greedy-assign longest-first to ``n_devices``."""
    clips = np.asarray(clips, np.int32)
    stops = np.asarray(stops, np.int32)
    if width <= 0 or n_devices <= 0:
        raise ValueError("width and n_devices must be positive")
    per_dev: list[list[tuple[np.ndarray, int]]] = [[] for _ in range(n_devices)]
    if len(clips) == 0:
        return per_dev
    order = np.argsort(-stops, kind="stable")
    clips_s, stops_s = clips[order], stops[order]
    chunks = []
    for i in range(0, len(clips_s), width):
        c_part = clips_s[i : i + width]
        s_cap = int(stops_s[i : i + width].max())
        chunks.append((c_part, s_cap))
    loads = [0] * n_devices
    for c_part, s_cap in chunks:
        j = int(np.argmin(loads))
        per_dev[j].append((c_part, s_cap))
        loads[j] += s_cap
    return per_dev


class RealPass:
    NAME = "real_pass"

    def __init__(self, xm, motion, start_q, library=None):
        """``start_q``: joint angles of the first frame of every clip, touching legs apart (screen.Screen)."""
        self.xm, self.motion, self.start_q = xm, motion, start_q
        # The pass has one world per candidate. Training may use many more.
        self.N = min(xm.cfg.num_envs, getattr(xm.cfg, "practice_real_clips", xm.cfg.num_envs))
        self.device = getattr(start_q, "device", None)
        use_multi = bool(getattr(xm.cfg, "practice_real_multi_gpu", 0)) and library is not None and len(library) > 1
        if use_multi:
            self.devices = list(library.keys())
            self.library = {d: library[d] for d in self.devices}
            if self.device is None:
                self.device = self.devices[0]
        else:
            self.devices = [self.device]
            self.library = {self.device: (motion, start_q)}
        self.xi = np.zeros(xm.layout.dim, np.float32)
        self.xi[xm.layout.friction] = 1.0  # the evaluator's friction, no offsets
        self.program = self._play = jax.jit(self._run)
        self.programs = {d: self._play for d in self.devices}
        n = len(motion.clip_start) if motion is not None else 0
        self.fell, self.margin = np.zeros(n, bool), np.zeros(n, np.float32)  # of every clip in all passes so far
        self.played = np.zeros(n, bool)
        self.when = np.zeros(n, np.int32)  # the control step of its last fall, or of its largest margin
        self.body_error = np.zeros(n, np.float32)
        self.body_step = np.zeros(n, np.int32)
        self._body_last = None
        self._arm_speed = None
        if int(getattr(xm.cfg, "practice_real_arms", 0)):
            self._arm_speed_table()
        self.report = ""

    def spec(self, policy, device):
        """The program for the compiler (``policy``: the networks and their normalizers, arrays or shapes)."""
        shape = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=jax.sharding.SingleDeviceSharding(device))  # noqa: E731
        whole = (*policy, np.zeros(self.N, np.int32), np.zeros((), np.int32))
        return AOTSpec(self.NAME, self._play, (self.motion, self.start_q, *jax.tree.map(shape, whole)), target_devices=[device])

    def specs(self, policy, device):
        """One program spec (``real_pass``) in single-GPU mode, or one per device (``real_pass{i}``) when multi-GPU is enabled."""
        if len(self.devices) == 1:
            return [self.spec(policy, device)]
        out = []
        whole = (*policy, np.zeros(self.N, np.int32), np.zeros((), np.int32))
        for i, d in enumerate(self.devices):
            shape_d = lambda x, d=d: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=jax.sharding.SingleDeviceSharding(d))  # noqa: E731
            out.append(AOTSpec(f"{self.NAME}{i}", self._play, (*self.library[d], *jax.tree.map(shape_d, whole)), target_devices=[d]))
        return out

    def ready(self, programs):
        """Attach compiled programs returned by ``specs``."""
        if len(self.devices) == 1:
            self.program = programs[self.NAME]
            self.programs = {self.devices[0]: self.program}
        else:
            self.programs = {d: programs[f"{self.NAME}{i}"] for i, d in enumerate(self.devices)}
            self.program = self.programs[self.device] if self.device in self.programs else next(iter(self.programs.values()))
        return self

    def _simulator(self):
        """The training simulator with the settings of an evaluation. Made while the program is traced: the engine exists by then."""
        self.xm.sim.engine()
        sim = copy.copy(self.xm.sim)
        sim.eval_mode, sim.practice, sim.delay_max_substeps, sim.dr_pd, sim.train_friction = True, None, 0, 0.0, -1.0
        sim.N = self.N
        sim.substep_act = False
        return sim

    def _start(self, sim, motion, start_q, clip, frame):
        """Simulator states exactly on the first frame of the clips."""
        N, m = self.N, sim.m
        p, R, v, w, _, qd = motion.ref_state(frame)
        q = start_q[clip]
        qpos = _set_cols(jnp.broadcast_to(jnp.asarray(m.qpos0, jnp.float32), (N, m.nq)),
                         [(slice(sim.fq, sim.fq + 3), p), (slice(sim.fq + 3, sim.fq + 7), mat_to_quat(R)), (sim.qadr, q)])  # fmt: skip
        qvel = _set_cols(jnp.zeros((N, m.nv), jnp.float32), [(slice(sim.fd, sim.fd + 3), v), (slice(sim.fd + 3, sim.fd + 6), mv3(tr3(R), w)), (sim.dadr, qd)])
        ctrl = _set_cols(jnp.zeros((N, m.nu), jnp.float32), [(sim.act, q)])
        return LeanData(qpos, qvel, jnp.zeros((N, m.nv), jnp.float32), ctrl, jnp.zeros(N, jnp.float32))

    @staticmethod
    def _margin(motion, S, f):
        """How close the root is to the limits of a fall, in height or in tilt."""
        p, R = motion.ref_root(f)
        return jnp.maximum(jnp.abs(p[:, 2] - S[0][:, 2]) / TERM_HEIGHT, jnp.abs(R[:, 2, 2] - S[1][:, 2, 2]) / TERM_TILT)

    def _run(self, motion, start_q, pi, pi_b, clip, steps):
        """(fell, largest margin, control step of that margin or of the fall, control steps of the pass) for one clip per world. -1: an empty
        world. Margin 1: the limit of a fall."""
        sim, mdp, cfg = self._simulator(), self.xm.mdp, self.xm.cfg
        c = jnp.maximum(clip, 0)
        first, last = motion.clip_start[c], motion.clip_end[c]
        xi = jnp.broadcast_to(self.xi, (self.N, len(self.xi)))
        data, a0 = self._start(sim, motion, start_q, c, first), jnp.zeros((self.N, sim.J))
        o = mdp.obs(motion, sim.state(data), a0, xi, first)

        use_body = bool(getattr(cfg, "practice_real_body", 0))
        body_after = max(int(getattr(cfg, "practice_real_min_step", 0)), 32)

        def step(s):
            t, data, hist, f, live, fell, peak, when, *body = s
            a = jnp.clip(pi_apply_ens(pi, pi_b, hist, motion.goal(f, cfg.goal_frames), self.xm.ref, mode="mean"), -20, 20)
            data = sim.physics_nabla(data, sim.default_q + sim.alpha * a, xi)
            S, f = sim.state(data), jnp.minimum(f + 1, last)
            down = live & (mdp.termination(motion, S, f) | ~jnp.isfinite(S[0]).all(-1))
            margin = self._margin(motion, S, f)
            when = jnp.where(down | (live & (margin > peak)), t + 1, when)
            peak = jnp.where(live, jnp.maximum(peak, margin), peak)
            if use_body:
                b_err, b_at = body
                mse = body_mse(mdp, motion, S, f)
                take = live & ((t + 1) > body_after) & (mse > b_err)
                body = (jnp.where(take, mse, b_err), jnp.where(take, t + 1, b_at))
            hist = jnp.concatenate((hist[:, 1:], mdp.obs(motion, S, a, xi, f)[:, None]), 1)
            return t + 1, data, hist, f, live & ~down & (f < last), fell | down, peak, when, *body

        hist = jnp.broadcast_to(o[:, None], (self.N, cfg.hist, o.shape[-1]))
        body0 = (jnp.zeros(self.N), jnp.zeros(self.N, jnp.int32)) if use_body else ()
        begin = (jnp.int32(0), data, hist, first, (clip >= 0) & (first < last), jnp.zeros(self.N, bool), jnp.zeros(self.N), jnp.zeros(self.N, jnp.int32), *body0)
        out = jax.lax.while_loop(lambda s: (s[0] < steps) & s[4].any(), step, begin)
        if use_body:
            return out[5], out[6], out[7], out[0], out[8], out[9]
        return out[5], out[6], out[7], out[0]

    def _arm_speed_table(self):
        if self._arm_speed is None:
            store_dir = getattr(self.xm.cfg, "bones_store", "") or ""
            from .arm_cache import read_table

            self._arm_speed = read_table(store_dir, self.motion)
            if self._arm_speed is None:
                self._arm_speed = arm_speed_table(self.motion, store_dir)
        return self._arm_speed

    def __call__(self, policy, clips, steps: int):
        """Which of the clips fell, their largest margins, the control steps of those, and the length of the pass. ``policy``: (networks, normalizers)."""
        assert len(clips) <= self.N, "one world per clip"
        table = np.pad(np.asarray(clips, np.int32), (0, self.N - len(clips)), constant_values=-1)
        dev = getattr(self.start_q, "device", None)
        if dev is not None:
            policy = jax.device_put(policy, dev)
            table_j, steps_j = jax.device_put((jnp.asarray(table), jnp.int32(steps)), dev)
        else:
            table_j, steps_j = jnp.asarray(table), jnp.int32(steps)
        fell, peak, when, t, *body = jax.device_get(self.program(self.motion, self.start_q, *policy, table_j, steps_j))
        n = len(clips)
        if body:
            berr = np.sqrt(np.maximum(np.nan_to_num(np.asarray(body[0][:n], np.float32), nan=0.0), 0.0))
            bat = np.asarray(body[1][:n], np.int32)
            self._body_last = (berr, bat)
        else:
            self._body_last = None
        return fell[:n], np.nan_to_num(peak[:n], nan=1.0), when[:n], int(t)

    def _run_on_device(self, dev, policy, chunks):
        prog = self.programs[dev]
        lib_d = self.library[dev]
        pol_d = jax.device_put(policy, dev) if dev is not None else policy
        out = []
        max_t = 0
        for c_part, steps in chunks:
            table = np.pad(c_part, (0, self.N - len(c_part)), constant_values=-1)
            if dev is not None:
                table_j, steps_j = jax.device_put((jnp.asarray(table), jnp.int32(steps)), dev)
            else:
                table_j, steps_j = jnp.asarray(table), jnp.int32(steps)
            fell, peak, when, t, *body = jax.device_get(prog(*lib_d, *pol_d, table_j, steps_j))
            n = len(c_part)
            if body:
                berr = np.sqrt(np.maximum(np.nan_to_num(np.asarray(body[0][:n], np.float32), nan=0.0), 0.0))
                bat = np.asarray(body[1][:n], np.int32)
                out.append((c_part, np.asarray(fell[:n], bool), np.nan_to_num(np.asarray(peak[:n], np.float32), nan=1.0), np.asarray(when[:n], np.int32), berr, bat))
            else:
                out.append((c_part, np.asarray(fell[:n], bool), np.nan_to_num(np.asarray(peak[:n], np.float32), nan=1.0), np.asarray(when[:n], np.int32)))
            max_t = max(max_t, int(t))
        return out, max_t

    def run_chunked(self, policy, clips, stops):
        """Play arbitrarily many clips sorted by stop length across ``self.devices`` concurrently."""
        per_dev = plan_chunks(clips, stops, self.N, len(self.devices))
        active = [(d, ch) for d, ch in zip(self.devices, per_dev) if ch]
        total_chunks = sum(len(ch) for _, ch in active)
        if not active:
            self._body_last = None
            empty = np.zeros(0, np.int32)
            return empty, np.zeros(0, bool), np.zeros(0, np.float32), empty, 0, 0, 0
        if len(active) == 1:
            dev, ch = active[0]
            res, max_t = self._run_on_device(dev, policy, ch)
            results = [(res, max_t)]
        else:
            with ThreadPoolExecutor(len(active)) as pool:
                futs = [pool.submit(self._run_on_device, dev, policy, ch) for dev, ch in active]
                results = [f.result() for f in futs]
        c_list, f_list, p_list, w_list, be_list, bs_list = [], [], [], [], [], []
        max_steps = 0
        for res, mt in results:
            max_steps = max(max_steps, mt)
            for item in res:
                c_part, f_part, p_part, w_part, *b_part = item
                c_list.append(c_part)
                f_list.append(f_part)
                p_list.append(p_part)
                w_list.append(w_part)
                if b_part:
                    be_list.append(b_part[0])
                    bs_list.append(b_part[1])
        self._body_last = (np.concatenate(be_list), np.concatenate(bs_list)) if be_list else None
        return np.concatenate(c_list), np.concatenate(f_list), np.concatenate(p_list), np.concatenate(w_list), max_steps, total_chunks, len(active)

    def _moment_stops(self, played, max_steps: int, tail: int = 30):
        cfg = self.xm.cfg
        cs = np.asarray(self.motion.clip_start, np.int64)
        ce = np.asarray(self.motion.clip_end, np.int64)
        n = len(cs)
        rep = np.arange(n, dtype=np.int32) if played is None else np.asarray(played, np.int32)
        # Fast path: reuse precomputed practice.moment_anchor/moment_start (~2-3.5 ms vs ~265 ms raw scan)
        mw_raw = getattr(cfg, "practice_moment_weights", "")
        all_pos = False
        if isinstance(mw_raw, str) and mw_raw.strip():
            try:
                all_pos = all(float(v.strip()) > 0.0 for v in mw_raw.split(","))
            except ValueError:
                all_pos = False
        practice = getattr(getattr(self.xm, "sim", None), "practice", None)
        ma_attr = getattr(practice, "moment_anchor", None)
        ms_attr = getattr(practice, "moment_start", None)
        if all_pos and n > 0 and (n <= 1 or bool((cs[1:] > cs[:-1]).all())) and ma_attr is not None and ms_attr is not None:
            ma = np.asarray(ma_attr, np.int64)
            ms = np.asarray(ms_attr, np.int64)
            if len(ma) == len(ms) > 0:
                cid = np.searchsorted(cs, ms)
                if bool((cid < n).all()) and bool((cs[cid] == ms).all()):
                    last_m = np.full(n, -1, np.int64)
                    np.maximum.at(last_m, rep[cid], ma - ms)
                    own = (rep == np.arange(n)) & (last_m >= 0) & (ce > cs)
                    clips = np.flatnonzero(own).astype(np.int32)
                    if len(clips) == 0:
                        return np.zeros(0, np.int32), np.zeros(0, np.int32)
                    stops = np.minimum(np.minimum(ce[clips] - cs[clips], last_m[clips] + int(tail)), int(max_steps)).astype(np.int32)
                    return clips, np.maximum(stops, 1)
        mp = getattr(cfg, "practice_moment_path", "") or ""
        if mp and os.path.isfile(mp):
            return moment_clip_stops(np.load(mp), cs, ce, played=played, max_steps=max_steps, tail=tail)
        bs = getattr(cfg, "bones_store", "") or ""
        cp = os.path.join(bs, "compact", "moments.npy") if bs else ""
        if cp and os.path.isfile(cp):
            return _moment_stops_from_compact(np.load(cp), cs, ce, played=played, max_steps=max_steps, tail=tail)
        raise FileNotFoundError(f"practice_real_mode needs moment marks (--practice_moment_path={mp!r} or {cp!r})")

    def book(self, policy, scores, played=None):
        """Plays a pass and returns the part of the practice state with the clips of all passes so far: a clip that fell once stays in the
        list. The clips that fell or came close before play first, then those with the highest ``scores``, one per clip of the library."""
        cfg = self.xm.cfg
        mode = (getattr(cfg, "practice_real_mode", "") or "").strip().lower()
        known = self.fell | (self.margin > CLOSE)
        before = int(self.fell.sum())
        n_total = len(known)
        if mode == "":
            clips = np.lexsort((-scores, ~known))[: cfg.practice_real_clips]
            fell, margin, when, steps = self(policy, clips, cfg.practice_real_steps)
            extra_report = ""
        elif mode == "distinct":
            rep = np.arange(n_total, dtype=np.int32) if played is None else np.asarray(played, np.int32)
            twin = rep != np.arange(n_total)
            dedup_scores = np.asarray(scores, np.float64).copy()
            if played is not None:
                np.maximum.at(dedup_scores, rep, dedup_scores.copy())
            n_pick = min(self.N * len(self.devices), int((~twin).sum()))
            clips = np.lexsort((-dedup_scores, ~known, twin))[:n_pick]
            if len(self.devices) == 1:
                fell, margin, when, steps = self(policy, clips, cfg.practice_real_steps)
                extra_report = f" mode={mode}"
            else:
                cs = np.asarray(self.motion.clip_start)
                ce = np.asarray(self.motion.clip_end)
                lens = np.maximum(ce - cs, 1).astype(np.int32)
                stops = np.minimum(lens[clips], int(cfg.practice_real_steps)).astype(np.int32)
                clips, fell, margin, when, steps, n_chunks, n_gpus = self.run_chunked(policy, clips, stops)
                extra_report = f" mode={mode} chunks={n_chunks} gpus={n_gpus}"
        elif mode in ("moments", "moments+wm"):
            rep = np.arange(n_total, dtype=np.int32) if played is None else np.asarray(played, np.int32)
            twin = rep != np.arange(n_total)
            cs = np.asarray(self.motion.clip_start)
            ce = np.asarray(self.motion.clip_end)
            lens = np.maximum(ce - cs, 1).astype(np.int32)
            m_clips, m_stops = self._moment_stops(rep, cfg.practice_real_steps, tail=30)
            stop_map = {int(c): int(s) for c, s in zip(m_clips, m_stops)}
            for c in np.flatnonzero(known & ~twin):
                ci = int(c)
                stop_map.setdefault(ci, int(min(lens[ci], cfg.practice_real_steps)))
            if mode == "moments+wm":
                base_n = len(stop_map)
                n_chunks = max(1, -(-base_n // self.N))
                spare = n_chunks * self.N - base_n
                if spare > 0:
                    dedup_scores = np.asarray(scores, np.float64).copy()
                    if played is not None:
                        np.maximum.at(dedup_scores, rep, dedup_scores.copy())
                    taken = np.zeros(n_total, bool)
                    if stop_map:
                        taken[list(stop_map.keys())] = True
                    cand = np.flatnonzero(~taken & ~twin)
                    if len(cand):
                        order = cand[np.argsort(-dedup_scores[cand], kind="stable")[:spare]]
                        for c in order:
                            ci = int(c)
                            stop_map[ci] = int(min(lens[ci], cfg.practice_real_steps))
            sel_clips = np.asarray(sorted(stop_map.keys()), np.int32)
            sel_stops = np.asarray([stop_map[int(c)] for c in sel_clips], np.int32)
            clips, fell, margin, when, steps, n_chunks, n_gpus = self.run_chunked(policy, sel_clips, sel_stops)
            extra_report = f" mode={mode} chunks={n_chunks} gpus={n_gpus}"
        else:
            raise ValueError(f"unknown practice_real_mode={mode!r}")

        if len(clips):
            self.played[clips] = True
            newer = fell | (~self.fell[clips] & (margin > self.margin[clips]))
            self.when[clips] = np.where(newer, when, self.when[clips])
            repeated = int((fell & self.fell[clips]).sum())
            self.fell[clips] |= fell
            self.margin[clips] = np.maximum(self.margin[clips], margin)
            if self._body_last is not None:
                berr, bat = self._body_last
                b_new = berr > self.body_error[clips]
                self.body_error[clips] = np.where(b_new, berr, self.body_error[clips])
                self.body_step[clips] = np.where(b_new, bat, self.body_step[clips])
            n_fell_now = int(fell.sum())
        else:
            repeated = n_fell_now = 0
        when_out = self.when
        if getattr(cfg, "practice_real_top", 0):
            group = np.asarray(self.xm.sim.practice.twin) if getattr(cfg, "practice_real_dedup", 0) else None
            close_mode = getattr(cfg, "practice_real_close_mode", "even")
            top_mode = "even" if close_mode == "margin" else close_mode
            weight = top_weights(self.fell, self.margin, cfg.practice_real_top, when=self.when, min_step=getattr(cfg, "practice_real_min_step", 0), group=group, close_mode=top_mode)
            top_mask = (weight > 0) & ~self.fell
            n_body = int(getattr(cfg, "practice_real_body", 0))
            body_mask = np.zeros(len(weight), bool)
            if n_body:
                after = max(int(getattr(cfg, "practice_real_min_step", 0)), 32)
                prev_nz = weight > 0
                weight, when_out = include_real_body(weight, self.fell, self.when, np.asarray(self.xm.sim.practice.twin), self.body_error, self.body_step, after, n_body)
                body_mask = (weight > 0) & ~prev_nz
            n_arms = int(getattr(cfg, "practice_real_arms", 0))
            arms_mask = np.zeros(len(weight), bool)
            if n_arms:
                arm_spd, arm_ctr = self._arm_speed_table()
                clip_len = (np.asarray(self.motion.clip_end) - np.asarray(self.motion.clip_start) + 1).astype(np.int32)
                prev_nz = weight > 0
                weight, when_out = include_real_arms(weight, self.fell, when_out, np.asarray(self.xm.sim.practice.twin), arm_spd, arm_ctr, clip_len, n_arms)
                arms_mask = (weight > 0) & ~prev_nz
            if close_mode == "margin":
                weight = smooth_fail_top_weights(weight, self.fell, self.margin, top_mask, body_mask, arms_mask)
        else:
            weight = weights(self.fell, self.margin, cfg.practice_real_near)
        self.report = f"clips={len(clips)} falls={n_fell_now} (again: {repeated} of {before}) listed={int((weight > 0).sum())} steps={steps}{extra_report}"
        share_out = float(cfg.practice_real_share)
        cap = float(getattr(cfg, "practice_real_cap", 0.0))
        if cap > 0.0:
            w_sum = float(weight.sum())
            if w_sum > 0.0:
                probs = np.minimum(share_out * (weight / w_sum), cap)
                share_out = float(probs.sum())
                weight = probs
        return self.xm.sim.practice.fell_for_real(np.arange(len(weight)), weight, share_out, when_out, cfg.real_lead())


def smooth_fail_top_weights(ref_weight, fell, margin, top_mask, body_mask, arms_mask):
    """Remove the cliff between fallen and top-K close clips while preserving total mass and body/arms mass."""
    w = np.asarray(ref_weight, np.float64).copy()
    fell = np.asarray(fell, bool)
    margin = np.asarray(margin, np.float64)
    top_idx = np.flatnonzero(np.asarray(top_mask, bool) & ~fell)
    fell_idx = np.flatnonzero(fell)
    if len(top_idx) == 0:
        return w
    if len(fell_idx) == 0:
        top_mass = float(w[top_idx].sum())
        raw_c = np.maximum(margin[top_idx], 1e-6)
        w[top_idx] = top_mass * (raw_c / raw_c.sum())
        return w
    keep_mask = np.asarray(body_mask, bool) | np.asarray(arms_mask, bool)
    ft_mass = float(w.sum() - w[keep_mask].sum())
    raw_c = np.clip(margin[top_idx], 1e-6, 1.0)
    denom = float(len(fell_idx)) + float(raw_c.sum())
    scale = ft_mass / max(denom, 1e-12)
    w[fell_idx] = scale * 1.0
    w[top_idx] = scale * raw_c
    return w


def top_weights(fell, margin, count: int, when=None, min_step: int = 0, group=None, close_mode: str = "even"):
    """Split real practice 2:1 between failures and the closest passes, evenly within each group.

    A single nonempty group gets the whole share. Reserve space for every failure first.
    A clip that never played has no positive margin.
    """
    from .practice_multi import REAL

    fell = np.asarray(fell, bool)
    margin = np.asarray(margin)
    weight = fell.astype(np.float64)
    failures = int(fell.sum())
    slots = min(count, REAL - failures)
    if slots > 0:
        mask = ~fell & (margin > 0) & np.isfinite(margin)
        if min_step > 0 and when is not None:
            mask &= np.asarray(when) > int(min_step)
        passing = np.flatnonzero(mask)
        ordered = passing[np.argsort(-margin[passing], kind="stable")]
        if group is None:
            chosen = ordered[:slots]
        else:
            g = np.asarray(group)
            seen = {int(g[c]) for c in np.flatnonzero(fell)}
            picked = []
            for c in ordered:
                key = int(g[c])
                if key in seen:
                    continue
                seen.add(key)
                picked.append(c)
                if len(picked) >= slots:
                    break
            chosen = np.asarray(picked, np.int64)
        if len(chosen):
            close_pool = failures / 2.0 if failures else float(len(chosen))
            if close_mode == "even":
                weight[chosen] = close_pool / len(chosen)
            elif close_mode == "prop":
                raw = np.maximum(np.asarray(margin[chosen], np.float64), 1e-6)
                weight[chosen] = close_pool * (raw / raw.sum())
            elif close_mode == "prop2":
                raw = np.maximum(np.asarray(margin[chosen], np.float64), 1e-6) ** 2
                weight[chosen] = close_pool * (raw / raw.sum())
            else:
                raise ValueError(f"unknown close_mode: {close_mode!r}")
    return weight


def weights(fell, margin, near: float):
    """1 for a fall, for other clips 0 at the margin ``near`` and growing in proportion to 1 at the limit. ``near`` = 1: falls only."""
    return np.where(fell, 1.0, np.clip((margin - near) / max(1.0 - near, 1e-9), 0.0, 1.0) * (near < 1.0))


def body_mse(mdp, motion, state, f):
    """Mean squared distance of tracked bodies after aligning heading and horizontal position."""
    if not getattr(motion, "is_compact", False):
        positions = mdp.kin.forward(*state)[0]
        target = mdp._anchored_ref(motion, state[0], state[1], f)[3]
        return jnp.square(positions - target).sum(-1).mean(-1)

    # Align the root before forward kinematics. Both trees then share a horizontal
    # origin and all operations stay componentwise, including the sum over bodies.
    p, R, _, _, q, _ = state
    rp, rR, _, _, rq, _ = motion.ref_state(f)
    dR = yaw_mat(mm3(R, tr3(rR)))
    dz = p[:, 2] - rp[:, 2]

    def positions_from_root(rot, joints):
        zero = jnp.zeros_like(joints[:, 0])
        origin = [zero] * 3
        axes = [rot[:, i, j] for i in range(3) for j in range(3)]
        return mdp.kin.forward_soa(origin, axes, origin, origin, lambda j: joints[:, j], lambda j: zero)[0]

    body = positions_from_root(R, q)
    goal = positions_from_root(mm3(dR, rR), rq)

    def squared_distance(i):
        x, y, z = (body[i][j] - goal[i][j] for j in range(3))
        return x * x + y * y + (z + dz) ** 2

    tracked = mdp.kin.tracked_idx
    return sum(squared_distance(i) for i in tracked) / len(tracked)


def include_real_body(weight, fell, when, twin, body_error, body_step, after: int, count: int):
    """Book up to ``count`` extra passing clips with highest peak body error after ``after``, splitting half of near-miss weight."""
    from .practice_multi import REAL

    weight = np.asarray(weight, np.float64)
    fell = np.asarray(fell, bool)
    near = np.flatnonzero((weight > 0) & ~fell)
    room = REAL - int(np.count_nonzero(weight))
    if count <= 0 or room <= 0 or len(near) == 0:
        return weight, when
    err = np.asarray(body_error, np.float64)
    step = np.asarray(body_step, np.int32)
    g = np.asarray(twin, np.int32)
    mask = (weight == 0) & ~fell & (step > int(after)) & np.isfinite(err) & (err > 0)
    cand = np.flatnonzero(mask)
    if len(cand) == 0:
        return weight, when
    ordered = cand[np.argsort(-err[cand], kind="stable")]
    seen = {int(g[c]) for c in np.flatnonzero(weight > 0)}
    picked = []
    limit = min(int(count), room)
    for c in ordered:
        key = int(g[c])
        if key in seen:
            continue
        seen.add(key)
        picked.append(int(c))
        if len(picked) >= limit:
            break
    if not picked:
        return weight, when
    weight, when = weight.copy(), np.asarray(when, np.int32).copy()
    extra = np.asarray(picked, np.int64)
    weight[near] *= 0.5
    weight[extra] = weight[near].sum() / len(extra)
    when[extra] = step[extra]
    return weight, when


def arm_speed_table(motion, store_dir: str = "", chunk: int = 4_000_000):
    """Return (max_speed[n_clips], peak_center_rel[n_clips]) for 5-frame mean arm joint-speed norm.

    Uses the last 14 joints (arms on G1). Reads compact/*.npy via host mmap when ``store_dir`` provides
    them so no device-to-host transfer of the motion library is needed.
    """
    cdir = os.path.join(store_dir, "compact") if store_dir else ""
    rest_path = os.path.join(cdir, "rest_fp16.npy") if cdir else ""
    cid_path = os.path.join(cdir, "clip_id.npy") if cdir else ""
    cs_path = os.path.join(cdir, "clip_start.npy") if cdir else ""
    ce_path = os.path.join(cdir, "clip_end.npy") if cdir else ""
    if rest_path and os.path.isfile(rest_path) and os.path.isfile(cid_path) and os.path.isfile(cs_path) and os.path.isfile(ce_path):
        src = np.load(rest_path, mmap_mode="r")
        arm_src = src[:, -14:]
        clip_id = np.asarray(np.load(cid_path, mmap_mode="r"), np.int32)
        clip_start = np.asarray(np.load(cs_path), np.int64)
        clip_end = np.asarray(np.load(ce_path), np.int64)
    elif hasattr(motion, "rest_fp16"):
        arm_src = np.asarray(motion.rest_fp16[:, -14:])
        clip_id = np.asarray(motion.clip_id, np.int32)
        clip_start = np.asarray(motion.clip_start, np.int64)
        clip_end = np.asarray(motion.clip_end, np.int64)
    else:
        arm_src = np.asarray(motion.qd[:, -14:])
        clip_id = np.asarray(motion.clip_id, np.int32)
        clip_start = np.asarray(motion.clip_start, np.int64)
        clip_end = np.asarray(motion.clip_end, np.int64)

    n_frames = len(clip_id)
    n_clips = len(clip_start)
    max_speed = np.zeros(n_clips, np.float32)
    peak_center = np.zeros(n_clips, np.int32)
    if n_frames == 0 or n_clips == 0:
        return max_speed, peak_center

    norms = np.empty(n_frames, np.float32)
    for s in range(0, n_frames, chunk):
        e = min(s + chunk, n_frames)
        blk = np.asarray(arm_src[s:e], np.float32)
        norms[s:e] = np.sqrt(np.einsum("ij,ij->i", blk, blk))

    has5 = np.zeros(n_clips, bool)
    if n_frames >= 5:
        csum = np.empty(n_frames + 1, np.float64)
        csum[0] = 0.0
        np.cumsum(norms, dtype=np.float64, out=csum[1:])
        same = clip_id[:-4] == clip_id[4:]
        k_ok = np.flatnonzero(same)
        if len(k_ok):
            m5 = ((csum[k_ok + 5] - csum[k_ok]) * 0.2).astype(np.float32)
            cid_ok = clip_id[k_ok]
            np.maximum.at(max_speed, cid_ok, m5)
            hit = m5 == max_speed[cid_ok]
            best_k = np.full(n_clips, n_frames, np.int64)
            np.minimum.at(best_k, cid_ok[hit], k_ok[hit])
            has5 = best_k < n_frames
            peak_center[has5] = (best_k[has5] + 2 - clip_start[has5]).astype(np.int32)

    short_clips = np.flatnonzero(~has5 & (clip_end >= clip_start))
    if len(short_clips):
        short_mask = ~has5[clip_id]
        idx_s = np.flatnonzero(short_mask)
        if len(idx_s):
            v_s = norms[idx_s]
            cid_s = clip_id[idx_s]
            np.maximum.at(max_speed, cid_s, v_s)
            hit_s = v_s == max_speed[cid_s]
            best_s = np.full(n_clips, n_frames, np.int64)
            np.minimum.at(best_s, cid_s[hit_s], idx_s[hit_s])
            got = best_s[short_clips] < n_frames
            sc = short_clips[got]
            peak_center[sc] = (best_s[sc] - clip_start[sc]).astype(np.int32)
    return max_speed, peak_center


def include_real_arms(weight, fell, when, twin, arm_speed, arm_center, clip_len, count: int):
    """Book up to ``count`` fastest-arm unlisted passing clips, giving them 3/26 of nonfall near-miss weight (1/26 of total real draws)."""
    from .practice_multi import REAL

    weight = np.asarray(weight, np.float64)
    fell = np.asarray(fell, bool)
    near = np.flatnonzero((weight > 0) & ~fell)
    room = REAL - int(np.count_nonzero(weight))
    if count <= 0 or room <= 0 or len(near) == 0:
        return weight, when
    spd = np.asarray(arm_speed, np.float64)
    ctr = np.asarray(arm_center, np.int32)
    clen = np.asarray(clip_len, np.int32)
    g = np.asarray(twin, np.int32)
    mask = (weight == 0) & ~fell & np.isfinite(spd) & (spd > 0)
    cand = np.flatnonzero(mask)
    if len(cand) == 0:
        return weight, when
    ordered = cand[np.argsort(-spd[cand], kind="stable")]
    seen = {int(g[c]) for c in np.flatnonzero(weight > 0)}
    picked = []
    limit = min(int(count), room)
    for c in ordered:
        key = int(g[c])
        if key in seen:
            continue
        seen.add(key)
        picked.append(int(c))
        if len(picked) >= limit:
            break
    if not picked:
        return weight, when
    weight, when = weight.copy(), np.asarray(when, np.int32).copy()
    extra = np.asarray(picked, np.int64)
    near_sum = float(weight[near].sum())
    weight[near] *= 23.0 / 26.0
    weight[extra] = (near_sum * (3.0 / 26.0)) / len(extra)
    when[extra] = np.minimum(np.maximum(clen[extra] - 1, 0), ctr[extra] + 75)
    return weight, when
