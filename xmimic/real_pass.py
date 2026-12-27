"""One pass of chosen clips through the real simulator during a run (--practice_real_at): which of them does the present policy lose?

The clips play from their first frame with the averaged policy, without noise and without randomization, one world per clip or, with
--practice_real_all, several clips one after the other in every world. The pass has the engine and the number of worlds of the training,
but its own states, so the worlds of the training stay as they are. The training step cannot take this over: noise, randomized resets,
the replay buffer and the practice rule are compiled into it.
Its contacts are those of the training: without --full_sc 1 the robot does not touch itself, and falls by self-contact stay unseen."""

from __future__ import annotations

import copy
import heapq
import os

import jax
import jax.numpy as jnp
import numpy as np

from . import fast_nets, nets
from .aot_cache import AOTSpec
from .mdp import TERM_HEIGHT, TERM_TILT
from .practice import REAL
from .rot import mat_to_quat, mm3, mv3, tr3, yaw_mat
from .sim import LeanData, _set_cols

CLOSE = 0.9  # a margin that puts a clip at the head of the next pass
ROOM = 16  # places in the row of clips that one world plays (RealQueue); the last one stays empty
AFTER = 30  # control steps that a clip still plays after its last risky moment (RealQueue)
MIRROR = 0.16  # a waiting mirrored clip plays if its original fell or reached this margin (SharedQueue). Of 25 pairs of which only the mirror fell, the originals reached .23 and more
WAIT = 600  # mirrored clips with more control steps do not wait, or the pass would last for both clips one after the other
PAUSE = 8  # control steps between two looks for free worlds. A look takes .18 ms, a control step 2.1 ms
ARMS = 3 / 26  # the part of the starts of all clips that did not fall that goes to the fastest arm swings (--practice_real_arms)
LEFT_OUT = 0.25  # share of a second look for clips that the first one left out (--practice_real_second)


def from_average(carry):
    """The state of the training after a pass with --practice_real_from_avg: the averaged weights are the policy that is trained from here on."""
    return {**carry, "pi": jax.tree.map(jnp.copy, carry["avg"][0])}


class RealPass:
    NAME = "real_pass"
    both = False  # one clip of every mirrored pair plays, for both
    reference = None  # joint angles of the reference on the first frame of every clip, if the caller has them already (screen.Screen)

    def __init__(self, xm, motion, start_q):
        """``start_q``: joint angles of the first frame of every clip, touching legs apart (screen.Screen)."""
        self.xm, self.motion, self.start_q, self.N = xm, motion, start_q, xm.cfg.num_envs
        self.xi = np.zeros(xm.layout.dim, np.float32)
        self.xi[xm.layout.friction] = 1.0  # the evaluator's friction, no offsets
        self.program = self._play = jax.jit(self._run)
        n = len(motion.clip_start)
        self.fell, self.margin = np.zeros(n, bool), np.zeros(n, np.float32)  # of every clip in all passes so far
        self.played = np.zeros(n, bool)  # in one of them
        self.when = np.zeros(n, np.int32)  # the control step of its last fall, or of its largest margin
        self.found = []  # what every pass found, for ``save``

    def spec(self, policy, device):
        """The program for the compiler (``policy``: the networks and their normalizers, arrays or shapes)."""
        shape = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=jax.sharding.SingleDeviceSharding(device))  # noqa: E731
        whole = (*policy, np.zeros(self.N, np.int32), np.zeros((), np.int32))
        return AOTSpec(self.NAME, self._play, (self.motion, self.start_q, *jax.tree.map(shape, whole)), target_devices=[device])

    def _simulator(self):
        """The training simulator with the settings of an evaluation. Made while the program is traced: the engine exists by then."""
        self.xm.sim.engine()
        sim = copy.copy(self.xm.sim)
        sim.eval_mode, sim.practice, sim.delay_max_substeps, sim.dr_pd, sim.train_friction = True, None, 0, 0.0, -1.0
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

        def step(s):
            t, data, hist, f, live, fell, peak, when = s
            a = jnp.clip(nets.pi_apply(pi, pi_b, hist, motion.goal(f, cfg.goal_frames), self.xm.ref, native=fast_nets.opt("chain")), -20, 20)
            data = sim.physics_nabla(data, sim.default_q + sim.alpha * a, xi)
            S, f = sim.state(data), jnp.minimum(f + 1, last)
            down = live & (mdp.termination(motion, S, f) | ~jnp.isfinite(S[0]).all(-1))
            margin = self._margin(motion, S, f)
            when = jnp.where(down | (live & (margin > peak)), t + 1, when)
            peak = jnp.where(live, jnp.maximum(peak, margin), peak)
            hist = jnp.concatenate((hist[:, 1:], mdp.obs(motion, S, a, xi, f)[:, None]), 1)
            return t + 1, data, hist, f, live & ~down & (f < last), fell | down, peak, when

        hist = jnp.broadcast_to(o[:, None], (self.N, cfg.hist, o.shape[-1]))
        begin = (jnp.int32(0), data, hist, first, (clip >= 0) & (first < last), jnp.zeros(self.N, bool), jnp.zeros(self.N), jnp.zeros(self.N, jnp.int32))
        t, *_, fell, peak, when = jax.lax.while_loop(lambda s: (s[0] < steps) & s[4].any(), step, begin)
        return fell, peak, when, t

    def __call__(self, policy, clips, steps: int):
        """Which of the clips fell, their largest margins, the control steps of those, and the length of the pass. ``policy``: (networks, normalizers)."""
        assert len(clips) <= self.N, "one world per clip"
        table = np.pad(np.asarray(clips, np.int32), (0, self.N - len(clips)), constant_values=-1)
        fell, peak, when, t = jax.device_get(self.program(self.motion, self.start_q, *policy, jnp.asarray(table), jnp.int32(steps)))
        n = len(clips)
        return fell[:n], np.nan_to_num(peak[:n], nan=1.0), when[:n], int(t)

    def scores(self, practice, mode: int):
        """--practice_real_rare: the rarest postures play first; with 2, a later pass plays the clips with the most risky moments that have not played yet."""
        return practice.moments_in * ~self.played if mode == 2 and self.played.any() else practice.rarity

    def choose(self, order):
        """The clips of a pass. ``order``: the library, first what should play first."""
        return order[: self.xm.cfg.practice_real_clips]

    def save(self, folder, passes, practice=None):
        """real_pass_<iteration>.npz for every pass, one number per clip of the library: ``fell``, ``margin`` and ``when`` in this pass alone and
        ``played`` (False: the three say nothing), for a mirrored clip those of its twin unless both play, and ``weight``, that of the clip in the practice list
        after the pass (0: not in it; of the pairs that only came close one clip is in it). With ``practice``, the state of the practice rule at the end of
        the run, also practice_end.npz: the ``falls`` of every clip and the ``distance`` it was tracked, in clip lengths, those of a mirrored clip under
        its twin. Both count recent episodes most (--practice_decay)."""
        for it, found in zip(passes, self.found):
            np.savez_compressed(os.path.join(folder, f"real_pass_{it:06d}.npz"), **found)
        if practice is not None:
            np.savez_compressed(os.path.join(folder, "practice_end.npz"), **jax.device_get({k: practice[k] for k in ("falls", "distance")}))

    def book(self, policy, scores, played=None):
        """Plays a pass and returns the part of the practice state with the clips of all passes so far: a clip that fell once stays in the
        list. The clips that fell or came close before play first, then those with the highest ``scores``, one per clip of the library.
        ``played`` (screen.played_clips): only these clips play, each also for its mirrored twin, so a pass covers twice as many clips."""
        cfg = self.xm.cfg
        known = self.fell | (self.margin > CLOSE)
        twin = np.zeros(len(known), bool) if played is None else played != np.arange(len(known))
        if played is not None:
            scores = np.asarray(scores).copy()
            np.maximum.at(scores, played, scores.copy())
        clips = self.choose(np.lexsort((-scores, ~known, twin)))
        before = self.fell.sum()
        fell, margin, when, steps = self(policy, clips, cfg.practice_real_steps)
        found = {"fell": fell, "margin": margin, "when": when, "played": when > 0}
        self.played[clips] |= when > 0
        for name, x in found.items():
            found[name] = np.zeros(len(known), x.dtype)
            found[name][clips] = x
        newer = fell | (~self.fell[clips] & (margin > self.margin[clips]))
        self.when[clips] = np.where(newer, when, self.when[clips])
        repeated = int((fell & self.fell[clips]).sum())
        self.fell[clips] |= fell
        self.margin[clips] = np.maximum(self.margin[clips], margin)
        if played is not None and self.both:
            self.pair = np.arange(len(played))
            self.pair[played[twin]] = np.flatnonzero(twin)
            self.pair[twin] = played[twin]
            self._both_fell()
        elif played is not None:
            self.fell, self.margin, self.when, self.played = (x[played] for x in (self.fell, self.margin, self.when, self.played))
            found = {name: x[played] for name, x in found.items()}
        return self._list(found, f"clips={(when > 0).sum()} falls={fell.sum()} (again: {repeated} of {before})", steps)

    def _list(self, found, report, steps):
        """The part of the practice state with the list that follows from all passes so far."""
        cfg = self.xm.cfg
        weight = weights(self.fell, self.margin, cfg.practice_real_near)
        if cfg.practice_real_close:
            (count, after), falls = cfg.real_close(), int(self.fell.sum())
            near = closest(self.fell, self.margin, self.when, np.asarray(self.xm.sim.practice.twin), min(count, REAL - falls), after)
            weight[near] = max(falls, 1) / (2 * max(len(near), 1))  # half of what all falls have together
        when = self.when
        if cfg.practice_real_body:
            weight, when = include_body_errors(weight, near, self.when, np.asarray(self.xm.sim.practice.twin),
                                               self.body_error, self.body_step, after, cfg.practice_real_body)
            found.update(body_error=self.body_error, body_step=self.body_step)
        donors = np.flatnonzero((weight > 0) & ~self.fell)
        part = ARMS
        if cfg.practice_real_by_margin:
            weight, donors, part = by_margin(weight, self.fell, self.margin, near, cfg.practice_real_by_margin, ARMS if cfg.practice_real_arms else 0.0)
        if cfg.practice_real_aim:
            when = np.where(when > 32, np.minimum(when + cfg.practice_real_aim, np.asarray(self.motion.clip_end) - np.asarray(self.motion.clip_start)), when)
        self.found.append({**found, "weight": np.array(weight, np.float32)})
        self.listed = weight > 0
        self.report = f"{report} listed={(weight > 0).sum()} steps={steps}"
        state = self.xm.sim.practice.fell_for_real(np.arange(len(weight)), weight, cfg.practice_real_share, when, cfg.real_lead())
        if cfg.practice_real_arms:
            speed, step = np.load(os.path.join(cfg.bones_store, "arm_speed.npy")).T
            when = np.minimum(step.astype(int) + cfg.real_lead()[0], np.asarray(self.motion.clip_end) - np.asarray(self.motion.clip_start) - 1)
            arms = np.argsort(-np.where(self.listed, 0, speed), kind="stable")[: cfg.practice_real_arms]
            state |= join(state, arms, when[arms], donors, part)
            self.found[-1]["arms"] = np.isin(np.arange(len(weight)), arms)
            self.report += f" arms={len(arms)}"
        if cfg.practice_first_pose and len(self.found) == 1:  # they stay
            state |= self.first_poses()
        return state

    def _both_fell(self):
        """The fall of one clip puts both clips of the pair into the list, at the step of that fall."""
        fallen = np.where(self.fell[self.pair] & ~self.fell, self.pair, np.arange(len(self.pair)))
        self.fell, self.margin, self.when = (x[fallen] for x in (self.fell, self.margin, self.when))

    def first_poses(self):
        """The state of --practice_first_pose: the first poses of the pass that are not those of the reference."""
        kin, start_q, reference = self.xm.mdp.kin, np.asarray(self.start_q), self.reference
        if reference is None:  # this compiles for .9 s, in a run inside the clock
            reference = np.asarray(jnp.clip(self.motion.ref_state(self.motion.clip_start)[4], kin.q_lo, kin.q_hi))
        clips = np.flatnonzero((start_q != reference).any(1))
        return self.xm.sim.practice.first_poses(clips, start_q[clips], len(start_q))

    def hold(self, policy):
        """The state of --pi_hold after ``book``: the policy that played, and the clips to keep, all but those of the practice list and their twins."""
        twin = np.asarray(self.xm.sim.practice.twin)
        return {"policy": jax.tree.map(jnp.copy, policy), "clips": jnp.asarray(~np.isin(twin, twin[self.listed])), "weight": jnp.float32(self.xm.cfg.pi_hold)}


class RealQueue(RealPass):
    """--practice_real_all: every clip with a risky moment plays, one of each mirrored pair, from its first frame until AFTER steps behind its
    last moment. With --practice_real_kinds: both clips of the pairs with a moment of these kinds. Each world plays several clips in a row. A clip that ends or falls makes room for the next one, which starts like the first."""

    NAME = "real_queue"  # another program than the pass above, so another name in the store of compiled programs

    def __init__(self, xm, motion, start_q, played):
        """``played``: for every clip the one of its mirrored pair that plays (screen.played_clips)."""
        super().__init__(xm, motion, start_q)
        practice, first, end = xm.sim.practice, np.asarray(motion.clip_start), np.zeros(len(played), int)
        some, player = practice.moments_in > 0, played
        if kinds := xm.cfg.real_kinds():
            (kind, clip), pairs, self.both, player = practice.moment_kinds, np.zeros(len(played), bool), True, np.arange(len(played))
            pairs[played[clip[np.isin(kind, kinds)]]] = True
            some = some & pairs[played]
        # Only the practice pass can skip short events. Every clip remains in training and evaluation.
        stop = practice.last_moment + AFTER
        if xm.cfg.practice_real_min_steps or xm.cfg.practice_real_floor_tail > AFTER:
            kind, clip, lo, hi = practice.moment_intervals.T
            if xm.cfg.practice_real_min_steps:
                duration = np.bincount(clip, weights=hi - lo + 1, minlength=len(first))
                keep = duration >= xm.cfg.practice_real_min_steps
                keep[clip[kind == 7]] = True  # deep starts have no duration to speak of
                left, some = np.flatnonzero(some & ~keep), some & keep
            # A slow rise can still fail after contact ends.
            floor = (kind == 4) | (kind == 5)
            np.maximum.at(stop, clip[floor], hi[floor] + xm.cfg.practice_real_floor_tail)
        np.maximum.at(end, player[some], stop[some])
        steps = np.minimum(np.minimum(end, np.asarray(motion.clip_end) - first), xm.cfg.practice_real_steps)
        if xm.cfg.practice_real_part < 1:
            kind, clip, lo, hi = practice.moment_intervals.T
            tip = np.load(os.path.join(xm.cfg.bones_store, "tip_speed.npy"))[:, 0]
            steps = best_part(steps, played, tip, np.bincount(clip, weights=hi - lo + 1, minlength=len(first)), xm.cfg.practice_real_part)
        self.steps, self.clips = steps, np.flatnonzero(steps)
        if xm.cfg.practice_real_min_steps and not len(self.clips):
            raise ValueError("No clips left for the practice pass. Lower --practice_real_min_steps.")
        self.place = plan(steps[self.clips], self.N)
        table = np.full((2, ROOM, self.N), -1, np.int32)
        table[(slice(None), *self.place)] = self.clips, (first + steps)[self.clips]
        self.table = jnp.asarray(table)
        if xm.cfg.practice_real_second:
            budget = xm.cfg.real_second()[1]
            self.short = np.minimum(np.minimum(np.minimum(stop, np.asarray(motion.clip_end) - first), xm.cfg.practice_real_steps), budget)
            self.left = left[np.argsort(-duration[left], kind="stable")] if xm.cfg.practice_real_min_steps else np.zeros(0, int)  # the longest marked time first
            self.fits = np.minimum(practice.last_moment + AFTER, np.asarray(motion.clip_end) - first) <= self.short  # the last moment ends in time
            self.fits &= np.isin(np.arange(len(first)), np.concatenate((self.clips, self.left)))

    def spec(self, policy, device):
        shape = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=jax.sharding.SingleDeviceSharding(device))  # noqa: E731
        return AOTSpec(self.NAME, self._play, (self.motion, self.start_q, *jax.tree.map(shape, (*policy, self.table))), target_devices=[device])

    def _run(self, motion, start_q, pi, pi_b, table):
        """As RealPass._run, with one result for every place in ``table``: the clips and their last frames, (2, place in the row, world)."""
        sim, mdp, cfg = self._simulator(), self.xm.mdp, self.xm.cfg
        xi, world = jnp.broadcast_to(self.xi, (self.N, len(self.xi))), jnp.arange(self.N)
        pick = lambda which, x, y: jnp.where(which.reshape(-1, *[1] * (x.ndim - 1)), x, y)  # noqa: E731

        def begin(k, over, data, a, hist, f):
            """The worlds in ``over`` start the clip at their place ``k``, the others go on. Returns the state before the next control step."""
            clip = jnp.maximum(table[(0, *self._spot(k, world))], 0)
            first = motion.clip_start[clip]
            data = jax.tree.map(lambda x, y: pick(over, x, y), self._start(sim, motion, start_q, clip, first), data)
            a, f = pick(over, jnp.zeros_like(a), a), jnp.where(over, first, f)
            o = mdp.obs(motion, sim.state(data), a, xi, f)[:, None]
            return data, pick(over, jnp.broadcast_to(o, hist.shape), jnp.concatenate((hist[:, 1:], o), 1)), f

        def step(s):
            t, k, live, data, hist, f, fell, peak, when, *body = s
            a = jnp.clip(nets.pi_apply(pi, pi_b, hist, motion.goal(f, cfg.goal_frames), self.xm.ref, native=fast_nets.opt("chain")), -20, 20)
            data = sim.physics_nabla(data, sim.default_q + sim.alpha * a, xi)
            spot = self._spot(k, world)
            clip, last = table[(slice(2), *spot)]
            S, f = sim.state(data), jnp.minimum(f + 1, last)
            down = live & (mdp.termination(motion, S, f) | ~jnp.isfinite(S[0]).all(-1))
            margin, before, put = self._margin(motion, S, f), peak[spot], lambda x, new: x.at[spot].set(new)
            when = put(when, jnp.where(down | (live & (margin > before)), f - motion.clip_start[jnp.maximum(clip, 0)], when[spot]))
            peak, fell = put(peak, jnp.where(live, jnp.maximum(before, margin), before)), put(fell, fell[spot] | down)
            if cfg.practice_real_body:
                # The root can remain upright while the feet miss their targets.
                # Measure the same yaw-aligned body positions as the tracking reward.
                error, at = body
                mse = body_mse(mdp, motion, S, f)
                step_in_clip = f - motion.clip_start[jnp.maximum(clip, 0)]
                take = live & (step_in_clip > cfg.real_close()[1]) & (mse > error[spot])
                body = (put(error, jnp.where(take, mse, error[spot])), put(at, jnp.where(take, step_in_clip, at[spot])))
            over = live & (down | (f >= last))
            k, over, live = self._next(k, world, over, live, table, fell, peak)
            return t + 1, k, live, *begin(k, over & live, data, a, hist, f), fell, peak, when, *body

        k = jnp.zeros(self.N, jnp.int32)
        clip = jnp.maximum(table[0, 0], 0)
        data, a = self._start(sim, motion, start_q, clip, motion.clip_start[clip]), jnp.zeros((self.N, sim.J))
        width = jax.eval_shape(lambda d: mdp.obs(motion, sim.state(d), a, xi, k), data).shape[-1]
        state = begin(self._first(k), jnp.ones(self.N, bool), data, a, jnp.zeros((self.N, cfg.hist, width)), k)
        out = jnp.zeros((ROOM, self.N), bool), jnp.zeros((ROOM, self.N)), jnp.zeros((ROOM, self.N), jnp.int32)
        if cfg.practice_real_body:
            out += (jnp.zeros_like(out[1]), jnp.zeros_like(out[2]))
        result = jax.lax.while_loop(lambda s: s[2].any(), step, (jnp.int32(0), self._first(k), table[0, 0] >= 0, *state, *out))
        fell, peak, when, *body = result[-len(out):]
        return fell, peak, when, result[0], *body

    def _first(self, k):
        return k  # the place of every world in its row

    def _spot(self, k, world):
        return k, world

    def _next(self, k, world, over, live, table, fell, peak):
        """The places after a control step, the worlds that start a clip there (if they are live) and the live ones."""
        k = k + over  # the last place of every row is empty, so a world never leaves its row
        live = live & (table[0, k, world] >= 0)
        return k, over, live

    def __call__(self, policy, clips, steps: int):
        """As RealPass, for the clips of the table (``clips``: the same ones, ``steps``: their limit, both already in it)."""
        assert clips is self.clips
        if self.xm.cfg.practice_real_body:
            self.body_error, self.body_step = np.zeros_like(self.margin), np.zeros_like(self.when)
        return self._played(policy, clips, self.place, self.table)

    def _played(self, policy, clips, place, table):
        fell, peak, when, t, *body = jax.device_get(self.program(self.motion, self.start_q, *policy, table))
        if body:
            self.body_error[clips], self.body_step[clips] = np.sqrt(body[0][place]), body[1][place]
        return fell[place], np.nan_to_num(peak[place], nan=1.0), when[place], int(t)

    def second(self, policy):
        """--practice_real_second: a short pass and the list after it. It plays the clips of the list with their twins, then those with the largest body errors
        and, in LEFT_OUT of the remaining time, those that the first pass left out, the longest marked time first. Falls of both passes stay in the list,
        near misses and body errors are those of a clip's last play."""
        listed, budget = self.listed | self.listed[self.pair], self.xm.cfg.real_second()[1]
        self.body_error, self.body_step = self.body_error.copy(), self.body_step.copy()  # ``save`` still needs those of the first pass
        known = self.clips[np.argsort(-self.body_error[self.clips], kind="stable")]
        listed, known, left = np.flatnonzero(listed & self.fits), *(x[self.fits[x] & ~listed[x]] for x in (known, self.left))
        clips, self.second_place = fill((listed, left, known), self.short, self.N, budget)
        table = np.full((2, ROOM, self.N), -1, np.int32)
        table[(slice(None), *self.second_place)] = clips, np.asarray(self.motion.clip_start)[clips] + self.short[clips]
        fell, margin, when, steps = self._played(policy, clips, self.second_place, jnp.asarray(table))
        found = {"fell": np.zeros_like(self.fell), "margin": np.zeros_like(self.margin), "when": np.zeros_like(self.when), "played": np.zeros_like(self.played)}
        for x, new in zip(found.values(), (fell, margin, when, True)):
            x[clips] = new
        new, before = int((fell & ~self.fell[clips]).sum()), int(self.fell[clips].sum())
        repeated = int((fell & self.fell[clips]).sum())
        self.played[clips] = True
        self.when[clips] = np.where(fell | ~self.fell[clips], when, self.when[clips])
        self.margin[clips] = margin
        self.fell[clips] |= fell
        self._both_fell()
        parts = ", ".join(f"{len(np.intersect1d(clips, x))} {name}" for x, name in ((listed, "of the list"), (known, "with large errors"), (left, "left out before")))
        return self._list(found, f"clips={len(clips)} ({parts}) falls={fell.sum()} (again: {repeated} of {before}, new: {new})", steps)

    def scores(self, practice, mode: int):
        return practice.moments_in  # every pass plays the same clips

    def choose(self, order):
        return self.clips


class SharedQueue(RealQueue):
    """--practice_real_mirrors: every PAUSE control steps the free worlds take the next clips of the whole table, read row by row. A mirrored clip waits until its
    original fell or came close (MIRROR). If that does not happen it never plays: its margin and its step stay 0. Policy and robot are symmetric, so the two
    margins are nearly equal."""

    NAME = "real_shared"

    def __init__(self, xm, motion, start_q, played):
        super().__init__(xm, motion, start_q, played)
        clips, steps, original = self.clips, self.steps[self.clips], played[self.clips]
        waits, at = (original != clips) & (self.steps[original] > 0) & (steps <= WAIT), np.searchsorted(clips, original)
        both = steps.copy()
        np.add.at(both, at[waits], steps[waits])  # what an original and its waiting mirror take together: the longest first
        order = np.argsort(-both, kind="stable")
        head = order[~waits[order]][: self.N]  # the first row starts at once
        place = np.empty(len(clips), int)
        place[head], place[order[~np.isin(order, head)]] = np.arange(len(head)), np.arange(self.N, self.N + len(clips) - len(head))
        self.place = np.divmod(place, self.N)
        if place.max() >= ROOM * self.N:
            raise ValueError(f"--practice_real_mirrors: there is room for {ROOM * self.N} clips")
        table = np.full((3, ROOM, self.N), -1, np.int32)
        table[(slice(None), *self.place)] = clips, np.asarray(motion.clip_start)[clips] + steps, np.where(waits, place[at], -1)
        self.table = jnp.asarray(table)

    def _first(self, k):
        return k, jnp.arange(self.N), jnp.arange(ROOM * self.N) < self.N, jnp.int32(1)  # row, column, the places that are taken, the control step

    def _spot(self, k, world):
        return k[:2]

    def _next(self, k, world, over, live, table, fell, peak):
        *k, step = k
        live = live & ~over

        def look():
            clip, _, original = table.reshape(3, -1)
            ready = ~k[2] & (clip >= 0) & ((original < 0) | (fell | (peak >= MIRROR)).ravel()[original])
            place = jnp.searchsorted(jnp.cumsum(ready), jnp.cumsum(~live))  # the first free world takes the first clip that is ready, and so on
            start = ~live & (place < len(clip))
            row, column = jnp.divmod(place, self.N)
            taken = k[2].at[jnp.where(start, place, len(clip))].set(True, mode="drop")
            return [jnp.where(start, row, k[0]), jnp.where(start, column, k[1]), taken], start

        k, start = jax.lax.cond((step % PAUSE == 0) | ~live.any(), look, lambda: (k, jnp.zeros(self.N, bool)))
        return (*k, step + 1), start, live | start


def best_part(steps, played, tip, marked, part):
    """The control steps of the pass without the pairs that come last, so that ``part`` of them stays. ``tip``: the peak of roll and pitch speed of every clip,
    ``marked``: the control steps of its moments. A pair comes first by its ranks in both and by how few steps it takes. No fall of any run is used."""
    pairs = np.unique(played[steps > 0])

    def rank(x):
        most = np.zeros(len(steps))
        np.maximum.at(most, played, x)
        return np.argsort(np.argsort(most[pairs], kind="stable"), kind="stable")

    pairs = pairs[np.argsort(rank(steps) - rank(tip) - rank(marked), kind="stable")]
    cost = np.cumsum(np.bincount(played, steps, len(steps))[pairs])
    return np.where(np.isin(played, pairs[cost <= part * cost[-1]]), steps, 0)


def plan(steps, worlds: int):
    """(place in the row, world) of every clip: the longest first, each to the world with the fewest steps so far."""
    row, world, load, used = np.zeros(len(steps), int), np.zeros(len(steps), int), [(0, w) for w in range(worlds)], np.zeros(worlds, int)
    for i in np.argsort(-steps, kind="stable"):
        total, w = load[0]
        heapq.heapreplace(load, (total + int(steps[i]), w))
        row[i], world[i] = used[w], w
        used[w] += 1
    if used.max(initial=0) >= ROOM:
        raise ValueError(f"--practice_real_all: a world would play {used.max()} clips in a row, there is room for {ROOM - 1}")
    return row, world


def fill(groups, steps, worlds: int, budget: int):
    """The clips of a pass in which no world plays more than ``budget`` control steps, and their places (``plan``). ``groups``: clips in the order in which they
    should play. All of the first group, then the second in LEFT_OUT of what is left, and the third in the rest. ``steps``: of every clip of the library."""
    full = 1.0
    while True:
        room, chosen = full * budget * worlds, []
        for clips, share in zip(groups, (1.0, LEFT_OUT, 1.0)):
            chosen.append(clips[np.cumsum(steps[clips]) <= share * room])
            room -= steps[chosen[-1]].sum()
        clips = np.sort(np.concatenate(chosen))
        try:
            place = plan(steps[clips], worlds)
        except ValueError:  # more clips than a row has places
            place = None
        if place is not None and np.bincount(place[1], steps[clips], worlds).max(initial=0) <= budget:
            return clips, place
        full -= 0.01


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


def include_body_errors(weight, near, when, twin, error, step, after, count):
    """Split the near-miss budget between the original clips and previously unlisted takes.
    Use the frame of peak body error for these new starts. Leave the fall record intact."""
    room = REAL - np.count_nonzero(weight)
    if room <= 0 or not len(near):
        return weight, when
    extra = closest(weight > 0, error, step, twin, min(count, room), after)
    if not len(extra):
        return weight, when
    weight, when = weight.copy(), when.copy()
    weight[near] *= 0.5
    weight[extra] = weight[near].sum() / len(extra)
    when[extra] = step[extra]
    return weight, when


def closest(fell, margin, when, twin, count: int, after: int):
    """The ``count`` clips that passed with the largest margin later than ``after`` control steps, one of every mirrored pair and none of a
    pair that fell. Many of the largest margins come earlier: these clips begin inside the floor, which throws the robot up."""
    late = np.flatnonzero((when > after) & (margin > 0) & ~np.isin(twin, twin[fell]))
    late = late[np.argsort(-margin[late], kind="stable")]
    return late[np.sort(np.unique(twin[late], return_index=True)[1])][: max(count, 0)]


def by_margin(weight, fell, margin, near, low: float, arms: float):
    """(weights, the clips that give starts to the arm swings, the part of theirs they give) of --practice_real_by_margin. The falls and the clips ``near``
    share what both have today, after the arms took ``arms`` of all that did not fall: by ((margin - low) / (1 - low))^2, 1 for a fall. The clips with a large
    body error and the arms keep their shares, the arms take all of theirs from the former."""
    body = np.flatnonzero((weight > 0) & ~fell & ~np.isin(np.arange(len(weight)), near))
    close = np.clip((margin[near] - low) / (1 - low), 0.0, 1.0) ** 2
    if not len(body) or close.sum() + fell.sum() == 0:
        return weight, np.flatnonzero((weight > 0) & ~fell), arms
    old, new = weight / weight.sum(), np.zeros(len(weight))
    swings = arms * (old[near].sum() + old[body].sum())
    new[fell], new[near] = 1.0, close
    new *= (old[fell].sum() + (1 - arms) * old[near].sum()) / new.sum()
    new[body] = old[body] * (1 - arms) + swings / len(body)
    return new, body, swings / new[body].sum()


def join(state, clips, when, near, part=ARMS):
    """The practice list of ``state`` with more ``clips``, anchored at the steps ``when``. Each takes the end of the interval of some of the clips ``near``,
    ``part`` of it, so every draw that hits none of these ends stays the same."""
    listed, anchor, cdf = (np.asarray(state[k]) for k in ("real_clips", "real_fall", "real_cdf"))
    n = int(np.argmax(cdf >= 1.0)) + 1
    donors = np.flatnonzero(np.isin(listed[:n], near))
    if len(donors) % len(clips) or n + len(donors) > len(cdf):
        raise ValueError(f"{len(clips)} more clips do not fit a list of {n} clips with {len(donors)} near misses")
    start = np.concatenate(([0.0], cdf[: n - 1]))
    turn = np.arange(len(donors)) % len(clips)
    new = {"real_clips": np.insert(listed[:n], donors + 1, clips[turn]), "real_fall": np.insert(anchor[:n], donors + 1, when[turn]),
           "real_cdf": np.insert(cdf[:n], donors, cdf[donors] - part * (cdf[donors] - start[donors]))}  # fmt: skip
    return {k: jnp.asarray(np.pad(x, (0, len(cdf) - len(x)), constant_values=k == "real_cdf"), state[k].dtype) for k, x in new.items()}
