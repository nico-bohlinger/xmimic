"""World-model screen: the motion library played under the evaluator's protocol inside the learned world model.

Clips are cut into windows. A window starts ``RUNUP`` frames early, exactly on the reference with a repeated first observation
and nominal physics, and the deterministic policy acts on the world model's states until the window ends or the robot falls.
Every rollout lane owns a queue of windows and starts its next one by itself, so a pass is a single compiled loop without
host round trips, and several GPUs split the library without talking to each other.

The pass "full" plays every clip. The short passes share a program with fewer lanes: "first" plays a part of every family and
then all clips of the families where one of them scored high, "again" the clips with the highest scores of all passes so far
and a random part of the others (--practice_screen_short), "watch" only the worst spot of the ``watch`` clips that scored
highest last. Policy and world model are mirror tied, so a mirrored clip gets the verdict of its twin without being played.
"""

from __future__ import annotations

import os

from concurrent.futures import ThreadPoolExecutor
import heapq

import jax
import jax.numpy as jnp
import numpy as np

from . import nets
from .aot_cache import AOTSpec
from .gap_nets import separate_legs_p_init
from .mdp import TERM_HEIGHT, TERM_TILT, unflatten_state
from .motion import CONTROL_DT
from .practice import twins
from .real_pass import RealPass, RealQueue, SharedQueue
from .real_pass_multi import RealPass as RealPassMulti
from .rot import mv3, tr3

GROUP = 4  # control steps between two refills of the lanes and between two samples of the body error
SEGMENT, RUNUP = 500, 100  # frames of a window in the full pass, and of the run-up before it
BEFORE, AFTER = 150, 100  # frames a window of the watch pass covers around the worst spot of its clip
PROBE, ALARM = 0.1, 0.7  # "first": share of every family that is played, and the score there that has the whole family played
WORST, CHECK = 0.2, 0.05  # "again": share of the clips played for their highest score so far, and of the others at random
DEPTH = 16  # rows of the queue table of a short pass
BODY_SCALE = 0.25  # body error (m) that counts as much as a fall
FALL_SCORE = 2.5  # least score of a clip that falls in the world model


def windows(clip_start, clip_end):
    """(first frame, last frame) of every window of the full pass. The first window of a clip has no run-up: the evaluator starts there."""
    start, frames = np.asarray(clip_start, np.int64), np.asarray(clip_end, np.int64) - clip_start + 1
    pieces = -(-frames // SEGMENT)
    clip = np.repeat(np.arange(len(start)), pieces)
    k = np.arange(len(clip)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    first = start[clip] + np.maximum(k * SEGMENT - RUNUP, 0)
    last = start[clip] + np.minimum((k + 1) * SEGMENT, frames[clip]) - 1
    return np.stack((first, last), -1).astype(np.int32)


def queues(win, width: int):
    """Windows packed into ``width`` lanes of nearly equal length, longest first: (depth, width, 2), padded with -1."""
    steps = win[:, 1] - win[:, 0]
    load, lanes = [(0, i) for i in range(width)], [[] for _ in range(width)]
    for w in np.argsort(-steps, kind="stable").tolist():
        t, i = load[0]
        lanes[i].append(w)
        heapq.heapreplace(load, (t + int(steps[w]) + GROUP, i))
    table = np.full((max(map(len, lanes)) + 1, width, 2), -1, np.int32)
    for i, lane in enumerate(lanes):
        table[: len(lane), i] = win[lane]
    return table


def played_clips(names, clip_start, clip_end):
    """For every clip the clip that is played for it: a mirrored clip ``X_M`` of equal length takes the verdict of ``X``."""
    twin, frames = twins(names), np.asarray(clip_end) - np.asarray(clip_start)
    own = np.arange(len(twin))
    return np.where((twin[twin] == twin) & (frames[twin] == frames), twin, own)


class Screen:
    """``motions``: {device: motion library} of the GPUs that take part, by default the simulator's GPU alone."""

    booked = 0  # passes so far

    def __init__(self, xm, motions=None, width: int = 32768, watch: int = 8192):
        m, kin, cfg = xm.motion, xm.mdp.kin, xm.cfg
        self.mdp, self.cfg, self.ref = xm.mdp, cfg, xm.ref
        self.device = next(iter(m.clip_start.devices()))
        self.motions = motions or {self.device: m}
        self.clip_start, self.clip_end = np.asarray(m.clip_start), np.asarray(m.clip_end)
        self.bin_clip, self.bin_start = np.asarray(m.bin_clip), np.asarray(m.bin_start)
        self.first_bin = np.flatnonzero(np.diff(self.bin_clip, prepend=-1))
        own = np.arange(len(self.clip_start))
        self.played = played_clips(list(m.names), self.clip_start, self.clip_end) if cfg.pi_sym and cfg.wm_sym else own
        self.own = np.flatnonzero(self.played == own)
        self.family = np.asarray(xm.sim.practice.family)
        self.score, self.worst = np.zeros(len(own), np.float32), self.clip_start.astype(np.int64)
        self.high = self.score.copy()  # the highest score of every clip in all passes
        self.rank_score = np.full(len(own), -1.0, np.float32)
        self.rank_high = self.rank_score.copy()
        self.watch = min(watch, len(self.own)) // len(self.motions) * len(self.motions)
        self.rng = np.random.default_rng(cfg.seed)

        q = jnp.clip(m.ref_state(m.clip_start)[4], kin.q_lo, kin.q_hi)
        reference = np.asarray(q) if cfg.practice_first_pose else None  # for the pass, which would compile this again
        if cfg.p_init_gap > 0:  # first frames with touching legs start a little apart, as in the simulator and the evaluator
            q = jax.jit(lambda q: separate_legs_p_init(xm.gap_nets, q, kin.q_lo, kin.q_hi, cfg.p_init_gap)[0])(q)
        nominal = np.zeros(xm.layout.dim, np.float32)
        nominal[xm.layout.friction] = 1.0  # the evaluator's friction, no joint or mass offsets
        self.xi_n = xm.layout.normalize(nominal)
        self.library = {d: jax.device_put((mo, q), d) for d, mo in self.motions.items()}
        self.passes = cfg.practice_screen_enabled  # False: only the pass in the real simulator (--practice_real_rare, --practice_real_all)
        self.full = [jax.device_put(t, d) for t, d in zip(self._split(self._windows(self.own), width), self.motions)] if self.passes else []
        self._pass, self._book = jax.jit(self._play), jax.jit(xm.sim.practice.screened)
        self.practice = xm.sim.practice
        self.real = None  # its program is compiled and loaded with those of the screen
        self._real_multi = bool(getattr(cfg, "practice_real_multi_gpu", 0) or getattr(cfg, "practice_real_mode", ""))
        if cfg.practice_real_at:
            if self._real_multi:
                self.real = RealPassMulti(xm, *self.library[self.device], library=self.library)
            else:
                queue = SharedQueue if cfg.practice_real_mirrors else RealQueue
                self.real = queue(xm, *self.library[self.device], self.played) if cfg.practice_real_all else RealPass(xm, *self.library[self.device])
                self.real.reference = reference

    def _windows(self, clip):
        return windows(self.clip_start[clip], self.clip_end[clip])

    def _split(self, win, width: int):
        """The windows as one queue table per GPU."""
        n = len(self.motions)
        win = win[np.argsort(win[:, 0] - win[:, 1], kind="stable")]  # longest first: the GPUs get equal shares
        return [queues(win[i::n], min(width, -(-len(win) // n))) for i in range(n)]

    def _short(self, win):
        """The tables of a short pass, all of one shape: (DEPTH, watch / GPUs, 2)."""
        lanes = self.watch // len(self.motions)
        return [np.pad(t, ((0, DEPTH - len(t)), (0, lanes - t.shape[1]), (0, 0)), constant_values=-1) for t in self._split(win, lanes)]

    def _watched(self):
        """One window around the worst spot of each of the clips with the highest scores."""
        clip = np.argpartition(-self.score, self.watch - 1)[: self.watch]
        first = np.maximum(self.worst[clip] - BEFORE, self.clip_start[clip])
        last = np.minimum(self.worst[clip] + AFTER, self.clip_end[clip])
        return clip, np.stack((first, last), -1).astype(np.int32)

    def _probe(self):
        """A random part of every family, at least one clip."""
        clip = self.own[np.lexsort((self.rng.random(len(self.own)), self.family[self.own]))]
        size = np.unique(self.family[clip], return_counts=True)[1]
        rank = np.arange(len(clip)) - np.repeat(np.cumsum(size) - size, size)
        return clip[rank < np.repeat(PROBE * size, size)]

    def _alarmed(self, probe):
        """The other clips of the families with a high score among the probe. The clips of the safe families get the mean score of their probe."""
        family, others, n = self.family[probe], np.setdiff1d(self.own, probe), self.family.max() + 1
        top = np.zeros(n, np.float32)
        np.maximum.at(top, family, self.score[probe])
        mean = np.bincount(family, self.score[probe], n) / np.maximum(np.bincount(family, minlength=n), 1)
        alarm = top[self.family[others]] > ALARM
        safe = others[~alarm]
        self.score[safe] = self.high[safe] = mean[self.family[safe]]
        return others[alarm]

    def rank_mode(self) -> str:
        return os.environ.get("XMIMIC_SCREEN_RANK", "default").strip().lower()

    def real_scores(self):
        mode = self.rank_mode()
        if mode == "body_prod":
            return self.rank_high[self.played]
        if mode == "body_prod_cur":
            return self.rank_score[self.played]
        return self.high[self.played]

    def _again(self):
        """The clips with the highest scores so far and a random part of the others: a clip that was safe can become unsafe."""
        key = self.rank_high[self.own] if self.rank_mode() in ("body_prod", "body_prod_cur") else self.high[self.own]
        worst, others = np.split(self.own[np.argsort(-key, kind="stable")], [round(WORST * len(self.own))])
        return np.concatenate((worst, self.rng.permutation(others)[: round(CHECK * len(others))]))

    def specs(self, networks, practice):
        """The programs of the full and of the short passes, one each per GPU, and of the booking (``networks``, ``practice``: arrays or shapes)."""
        if not self.passes:
            return [self.real.spec(networks[:2], self.device)]
        spec = lambda x, d: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=jax.sharding.SingleDeviceSharding(d))  # noqa: E731
        tables = {True: [t.shape for t in self.full], False: [(DEPTH, self.watch // len(self.motions), 2)] * len(self.motions)}
        n = len(self.played)
        out = [AOTSpec("screen_book", self._book, (jax.tree.map(lambda x: spec(x, self.device), practice), spec(np.zeros(n, np.float32), self.device),
                                                   spec(np.zeros(n, np.int32), self.device)), target_devices=[self.device])]  # fmt: skip
        for i, (d, library) in enumerate(self.library.items()):
            nets_d = jax.tree.map(lambda x: spec(x, d), networks)
            for full, shapes in tables.items():
                table = jax.ShapeDtypeStruct(shapes[i], jnp.int32, sharding=jax.sharding.SingleDeviceSharding(d))
                out.append(AOTSpec(self._name(i, full), self._pass, (*library, table, nets_d), target_devices=[d]))
        if not self.real:
            return out
        return out + (self.real.specs(networks[:2], self.device) if self._real_multi else [self.real.spec(networks[:2], self.device)])

    @staticmethod
    def _name(i, full):
        return f"screen_{'full' if full else 'short'}{i}"

    def ready(self, programs):
        """Takes the compiled programs, by the names in ``specs``."""
        if self.passes:
            self.programs = {(d, full): programs[self._name(i, full)] for i, d in enumerate(self.motions) for full in (True, False)}
            self._book = programs["screen_book"]
        if self.real:
            if self._real_multi:
                self.real.ready(programs)
            else:
                self.real.program = programs[self.real.NAME]
        return self

    def compile(self, networks, practice):
        """Compiles everything ahead, so the first pass does not wait for XLA."""
        return self.ready({s.name: s.fn.lower(*s.args).compile() for s in self.specs(networks, practice)})

    def book(self, practice, networks, kind: str = "full"):
        """Plays a pass ("full", "first", "again" or "watch") and books the verdicts in the state of the practice rule."""
        if self.cfg.practice_screen_fresh and not self.booked:
            practice = {**practice, **{k: jax.device_put(np.zeros(practice[k].shape, np.float32), practice[k].sharding) for k in ("falls", "distance")}}
        self.booked += 1
        practice = self._book(practice, *jax.device_put((self(networks, kind), self.offset()), self.device))
        if self.cfg.practice_even:
            practice = {**practice, **jax.device_put(self.practice.evenly(self.suspects(round(self.cfg.practice_even * len(self.high)))), self.device)}
        return practice

    def suspects(self, count: int):
        """The ``count`` clips with the highest scores in all passes so far. Both clips of a mirrored pair: the simulator is not mirror tied."""
        return np.argsort(-self.high[self.played], kind="stable")[:count].astype(np.int32)

    def __call__(self, networks, kind: str = "full"):
        """Plays a pass and returns the score of every clip. The clips that "first" left out get the mean score of their family, those
        of "again" their last score, as if it had come out again: left alone they would keep about half of the practice starts, which
        a full pass takes from them. After "watch" they get nan and the booking leaves them alone. ``networks`` = (policy, its
        normalizers, world model, its normalizer)."""
        self.falls = 0
        if kind == "watch":
            clip, win = self._watched()
            self._run(networks, clip, self._short(win))
            seen = np.full(len(self.score), np.nan, np.float32)
            seen[clip] = self.score[clip]
            return seen[self.played]
        if kind == "full":
            self._run(networks, self.own, self.full, True)
        else:
            clip = self._probe() if kind == "first" else self._again()
            self._run(networks, clip, self._short(self._windows(clip)))
        if kind == "first" and len(clip := self._alarmed(clip)):
            self._run(networks, clip, self._short(self._windows(clip)))
        return self.score[self.played]

    def _run(self, networks, clip, tables, full: bool = False):
        """Plays the tables of all GPUs at once and judges their clips."""

        def run(job):
            (d, library), table = job
            return jax.device_get(self.programs[d, full](*library, *jax.device_put((table, networks), d)))

        jobs = list(zip(self.library.items(), tables))
        if len(jobs) == 1:
            margin, body, total, count = run(jobs[0])
        else:  # a data-dependent loop can block its dispatch thread: every GPU gets one of its own
            with ThreadPoolExecutor(len(jobs)) as workers:
                margin, body, total, count = (f.reduce(x) for f, x in zip((np.maximum, np.maximum, np.add, np.add), zip(*workers.map(run, jobs))))
        self.falls += int((margin >= 1).sum())
        self._judge(clip, margin, body, total, count)
        self.raw = margin, body, total, count

    @classmethod
    def in_background(cls, xm, networks, practice, **kw):
        """A future of the screen, built and compiled by its own thread while training already runs."""
        shapes = jax.eval_shape(lambda *x: x, networks, practice)
        return ThreadPoolExecutor(1).submit(lambda: cls(xm, **kw).compile(*shapes))

    def offset(self):
        """Frames from the start of every clip to its worst spot."""
        return (self.worst - self.clip_start)[self.played].astype(np.int32)

    def _judge(self, clip, margin, body, total=None, count=None):
        """Score of the played clips, peak termination margin plus peak body error in units of BODY_SCALE, and their worst spot."""
        peak = lambda x: np.maximum.reduceat(x, self.first_bin)  # noqa: E731
        top = peak(margin)
        pk_body = peak(body)
        score = top + pk_body / BODY_SCALE
        score = np.where(top >= 1, np.maximum(score, FALL_SCORE), score)
        spot = margin + body / BODY_SCALE + 10 * (margin >= 1)
        worst = np.maximum.reduceat(np.where(spot >= peak(spot)[self.bin_clip], self.bin_start, 0), self.first_bin)
        self.score[clip], self.worst[clip] = score[clip], worst[clip]
        self.high[clip] = np.maximum(self.high[clip], score[clip])
        if hasattr(self, "rank_score"):
            rscore = np.where(top >= 1, np.maximum(score, FALL_SCORE), top * (pk_body / BODY_SCALE))
            self.rank_score[clip] = rscore[clip]
            self.rank_high[clip] = np.maximum(self.rank_high[clip], rscore[clip])

    def _body_error(self, motion, S, f):
        """Mean body distance to the reference moved to the robot's place and heading (fused SoA FK)."""
        rp, rR, rv, rw, rq, rqd = motion.ref_state(f)
        rpc = [rp[..., k] for k in range(3)]
        rRc = [rR[..., i, j] for i in range(3) for j in range(3)]
        rvc = [rv[..., k] for k in range(3)]
        rwc = [rw[..., k] for k in range(3)]
        ref_P, _, _, _ = self.mdp.kin.forward_soa(rpc, rRc, rvc, rwc, lambda j: rq[..., j], lambda j: rqd[..., j])

        p, R, v, w, q, qd = S
        pc, vc, wc = [p[..., k] for k in range(3)], [v[..., k] for k in range(3)], [w[..., k] for k in range(3)]
        Rc = [R[..., i, j] for i in range(3) for j in range(3)]
        P, _, _, _ = self.mdp.kin.forward_soa(pc, Rc, vc, wc, lambda j: q[..., j], lambda j: qd[..., j])

        fx = Rc[0] * rRc[0] + Rc[1] * rRc[1] + Rc[2] * rRc[2]
        fy = Rc[3] * rRc[0] + Rc[4] * rRc[1] + Rc[5] * rRc[2]
        n = jnp.sqrt(fx * fx + fy * fy + 1e-9)
        cs, sn = fx / n, fy / n
        e_pos = None
        for i in self.mdp.kin.tracked_idx:
            d0, d1, d2 = ref_P[i][0] - rpc[0], ref_P[i][1] - rpc[1], ref_P[i][2] - rpc[2]
            e0 = pc[0] + (cs * d0 - sn * d1) - P[i][0]
            e1 = pc[1] + (sn * d0 + cs * d1) - P[i][1]
            e2 = rpc[2] + d2 - P[i][2]
            term = e0 * e0 + e1 * e1 + e2 * e2
            e_pos = term if e_pos is None else e_pos + term
        return jnp.sqrt(e_pos / jnp.float32(len(self.mdp.kin.tracked_idx)))

    def _play(self, motion, start_q, queue, networks):
        pi, pi_b, wm, wm_b = networks
        dec, wm = nets.mlp_pack(pi["dec"]), {**wm, "net": nets.mlp_pack(wm["net"])}
        depth, W, _ = queue.shape
        J, H, lanes = self.mdp.J, self.cfg.hist, jnp.arange(W)
        xi_n = jnp.broadcast_to(self.xi_n, (W, len(self.xi_n)))

        def observe(S, a, ref_R):
            """MDP.obs without joint offsets, from a reference rotation that is already at hand."""
            _, R, _, w, q, qd = S
            o = jnp.concatenate((q - self.mdp.default_q, qd, mv3(tr3(R), w), -R[..., 2, :], a, self.mdp.rel_ori(R, ref_R)), -1)
            return nets.rn_apply(pi_b["obs_norm"], o).astype(nets.BF16)  # as the policy reads it

        def refill(c):
            """Lanes whose window is over start the next window of their queue."""
            over = c["done"]
            k = jnp.minimum(c["k"] + over, depth - 1)
            first, last = jnp.moveaxis(queue[k, lanes], -1, 0)
            f0 = jnp.maximum(first, 0)
            p, R, v, w, q, qd = motion.ref_state(f0)
            clip = motion.clip_id[f0]
            q = jnp.where((f0 == motion.clip_start[clip])[:, None], start_q[clip], jnp.clip(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi))
            S0 = (p, R, v, w, q, qd)
            o = observe(S0, jnp.zeros((W, J)), R)
            new = {"S": S0, "hist": jnp.broadcast_to(o[:, None], c["hist"].shape), "f": f0}
            pick = lambda n, x: jnp.where(over.reshape((W,) + (1,) * (x.ndim - 1)), n, x)  # noqa: E731
            return {**jax.tree.map(pick, new, {n: c[n] for n in new}), "k": k, "end": last, "done": over & (first < 0)}

        def step(c, x):
            i, goal, z = x
            past = jax.lax.dynamic_slice_in_dim(c["hist"], i, H, 1).reshape(W, -1)
            a = nets.mlp_apply(dec, jnp.concatenate((z, past), -1), nets.PI_ACT) + nets._ref_prior(goal, self.ref, J)
            S = nets.wm_step(wm, wm_b, c["S"], a, xi_n, CONTROL_DT, strapdown=bool(self.cfg.wm_strapdown))
            f = jnp.minimum(c["f"] + 1, jnp.maximum(c["end"], 0))
            rp, rR = motion.ref_state(f)[:2]
            m = jnp.maximum(jnp.abs(rp[:, 2] - S[0][:, 2]) / TERM_HEIGHT, jnp.abs(rR[:, 2, 2] - S[1][:, 2, 2]) / TERM_TILT)
            ok = m <= 1.0  # False for a state that is not finite
            out = (jnp.where(c["done"], 0.0, jnp.where(ok, m, 1.0)), motion.frame_bin[f])
            hist = jax.lax.dynamic_update_slice_in_dim(c["hist"], observe(S, a, rR)[:, None], H + i, 1)
            return {**c, "S": S, "hist": hist, "f": f, "done": c["done"] | ~ok | (f >= c["end"])}, out

        def group(state):
            c, margin, body, total, count = state
            c = refill(c)
            idle = c["done"]
            goal = motion.goal_window(c["f"], GROUP - 1, self.cfg.goal_frames)[0]
            z = nets.pi_encode(pi, pi_b, goal).astype(nets.BF16)
            c = {**c, "hist": jnp.pad(c["hist"], ((0, 0), (0, GROUP), (0, 0)))}  # room for the observations of the group
            c, (m, b) = jax.lax.scan(step, c, (jnp.arange(GROUP), goal, z))
            c = {**c, "hist": c["hist"][:, GROUP:]}
            on = ~(c["done"] | idle)
            e, b_e = jnp.where(on, self._body_error(motion, c["S"], c["f"]), 0.0), b[-1]
            return c, margin.at[b].max(m, mode="drop"), body.at[b_e].max(e, mode="drop"), total.at[b_e].add(e, mode="drop"), count.at[b_e].add(on, mode="drop")

        zero = jnp.zeros((W, 13 + 2 * J)).at[:, 3].set(1.0)
        c = {"S": unflatten_state(zero), "hist": jnp.zeros((W, H, self.mdp.obs_dim), nets.BF16), "f": jnp.zeros(W, jnp.int32),
             "k": jnp.full(W, -1), "end": jnp.zeros(W, jnp.int32), "done": jnp.ones(W, bool)}  # fmt: skip
        more = lambda s: ~(s[0]["done"] & (queue[jnp.minimum(s[0]["k"] + 1, depth - 1), lanes, 0] < 0)).all()  # noqa: E731
        return jax.lax.while_loop(more, group, (c, *jnp.zeros((4, motion.num_bins))))[1:]
