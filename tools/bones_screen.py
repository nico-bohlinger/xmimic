"""World-model screening: the whole motion library played under the evaluator's protocol inside the learned world model.

Clips are cut into windows of ``segment`` frames. A window starts ``runup`` frames early, exactly on the reference with a
repeated first observation and nominal physics, and the deterministic policy acts on the world model's states until the
window ends or the robot falls. Every rollout lane owns a queue of windows and starts its next one by itself, so a pass is
a single compiled loop without host round trips, and several GPUs split the library without talking to each other.

A pass returns two numbers per reset bin (one second of a clip): the peak termination margin (height or tilt error in units
of the termination threshold; 1 is a fall) and the peak body position error in metres. ``clip_score`` turns them into the
risk of every clip.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import heapq
import os

import jax
import jax.numpy as jnp
import numpy as np

from xmimic import nets
from xmimic.mdp import TERM_HEIGHT, TERM_TILT, unflatten_state
from xmimic.motion import CONTROL_DT, GOAL_Q_OFFSET
from xmimic.rot import mm3, mv3, tr3, yaw_mat

GROUP = 4  # control steps between two refills of the lanes and between two samples of the body error
BODY_SCALE = 0.25  # body error (m) that counts as much as a fall


def windows(clip_start, clip_end, segment: int, runup: int):
    """(first frame, last frame) of every window. The first window of a clip has no run-up: the evaluator starts there."""
    start, frames = np.asarray(clip_start, np.int64), np.asarray(clip_end, np.int64) - clip_start + 1
    pieces = -(-frames // segment)
    clip = np.repeat(np.arange(len(start)), pieces)
    k = np.arange(len(clip)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    first = start[clip] + np.maximum(k * segment - runup, 0)
    last = start[clip] + np.minimum((k + 1) * segment, frames[clip]) - 1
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


def canonical_clips(names, clip_start, clip_end, bin_clip):
    """Identify mirrored duplicate clips (``X_M`` matching canonical twin ``X`` with equal length & bin count).

    Returns ``(keep_clip_bool, dst_bins, src_bins)`` so screening only canonical clips can mirror-copy all bins back.
    """
    from xmimic.practice import twins

    tw = twins(list(names))
    cs = np.asarray(clip_start, np.int64)
    ce = np.asarray(clip_end, np.int64)
    bc = np.asarray(bin_clip, np.int32)
    n_clips = len(cs)
    counts = np.bincount(bc, minlength=n_clips)
    offsets = np.cumsum(counts) - counts
    keep = np.ones(n_clips, dtype=bool)
    dst_parts, src_parts = [], []
    for i in range(n_clips):
        t = int(tw[i])
        if t != i and tw[t] == t and (ce[i] - cs[i]) == (ce[t] - cs[t]) and counts[i] == counts[t]:
            keep[i] = False
            dst_parts.append(np.arange(offsets[i], offsets[i] + counts[i], dtype=np.int32))
            src_parts.append(np.arange(offsets[t], offsets[t] + counts[t], dtype=np.int32))
    if dst_parts:
        return keep, np.concatenate(dst_parts), np.concatenate(src_parts)
    return keep, np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)


def clip_score(bin_clip, margin, body):
    """Risk of every clip: its peak termination margin plus its peak body error in units of BODY_SCALE."""
    first = np.flatnonzero(np.diff(np.asarray(bin_clip), prepend=-1))
    return np.maximum.reduceat(np.asarray(margin), first) + np.maximum.reduceat(np.asarray(body), first) / BODY_SCALE


def clip_worst_offset(bin_clip, bin_start, clip_start, margin, body):
    """Per-clip relative frame offset (bin_start[worst_bin] - clip_start[clip]) where worst_bin maximizes risk."""
    bc = np.asarray(bin_clip, np.int32)
    bs = np.asarray(bin_start, np.int64)
    cs = np.asarray(clip_start, np.int64)
    score = np.asarray(margin, np.float32) + np.asarray(body, np.float32) / BODY_SCALE
    first = np.flatnonzero(np.diff(bc, prepend=-1))
    out = np.zeros(len(cs), dtype=np.int32)
    if len(first) == 0:
        return out
    counts = np.diff(np.append(first, len(score)))
    max_sc = np.maximum.reduceat(score, first)
    is_best = score >= np.repeat(max_sc, counts)
    n = len(score)
    wb = np.minimum.reduceat(np.where(is_best, np.arange(n, dtype=np.int32), n), first)
    clips = bc[first]
    out[clips] = (bs[wb] - cs[clips]).astype(np.int32)
    return out


class Screen:
    def __init__(self, motion, mdp, layout, cfg, ref, width: int = 32768, segment: int = 500, runup: int = 100, devices=None):
        """``ref`` = (default joint positions, action scale). ``width`` lanes per device."""
        self.mdp, self.cfg, self.ref = mdp, cfg, (GOAL_Q_OFFSET, *ref)
        cs, ce = np.asarray(motion.clip_start), np.asarray(motion.clip_end)
        self.mirror_copy = (np.zeros((0,), np.int32), np.zeros((0,), np.int32))
        if getattr(cfg, "pi_sym", 0) and getattr(cfg, "wm_sym", 0) and os.environ.get("XMIMIC_SCREEN_SYM", "1") != "0":
            keep, dst_b, src_b = canonical_clips(motion.names, cs, ce, motion.bin_clip)
            cs, ce = cs[keep], ce[keep]
            self.mirror_copy = (dst_b, src_b)
        win = windows(cs, ce, segment, runup)
        win = win[np.argsort(win[:, 0] - win[:, 1], kind="stable")]  # longest first: the devices get equal shares
        devices = devices or [next(iter(motion.clip_start.devices()))]
        self.shards = [jax.device_put((motion, queues(win[i :: len(devices)], min(width, -(-len(win) // len(devices))))), d) for i, d in enumerate(devices)]
        nominal = np.zeros(layout.dim, np.float32)
        nominal[layout.friction] = 1.0  # the evaluator's friction, no joint or mass offsets
        self.xi_n = layout.normalize(nominal)
        self._pass = jax.jit(self._play)

    def __call__(self, pi, pi_b, wm, wm_b):
        """Reduce per-bin maxima across independent device queues."""
        def run(shard):
            motion, queue = shard
            networks = jax.device_put((pi, pi_b, wm, wm_b), next(iter(queue.devices())))
            return jax.device_get(self._pass(motion, queue, networks))

        if len(self.shards) == 1:
            margin, body = run(self.shards[0])
        else:
            # XLA can block the dispatch thread on a data-dependent while loop's predicate.
            # Let every GPU advance its own queue, including its final copy to the host.
            with ThreadPoolExecutor(max_workers=len(self.shards)) as workers:
                parts = list(workers.map(run, self.shards))
            margin, body = tuple(np.maximum.reduce(values) for values in zip(*parts))
        dst_b, src_b = getattr(self, "mirror_copy", ((), ()))
        if len(dst_b) > 0:
            margin = np.array(margin, copy=True)
            body = np.array(body, copy=True)
            margin[dst_b] = margin[src_b]
            body[dst_b] = body[src_b]
        return margin, body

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

    def _play(self, motion, queue, networks):
        pi, pi_b, wm, wm_b = networks
        depth, W, _ = queue.shape
        J, lanes = self.mdp.J, jnp.arange(W)
        xi_n = jnp.broadcast_to(self.xi_n, (W, len(self.xi_n)))

        def observe(S, a, ref_R):
            """MDP.obs without joint offsets, from a reference rotation that is already at hand."""
            _, R, _, w, q, qd = S
            return jnp.concatenate((q - self.mdp.default_q, qd, mv3(tr3(R), w), -R[..., 2, :], a, self.mdp.rel_ori(R, ref_R)), -1)

        def refill(c):
            """Lanes whose window is over start the next window of their queue."""
            over = c["done"]
            k = jnp.minimum(c["k"] + over, depth - 1)
            first, last = jnp.moveaxis(queue[k, lanes], -1, 0)
            f0 = jnp.maximum(first, 0)
            p, R, v, w, q, qd = motion.ref_state(f0)
            S0 = (p, R, v, w, jnp.clip(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi), qd)
            o = observe(S0, jnp.zeros((W, J)), R)
            new = {"S": S0, "hist": jnp.broadcast_to(o[:, None], c["hist"].shape), "f": f0}
            pick = lambda n, x: jnp.where(over.reshape((W,) + (1,) * (x.ndim - 1)), n, x)  # noqa: E731
            return {**jax.tree.map(pick, new, {n: c[n] for n in new}), "k": k, "end": last, "done": over & (first < 0)}

        def step(c, _):
            a = nets.pi_apply(pi, pi_b, c["hist"], motion.goal(c["f"], self.cfg.goal_frames), self.ref)
            S = nets.wm_step(wm, wm_b, c["S"], a, xi_n, CONTROL_DT, strapdown=bool(self.cfg.wm_strapdown))
            f = jnp.minimum(c["f"] + 1, jnp.maximum(c["end"], 0))
            rp, rR = motion.ref_state(f)[:2]
            m = jnp.maximum(jnp.abs(rp[:, 2] - S[0][:, 2]) / TERM_HEIGHT, jnp.abs(rR[:, 2, 2] - S[1][:, 2, 2]) / TERM_TILT)
            ok = m <= 1.0  # False for a state that is not finite
            out = (jnp.where(c["done"], 0.0, jnp.where(ok, m, 1.0)), motion.frame_bin[f])
            hist = jnp.concatenate((c["hist"][:, 1:], observe(S, a, rR)[:, None]), 1)
            return {**c, "S": S, "hist": hist, "f": f, "done": c["done"] | ~ok | (f >= c["end"])}, out

        def group(state):
            c, margin, body = state
            c = refill(c)
            idle = c["done"]
            c, (m, b) = jax.lax.scan(step, c, None, length=GROUP)
            e = jnp.where(c["done"] | idle, 0.0, self._body_error(motion, c["S"], c["f"]))
            return c, margin.at[b].max(m, mode="drop"), body.at[b[-1]].max(e, mode="drop")

        zero = jnp.zeros((W, 13 + 2 * J)).at[:, 3].set(1.0)
        c = {"S": unflatten_state(zero), "hist": jnp.zeros((W, self.cfg.hist, self.mdp.obs_dim)), "f": jnp.zeros(W, jnp.int32),
             "k": jnp.full(W, -1), "end": jnp.zeros(W, jnp.int32), "done": jnp.ones(W, bool)}  # fmt: skip
        more = lambda s: ~(s[0]["done"] & (queue[jnp.minimum(s[0]["k"] + 1, depth - 1), lanes, 0] < 0)).all()  # noqa: E731
        _, margin, body = jax.lax.while_loop(more, group, (c, jnp.zeros(motion.num_bins), jnp.zeros(motion.num_bins)))
        return margin, body
