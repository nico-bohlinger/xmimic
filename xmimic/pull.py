"""Two ways to look further than the gradient does, for places where the policy falls in every play: --pi_offset_share and --pi_pull.

--pi_offset_share: random offsets on the actions of some imagined rollouts, each held for some steps (noise that is new in every step averages out). The gradient goes through the whole rollout as always.

--pi_pull: search a way out where the policy falls, and pull the policy towards it.

The imagined rollouts of the policy update show where the policy falls for sure. The gradient through such a rollout only knows small changes of the action, and a movement that holds can lie further away than that. So from a few of these starts
random offsets on the action, each held for some steps, run through the world model, forward only. If one of them stays up, the policy's action is pulled towards the actions of the best one, along the states of that rollout. Where the policy holds,
nothing happens and nothing is computed."""

from __future__ import annotations

import copy

import jax
import jax.numpy as jnp

from . import nets
from .mdp import TERM_HEIGHT, TERM_TILT, flatten_state, unflatten_state

BLOCKS, LENGTHS = 3, (8, 12, 16)  # one offset per block, all blocks of a rollout equally long, then the policy alone
STEPS = BLOCKS * max(LENGTHS)
WINDOW = (30, 90)  # --pi_pull_where 0: control steps before the fall that the pass in the real simulator saw
START_MARGIN = 0.5  # --pi_pull_where 1: a start that is already further off than this share of the limits of a fall does not count


def held(key, n: int, steps: int, size: float, J: int):
    """Offsets (steps, n, J), and the number of steps they last in each rollout."""
    k_o, k_h = jax.random.split(key)
    o, h = size * jax.random.normal(k_o, (n, BLOCKS, J)), jnp.asarray(LENGTHS)[jax.random.randint(k_h, (n,), 0, len(LENGTHS))]
    b = jnp.arange(steps)[:, None] // h[None]
    return jnp.where((b < BLOCKS)[..., None], o[jnp.arange(n)[None], jnp.minimum(b, BLOCKS - 1)], 0.0), BLOCKS * h


def with_offsets(xm, carry, motion, start, key):
    """The trainer whose imagined actions carry held offsets, on a share of the rollouts."""
    c, (off, q0, alpha, *more) = xm.cfg, xm.ref
    k_o, k_w = jax.random.split(key)
    n, one = len(start["f"]), copy.copy(xm)
    use = jax.random.uniform(k_w, (n,)) < c.pi_offset_share
    if c.pi_offset_where == 0:
        p = carry["env"]["practice"]
        use &= ((motion.clip_id[start["f"]][:, None] == p["real_clips"][None]) & (jnp.diff(p["real_cdf"], prepend=0.0) > 0)).any(1) & (p["real_share"] > 0)
    one.ref = (off, q0 - alpha * jnp.where(use[:, None], held(k_o, n, c.horizon, c.pi_offset_size, xm.J)[0], 0.0), alpha, *more)  # action = network + (goal - q0) / alpha
    return one


def before_fall(practice, motion, f):
    """Whether frame f lies in the window before a fall on the list of --practice_real_at. Near misses on that list have a smaller weight and do not count."""
    clip = motion.clip_id[f]
    w = jnp.diff(practice["real_cdf"], prepend=0.0)
    fell = (clip[:, None] == practice["real_clips"][None]) & (w > 0.5 * w.max())
    left = practice["real_fall"][jnp.argmax(fell, 1)] - (f - motion.clip_start[clip])
    return fell.any(1) & (left >= WINDOW[0]) & (left <= WINDOW[1]) & (practice["real_share"] > 0)


def near_reference(motion, start):
    """Whether a start is still close to the reference in height and tilt, so that a fall from it is the policy's own."""
    S, (p, R) = unflatten_state(start["s"]), motion.ref_root(start["f"])
    return jnp.maximum(jnp.abs(p[..., 2] - S[0][..., 2]) / TERM_HEIGHT, jnp.abs(R[..., 2, 2] - S[1][..., 2, 2]) / TERM_TILT) < START_MARGIN


def candidates(xm, carry, motion, start, surv):
    """The rollouts of the update from which a way out is searched: those that fall, by --pi_pull_where only before a fall of the pass, or anywhere."""
    where = near_reference(motion, start) if xm.cfg.pi_pull_where else before_fall(carry["env"]["practice"], motion, start["f"])
    return where & (surv < 0.5)


def pull_grads(xm, carry, motion, start, hist, aux, key, size=None):
    """(gradient of the pull, {searched, pulled}: numbers of starts). ``aux``: the imagined rollouts of the update. ``size``: norm of the ordinary gradient, for --pi_pull_cap."""
    c, mdp, J = xm.cfg, xm.mdp, xm.J
    H, n, m = c.horizon, c.pi_pull_starts, c.pi_pull_tries
    k_r, k_o = jax.random.split(key)
    lost = candidates(xm, carry, motion, start, aux["surv"])
    top, rows = jax.lax.top_k(lost + 0.5 * jax.random.uniform(k_r, lost.shape), n)

    def search(pi):
        pi_b, N = carry["pi_b"], n * m
        many = lambda x: jnp.repeat(x, m, -2 if x.ndim > 1 else -1)  # noqa: E731
        e = jax.tree.map(lambda x: jnp.repeat(x[rows], m, 0), start)
        goal, F = aux["G_all"][:, rows], aux["F_all"][:, rows]  # (H + 1, n, ..)
        z, prior = nets.pi_encode(pi, pi_b, goal[:H]), nets._ref_prior(goal[:H], xm.ref, J)  # the same for all tries of a start
        F1, xi_n = jnp.repeat(F, m, 1)[1:], xm.layout.normalize(e["xi"])
        offs, lasts = held(k_o, N, H, c.pi_pull_size, J)
        offs = jnp.where((jnp.arange(N) % m == 0)[None, :, None], 0.0, offs)  # the first one is the policy alone
        norm = lambda o: nets.rn_apply(pi_b["obs_norm"], o)  # noqa: E731
        h0 = jnp.repeat(hist[rows], m, 0)

        def step(x, t):
            S, h = x
            z, prior, o, f1 = t
            a = xm._mlp(pi["dec"], jnp.concatenate((many(z), h), -1), nets.PI_ACT)[0] + many(prior) + o
            S = xm._wm_step(carry["wm"], carry["wm_b"], S, a, xi_n)[0]
            new = mdp.obs(motion, S, a, e["xi"], f1)
            return (S, jnp.concatenate((h[:, new.shape[-1] :], norm(new)), -1)), (flatten_state(S), a, new)

        _, (X, A, O) = jax.lax.scan(step, (unflatten_state(e["s"]), norm(h0).reshape(N, -1)), (z, prior, offs, F1))
        flat = lambda x: x.reshape(-1, *x.shape[2:])  # noqa: E731
        S = unflatten_state(flat(X))
        down = (mdp.termination(motion, S, flat(F1)) | ~jnp.isfinite(flat(X)).all(-1)).reshape(H, N)
        r = mdp.reward(motion, S, flat(F1), flat(A), flat(jnp.concatenate((e["a_prev"][None], A[:-1])))).reshape(H, N)
        up = jnp.cumsum(down, 0) == 0
        end = jnp.concatenate((mdp.critic_features(motion, unflatten_state(X[-1]), F1[-1], xi_n), many(goal[H])), -1)
        G = (jnp.where(up, jnp.nan_to_num(r), 0.0) * c.gamma ** jnp.arange(H)[:, None]).sum(0) + c.gamma**H * xm._critic_apply(carry["critic"], nets.rn_apply(carry["critic_b"]["norm"], end))
        up, G = up[-1].reshape(n, m), G.reshape(n, m)
        use = (top >= 1) & ~up[:, 0] & up.any(1)
        w = jnp.arange(n) * m + jnp.argmax(jnp.where(up, G, -jnp.inf), 1)
        seen = jnp.concatenate((h0[w].swapaxes(0, 1), O[: STEPS - 1, w]))
        hists, target = jnp.stack([seen[t : t + c.hist] for t in range(STEPS)]).swapaxes(1, 2).reshape(STEPS * n, c.hist, -1), flat(A[:STEPS, w])
        some = jnp.tile(use, STEPS)[:, None]  # a rollout that blew up must not reach the gradient, not even with weight 0
        hists, target = jnp.where(some[..., None], hists, 0.0), jnp.where(some, target, 0.0)
        weight = (((jnp.arange(STEPS)[:, None] < lasts[w]) & use) / lasts[w]).reshape(-1) / n  # a start without a way out counts as zero
        loss = lambda p: c.pi_pull * (weight * ((nets.pi_apply(p, pi_b, hists, flat(goal[:STEPS]), xm.ref) - target) ** 2).mean(-1)).sum()  # noqa: E731
        return jax.grad(loss)(pi), use.sum().astype(jnp.int32)

    g, pulled = jax.lax.cond(lost.any(), search, lambda pi: (jax.tree.map(jnp.zeros_like, pi), jnp.int32(0)), carry["pi"])
    if c.pi_pull_cap > 0.0:
        own = jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(g)))
        g = jax.tree.map(lambda x: x * jnp.minimum(1.0, c.pi_pull_cap * size / jnp.maximum(own, 1e-9)), g)
    return g, {"searched": jnp.minimum(lost.sum(), n), "pulled": pulled}
