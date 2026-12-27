"""Fixed-size replay buffer on the device, laid out (time, world): a port of blinkmimic/buffer.py in its --graph_early form
(fill level and write head live on the device; uniform draws are scaled by the fill level, so nothing syncs with the host).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

FIELDS = ("s", "s1", "a", "a_prev", "xi", "f", "ep_step", "cut")


def init(T: int, N: int, sdim: int, J: int, xi_dim: int, extra: dict | None = None):
    """An empty buffer of T steps for N worlds: states before and after, action, previous action, sim context, reference
    frame, episode step and the episode-cut flag of every transition. Optional ``extra`` maps field -> (shape, dtype)."""
    z = lambda *shape, dt=jnp.float32: jnp.zeros((T, N) + shape, dt)  # noqa: E731
    buf = {"s": z(sdim), "s1": z(sdim), "a": z(J), "a_prev": z(J), "xi": z(xi_dim), "f": z(dt=jnp.int32),
           "ep_step": z(dt=jnp.int32), "cut": z(dt=bool), "ptr": jnp.zeros((), jnp.int32), "size": jnp.zeros((), jnp.int32)}  # fmt: skip
    if extra:
        for k, (sh, dt) in extra.items():
            buf[k] = jnp.zeros((T, N) + sh, dt)
    return buf


def add(buf, tr):
    """Write one step of transitions (all worlds) at the write head."""
    T = buf["s"].shape[0]
    ptr = buf["ptr"]
    out = {k: jax.lax.dynamic_update_index_in_dim(buf[k], tr[k].astype(buf[k].dtype), ptr, 0) for k in buf if k not in ("ptr", "size")}
    return {**out, "ptr": (ptr + 1) % T, "size": jnp.minimum(buf["size"] + 1, T)}


def _row(buf, age):
    """Buffer row of the transition ``age`` steps after the oldest one."""
    T = buf["s"].shape[0]
    return (buf["ptr"] - buf["size"] + age) % T


def _uniform_int(key, n, B):
    """B integers uniform in [0, n) for a traced n."""
    return jnp.minimum((jax.random.uniform(key, (B,)) * n).astype(jnp.int32), n - 1)


def sample_windows(buf, key, B: int, k: int, include_f: bool = False, low_share: float = 0.0, far_share: float = 0.0, far=None):
    """B windows of k consecutive steps (B, k, ...) for the world-model loss, and their mask: step j counts while no
    episode cut happened in steps 0..j-1. A window prefers, with chance ``low_share``, the first of 32 draws whose root is
    below 0.5 m at the start, and with chance ``far_share`` the first of them for which ``far(states, frames)`` holds at the start."""
    kt, ke = jax.random.split(key)
    N = buf["s"].shape[1]
    if low_share > 0 or far_share > 0:
        t0, env = _uniform_int(kt, buf["size"] - k + 1, 32 * B).reshape(B, 32), jax.random.randint(ke, (B, 32), 0, N)
        low = buf["s"][_row(buf, t0), env, 2] < 0.5
        u = jax.random.uniform(jax.random.fold_in(ke, 1), (B,))
        pick = jnp.where(u < low_share, jnp.argmax(low, 1), 0)
        if far_share > 0:  # the two shares take different windows
            at = _row(buf, t0), env
            pick = jnp.where(u >= 1 - far_share, jnp.argmax(far(buf["s"][at], buf["f"][at]), 1), pick)
        t0, env = t0[jnp.arange(B), pick], env[jnp.arange(B), pick]
    else:
        t0 = _uniform_int(kt, buf["size"] - k + 1, B)
        env = jax.random.randint(ke, (B,), 0, N)
    rows = _row(buf, t0[:, None] + jnp.arange(k))
    e = env[:, None]
    fkeys = ("s", "s1", "a", "a_prev", "xi", "cut") + (("f",) if include_f else ())
    out = {name: buf[name][rows, e] for name in fkeys}
    d = out["cut"].astype(jnp.float32)
    out["mask"] = jnp.cumprod(jnp.concatenate((jnp.ones((B, 1)), 1 - d[:, :-1]), -1), -1)
    return out


def before_height_deficit(buf, motion, key, age, world, horizon, lead, share: float = 0.0):
    """Look for a 6 cm height deficit in ordinary replay slots (share>0 or default 1/32).

    Draw up to 128 candidates per slot. If none qualifies, keep the ordinary start.
    Rewinding stays inside both the episode and the part of it still in the buffer.
    """
    slots = max(1, min(age.shape[0], round(share * age.shape[0]))) if share > 0.0 else age.shape[0] // 32
    if slots == 0:
        return age, world

    kt, ke = jax.random.split(key)
    t = _uniform_int(kt, buf["size"], slots * 128).reshape(slots, 128)
    e = jax.random.randint(ke, t.shape, 0, buf["s"].shape[1])
    row = _row(buf, t)
    f = buf["f"][row, e]
    ok = (t >= lead) & (buf["ep_step"][row, e] >= max(48, lead))
    ok &= f - lead + horizon <= motion.clip_end[motion.clip_id[f]]
    ok &= motion.root_p[f, 2] - buf["s"][row, e, 2] > 0.06
    pick = jnp.arange(slots), jnp.argmax(ok, axis=1)
    found = ok[pick]

    def replace(x, candidate):
        return jnp.concatenate((jnp.where(found, candidate, x[:slots]), x[slots:]))

    return replace(age, t[pick] - lead), replace(world, e[pick])


def sample_starts(buf, key, B: int, hist: int):
    """B imagination start points and the rows of their observation history (oldest first). The history stays inside the
    start's episode and inside the buffer (earlier entries repeat the episode's first step)."""
    ka, ke = jax.random.split(key)
    N = buf["s"].shape[1]
    age = _uniform_int(ka, buf["size"], B)
    env = jax.random.randint(ke, (B,), 0, N)
    row = _row(buf, age)
    ep_step = buf["ep_step"][row, env]
    back = jnp.arange(hist - 1, -1, -1)
    back = jnp.minimum(back[None, :], ep_step[:, None])
    back = jnp.minimum(back, age[:, None])
    hrows = _row(buf, age[:, None] - back)
    henv = env[:, None]
    skeys = ("s", "a_prev", "xi", "f") + tuple(k for k in ("a_prev2", "delay_sub") if k in buf)
    start = {k: buf[k][row, env] for k in skeys}
    hist_d = {k: buf[k][hrows, henv] for k in ("s", "a_prev", "xi", "f")}
    return start, hist_d
