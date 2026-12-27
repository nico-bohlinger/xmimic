"""CPU test of --pi_fall_share: the imagination starts before real falls, against brute force on random ring buffers (seconds).
python tests/test_fall_starts.py, or with pytest."""

import dataclasses
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic.algorithm import XMimic
from xmimic.config import parse_args
from xmimic.fast import FastXMimic, _blend_fall_grads

T, N, H, J, HIST, END = 200, 64, 32, 29, 10, 4500


def ring(size, ptr, seed=0, cuts=0.02):
    """A buffer whose episodes are consistent (frames and episode steps count up, a cut ends the episode); half of the cuts are falls.
    Component 1 of s1 marks a fall."""
    r = np.random.default_rng(seed)
    cut, fall = r.random((T, N)) < cuts, r.random((T, N)) < 0.5
    order = [(ptr - size + a) % T for a in range(size)]  # oldest row first
    f, ep, new = np.zeros((T, N), np.int32), np.zeros((T, N), np.int32), r.integers(0, END + 100, (T, N))
    for e in range(N):
        frame, k = new[0, e], 5  # the oldest episode began before the buffer
        for w in order:
            f[w, e], ep[w, e] = frame, k
            frame, k = (new[w, e], 0) if cut[w, e] else (frame + 1, k + 1)
    s = np.zeros((T, N, 13 + 2 * J), np.float32)
    s[..., 3] = 1
    s1 = s.copy()
    s1[..., 1] = fall
    zero = np.zeros((T, N, J), np.float32)
    buf = {"s": s, "s1": s1, "a": zero, "a_prev": zero, "xi": np.zeros((T, N, 4), np.float32), "f": f, "ep_step": ep, "cut": cut, "ptr": np.int32(ptr % T), "size": np.int32(size)}
    return {k: jnp.asarray(v) for k, v in buf.items()}, order, cut, cut & fall, f


def trainer(**change):
    c = dict(horizon=H, hist=HIST, pi_batch=400, pi_fall_share=0.25, pi_fall_repeat=8.0, hard_slots=0.0, hard_pi_p=0.0, hard_follow_pi=0.0, practice_buf_slots=0.0)
    me = NS(cfg=dataclasses.replace(parse_args([]), **{**c, **change}), real_fall=lambda motion, s1, f: s1[..., 1] > 0.5)
    me.fall_starts = lambda *a, **k: FastXMimic.fall_starts(me, *a, **k)
    return me, NS(clip_id=jnp.zeros(END + 1000, jnp.int32), clip_end=jnp.asarray([END]))


def test_starts_lie_before_real_falls():
    for size, ptr in ((T, 77), (150, 150)):  # a full ring and one that still fills
        buf, order, cut, fell, f = ring(size, ptr)
        falls = int(fell[order].sum())
        for repeat, B in ((8.0, 300), (0.1, 300)):
            me, motion = trainer(pi_fall_repeat=repeat)
            age, env, row, found = map(np.asarray, me.fall_starts(motion, buf, jax.random.PRNGKey(1), B))
            for a, e, w, y in zip(age, env, row, found):
                assert 0 <= a < size and w == order[a] and f[w, e] + H <= END
                if y:  # the first cut after the start is a real fall, 4 to 48 steps later
                    first = next(k for k in range(size - a) if cut[order[a + k], e])
                    assert 4 <= first <= 48 and fell[order[a + first], e], (a, e, first)
            most = min(B, int(np.ceil(repeat * falls)))
            assert 0.5 * most < found.sum() <= most, (found.sum(), most)


def test_without_falls_the_slots_hold_other_states():
    buf, order, _, _, f = ring(T, 77, cuts=0.0)
    me, motion = trainer()
    _, env, row, found = map(np.asarray, me.fall_starts(motion, buf, jax.random.PRNGKey(1), 300))
    assert not found.any() and (f[row, env] + H <= END).all()


def test_batch():
    buf = ring(T, 77)[0]
    for share in (0.0, 0.25):
        me, motion = trainer(pi_fall_share=share)
        start, hist = FastXMimic.sample_valid_starts(me, motion, buf, jax.random.PRNGKey(2), 300)
        assert start["f"].shape == (300,) and hist["s"].shape[:2] == (300, HIST)
        assert (np.asarray(hist["f"][:, -1]) == np.asarray(start["f"])).all() and (np.asarray(start["f"]) + H <= END).all()


def test_fade_and_extra():
    buf, order, cut, fell, _ = ring(T, 77)
    buf["s"] = buf["s"].at[..., 0].set(jnp.arange(T * N, dtype=jnp.float32).reshape(T, N))  # every state knows its place
    age = {w: a for a, w in enumerate(order)}

    def before_falls(start):
        n = 0
        for p in np.asarray(start["s"][:, 0]).astype(int):
            a, e = age[p // N], p % N
            first = next((k for k in range(T - a) if cut[order[a + k], e]), 999)
            n += 4 <= first <= 48 and fell[order[a + first], e]
        return n

    for change, slots in ((dict(pi_fall_share=0.25), 100), (dict(pi_fall_share=0.0, pi_fall_extra=100), 100)):
        me, motion = trainer(**change, pi_fall_fade="1000,300")
        assert me.cfg.fall_slots == slots and me.cfg.pi_rows == 400 + change.get("pi_fall_extra", 0)
        batch = lambda u: FastXMimic.sample_valid_starts(me, motion, buf, jax.random.PRNGKey(2), 300, update=jnp.int32(u))[0]  # noqa: E731
        full, half, none = batch(0), batch(1150), batch(1300)
        np.testing.assert_array_equal(full["s"], batch(1000)["s"])
        np.testing.assert_array_equal(none["s"], batch(9999)["s"])
        rows = lambda a, b: int((np.asarray(a["s"][:, 0]) != np.asarray(b["s"][:, 0])).sum())  # noqa: E731
        assert 0.8 * slots < rows(full, none) <= slots and 0.4 * slots - 5 < rows(half, none) <= slots // 2
        assert before_falls(full) > before_falls(half) > before_falls(none)
        assert full["f"].shape == (300,) and (np.asarray(none["f"]) + H <= END).all()
        try:
            FastXMimic.sample_valid_starts(me, motion, buf, jax.random.PRNGKey(2), 300)
        except ValueError:
            continue
        raise AssertionError("a fade without the update number was accepted")


def test_grad_ratio_layout_and_blend():
    # 1. sample_valid_starts keeps all Bf fall rows at [-Bf:]
    buf, order, cut, fell, _ = ring(T, 77)
    buf["s"] = buf["s"].at[..., 0].set(jnp.arange(T * N, dtype=jnp.float32).reshape(T, N))
    age = {w: a for a, w in enumerate(order)}
    me, motion = trainer(pi_batch=400, pi_fall_share=0.0, pi_fall_extra=100, pi_fall_grad_ratio=0.3, pi_ref_share=0.25)
    start, _ = FastXMimic.sample_valid_starts(me, motion, buf, jax.random.PRNGKey(3), 400)
    tail_pos = np.asarray(start["s"][-100:, 0]).astype(int)
    in_fall = 0
    for p in tail_pos:
        a, e = age[p // N], p % N
        first = next((k for k in range(T - a) if cut[order[a + k], e]), 999)
        in_fall += 4 <= first <= 48 and fell[order[a + first], e]
    assert in_fall > 80, f"expected fall rows in tail [-Bf:], got {in_fall}/100"

    # 2. sample_policy_batch keeps fall rows at [-Bf:] even with pi_ref_share=0.25
    def fake_ref(m, p, k, xi, h):
        n = xi.shape[0]
        return {
            "s": jnp.full((n, 13 + 2 * J), -1.0, jnp.float32),
            "a_prev": jnp.zeros((n, J), jnp.float32),
            "xi": jnp.zeros((n, 4), jnp.float32),
            "f": jnp.zeros((n,), jnp.int32),
        }

    me.sim = NS(reference_starts=fake_ref)
    me.mdp = NS(
        obs=lambda m, S, ap, xi, f: jnp.zeros(f.shape + (10,), jnp.float32),
        add_noise=lambda k, x: x,
    )
    me.sample_valid_starts = lambda *a, **kw: FastXMimic.sample_valid_starts(me, *a, **kw)
    st_full, _ = XMimic.sample_policy_batch(me, {"motion": motion}, buf, jax.random.PRNGKey(5), practice={"dummy": 1})
    assert st_full["f"].shape == (500,)
    assert (np.asarray(st_full["s"][300:400, 0]) == -1.0).all(), "reference rows should sit in [300:400]"
    assert (np.asarray(st_full["s"][400:, 0]) >= 0.0).all(), "fall rows should stay at [400:500]"

    # 3. _blend_fall_grads scales ||g_comb - g_n|| / ||g_n|| == 0.3 and guards NaN in g_f
    g_n = {"w": jnp.array([[3.0, 4.0], [0.0, 0.0]], jnp.float32), "b": jnp.array([0.0], jnp.float32)}
    g_f = {"w": jnp.array([[0.0, 0.0], [10.0, 0.0]], jnp.float32), "b": jnp.array([0.0], jnp.float32)}
    g_c = _blend_fall_grads(g_n, g_f, 0.3)
    norm_fn = lambda t: float(jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree.leaves(t))))  # noqa: E731
    diff = jax.tree.map(lambda a, b: a - b, g_c, g_n)
    assert abs(norm_fn(diff) / norm_fn(g_n) - 0.3) < 1e-5
    g_zero = _blend_fall_grads(g_n, g_f, 0.0)
    np.testing.assert_array_equal(np.asarray(g_zero["w"]), np.asarray(g_n["w"]))
    g_nan = {"w": jnp.array([[jnp.nan, 1.0], [1.0, 1.0]], jnp.float32), "b": jnp.array([0.0], jnp.float32)}
    g_safe = _blend_fall_grads(g_n, g_nan, 0.3)
    assert np.isfinite(np.asarray(g_safe["w"])).all()
    np.testing.assert_array_equal(np.asarray(g_safe["w"]), np.asarray(g_n["w"]))


def test_flags():
    assert parse_args([]).pi_fall_share == 0.0 and parse_args([]).pi_rows == parse_args([]).pi_batch and parse_args([]).fall_slots == 0
    c = parse_args(["--layout", "AWLL", "--pi_batch", "1024", "--pi_fall_extra", "128", "--pi_fall_fade", "1050,300"])
    assert (c.pi_rows, c.fall_slots, c.fall_fade()) == (1152, 128, (1050, 300))
    c2 = parse_args(["--layout", "AWLL", "--pi_batch", "1024", "--pi_fall_extra", "128", "--pi_fall_grad_ratio", "0.3", "--pi_ref_share", "0.25"])
    assert c2.pi_fall_grad_ratio == 0.3
    assert parse_args(["--layout", "AWLL", "--pi_fall_share", "0.125"]).pi_fall_share == 0.125
    for bad in (["--layout", "AWL", "--pi_fall_share", "0.125"], ["--pi_fall_share", "0.6"], ["--pi_fall_share", "-0.1"], ["--pi_fall_share", "nan"], ["--pi_fall_share", "0.1", "--pi_fall_repeat", "0"],
                ["--pi_fall_extra", "-1"], ["--layout", "AWL", "--pi_fall_extra", "128"], ["--pi_fall_fade", "1050,300"],
                ["--pi_fall_grad_ratio", "0.3"], ["--pi_fall_extra", "128", "--pi_fall_grad_ratio", "-0.1"],
                ["--pi_fall_extra", "128", "--pi_fall_grad_ratio", "nan"], ["--pi_fall_extra", "128", "--pi_fall_grad_ratio", "inf"],
                ["--layout", "AWL", "--pi_fall_extra", "128", "--pi_fall_grad_ratio", "0.3"],
                ["--layout", "AWLL", "--pi_batch", "103", "--pi_fall_share", "0.5", "--pi_ref_share", "0.5", "--pi_fall_grad_ratio", "0.3"],
                *(["--pi_fall_extra", "128", f"--pi_fall_fade={v}"] for v in ("1050", "a,b", "-1,300", "1050,0", "1,2,3"))):
        try:
            parse_args(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    for name, test in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        test()
        print("ok", name)
