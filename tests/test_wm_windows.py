"""python tests/test_wm_windows.py: --wm_low_share shifts the starts of the world model's windows to the ground, --wm_far_share to states far from the reference, and nothing else changes (CPU)."""

import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic import buffer as rb
from xmimic.config import parse_args
from xmimic.mdp import drifted
from xmimic.rot import mat_to_quat, so3_exp

T, N, K, B = 50, 256, 8, 4096
rng = np.random.default_rng(0)


def buffer(low):
    """A full buffer whose worlds are low for a share ``low`` of them. Every row carries its own address."""
    s = np.zeros((T, N, 13), np.float32)
    s[..., 2] = np.where(rng.random(N) < low, 0.3, 0.8)
    s[..., 0], s[..., 1] = np.arange(T)[:, None], np.arange(N)
    z = np.zeros((T, N, 2), np.float32)
    return {**{k: jnp.asarray(z) for k in ("a", "a_prev", "xi")}, "s": jnp.asarray(s), "s1": jnp.asarray(s), "cut": jnp.asarray(rng.random((T, N)) < 0.02),
            "f": jnp.zeros((T, N), jnp.int32), "ptr": jnp.int32(17), "size": jnp.int32(T)}  # fmt: skip


def test_windows():
    for low, share in ((0.1, 0.3), (0.1, 1.0), (0.0, 0.5)):
        buf = buffer(low)
        s = np.asarray(rb.sample_windows(buf, jax.random.PRNGKey(1), B, K, low_share=share)["s"])
        frac = np.mean(np.asarray(buf["s"])[0, :, 2] < 0.5)
        hit = 1 - (1 - frac) ** 32  # one of 32 draws is low
        want, got = share * hit + (1 - share) * frac, np.mean(s[:, 0, 2] < 0.5)
        print(f"low worlds {frac:.3f}, share {share}: {got:.3f} of the windows start low, expected {want:.3f}")
        assert abs(got - want) < 0.03
        assert (s[:, 1:, 1] == s[:, :1, 1]).all(), "a window stays in its world"
        assert ((np.diff(s[..., 0], axis=1) % T) == 1).all(), "and its steps follow each other"
        assert (((s[:, 0, 0] - 17) % T) <= T - K).all(), "and it does not cross the write head"


def test_off():
    """The default draws what it drew before."""
    buf, key = buffer(0.1), jax.random.PRNGKey(2)
    kt, ke = jax.random.split(key)
    t0, env = rb._uniform_int(kt, buf["size"] - K + 1, B), jax.random.randint(ke, (B,), 0, N)
    w = rb.sample_windows(buf, key, B, K)
    assert (w["s"][:, 0, 0] == rb._row(buf, t0)).all() and (w["s"][:, 0, 1] == env).all()


def test_far():
    """Both shares at once: they take different windows."""
    for low, far, share_low, share_far in ((0.1, 0.05, 0.3, 0.3), (0.1, 0.05, 0.0, 1.0), (0.3, 0.0, 0.3, 0.7)):
        buf = buffer(low)
        away = rng.random((T, N)) < far
        buf["f"] = jnp.asarray(away, jnp.int32)
        w = rb.sample_windows(buf, jax.random.PRNGKey(3), B, K, include_f=True, low_share=share_low, far_share=share_far, far=lambda x, f: f == 1)
        s, got = np.asarray(w["s"]), np.mean(np.asarray(w["f"])[:, 0])
        valid = away[(17 + np.arange(T - K + 1)) % T].mean()  # the rows at which a window may start
        want = share_far * (1 - (1 - valid) ** 32) + (1 - share_far) * valid
        lows, is_low = np.mean(np.asarray(buf["s"])[0, :, 2] < 0.5), np.mean(s[:, 0, 2] < 0.5)
        want_low = share_low * (1 - (1 - lows) ** 32) + (1 - share_low) * lows
        print(f"far states {valid:.3f}, shares {share_low} and {share_far}: {got:.3f} of the windows start far, expected {want:.3f}; {is_low:.3f} start low, expected {want_low:.3f}")
        assert abs(got - want) < 0.03 and abs(is_low - want_low) < 0.05
        assert (s[:, 1:, 1] == s[:, :1, 1]).all() and ((np.diff(s[..., 0], axis=1) % T) == 1).all()


def test_drifted():
    """The limits are those of the penalty: .08 m of height, .10 of tilt, whatever the heading and the place."""
    ref = so3_exp(jnp.asarray([[0.3, 0.2, 1.0]] * 6))
    motion = types.SimpleNamespace(root_p=jnp.asarray([[1.0, 2.0, 0.7]] * 6), root_R=ref)
    turn = lambda a: so3_exp(jnp.asarray(a, jnp.float32))  # noqa: E731
    R = jnp.stack((ref[0], ref[0], ref[0], turn([0, 0, 2.0]) @ ref[0], ref[0] @ turn([0.9, 0, 0]), ref[0] @ turn([0.02, 0, 0])))
    p = jnp.asarray([[1, 2, 0.7], [1, 2, 0.77], [1, 2, 0.61], [9, 9, 0.7], [1, 2, 0.7], [1, 2, 0.7]], jnp.float32)
    x = jnp.concatenate((p, mat_to_quat(R), jnp.zeros((6, 6))), -1)
    assert abs(float(R[4, 2, 2] - ref[0, 2, 2])) > 0.10 > abs(float(R[5, 2, 2] - ref[0, 2, 2]))
    np.testing.assert_array_equal(drifted(motion, x, jnp.arange(6)), [False, False, True, False, True, False])


def test_options():
    one = ["--layout", "1GPU", "--learner", "fast"]
    assert parse_args(one).wm_far_share == 0.0
    c = parse_args([*one, "--wm_low_share", "0.3", "--wm_far_share", "0.3"])
    assert (c.wm_low_share, c.wm_far_share) == (0.3, 0.3)
    for bad in ([*one, "--wm_low_share", "0.8", "--wm_far_share", "0.3"], [*one, "--wm_far_share", "-0.1"], ["--layout", "AWL", "--learner", "fast", "--wm_far_share", "0.3"],
                [*one, "--hard_slots", "0.25", "--wm_far_share", "0.3"]):  # fmt: skip
        with np.testing.assert_raises(ValueError):
            parse_args(bad)


if __name__ == "__main__":
    test_windows()
    test_off()
    test_far()
    test_drifted()
    test_options()
    print("PASS")
