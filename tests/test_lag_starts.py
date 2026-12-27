"""CPU test of --lag_starts: rollouts that start before the robot falls behind in height (seconds). python tests/test_lag_starts.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_fall_starts import END, HIST, H, N, T, ring, trainer  # isort: skip, sets the paths

import jax
import jax.numpy as jnp
import numpy as np

from xmimic.config import parse_args
from xmimic.fast import FastXMimic


def make(share, low, lead=16):
    """A trainer and a buffer in which the share ``low`` of the states lies 10 cm below the reference, the others 2 cm."""
    buf, order, cut, _, f = ring(T, 77, cuts=0.005)
    under = np.random.default_rng(3).random((T, N)) < low
    buf["s"] = buf["s"].at[..., 2].set(jnp.where(under, 0.7, 0.78))
    me, motion = trainer(pi_fall_share=0.0, lag_starts=share, lag_lead=lead)
    motion.root_p = jnp.full((END + 1000, 3), 0.8)
    me.lag_starts = lambda *a: FastXMimic.lag_starts(me, *a)
    return me, motion, buf, order, under, f


def test_options():
    assert parse_args([]).lag_starts == 0
    for wrong in (["--lag_starts", "-0.1"], ["--lag_starts", "1"], ["--lag_starts", "0.1", "--lag_lead", "-1"]):
        with np.testing.assert_raises(ValueError):
            parse_args(wrong)


def test_starts_lie_before_a_lag():
    for lead in (0, 16):
        me, motion, buf, order, under, f = make(0.25, 0.1, lead)
        age, env, found = map(np.asarray, me.lag_starts(motion, buf, jax.random.PRNGKey(1), 300))
        assert found.mean() > 0.95
        for a, e in zip(age[found], env[found]):
            start, lag = order[a], order[a + lead]
            assert under[lag, e] and buf["ep_step"][lag, e] >= 48 and f[lag, e] == f[start, e] + lead, "the same episode"
            assert f[start, e] + H <= END


def test_only_the_first_starts_change():
    for low, changed in ((0.1, 75), (0.0, 0)):
        off, motion, buf, *_ = make(0.0, low)
        on = make(0.25, low)[0]
        (a, ah), (b, bh) = (FastXMimic.sample_valid_starts(me, motion, buf, jax.random.PRNGKey(2), 300) for me in (off, on))
        same = np.asarray(a["f"] == b["f"])
        assert same[changed:].all() and (~same[:changed]).mean() > 0.9 if changed else same.all()
        assert np.array_equal(ah["s"][changed:], bh["s"][changed:]) and bh["s"].shape[:2] == (300, HIST)
        assert (np.asarray(bh["f"][:, -1]) == np.asarray(b["f"])).all()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("ok", name)
