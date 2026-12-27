"""CPU test of --pi_velocity: a quarter of the replayed rollout starts with larger velocity errors (seconds). python tests/test_pi_velocity.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_fall_starts import J  # isort: skip, sets the paths

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np

from xmimic.algorithm import _velocity_starts
from xmimic.config import parse_args

B, HIST = 40, 5


def case():
    k = jax.random.split(jax.random.PRNGKey(0), 4)
    ref = tuple(jax.random.normal(x, (B, n)) for x, n in zip(k, (3, 3, J)))
    motion = NS(ref_state=lambda f: (None, None, ref[0][f], ref[1][f], None, ref[2][f]))
    s = jax.random.normal(k[3], (B, HIST, 13 + 2 * J))
    return motion, {"f": jnp.arange(B), "s": s[:, -1]}, {"s": s}, np.concatenate(ref, -1)


def test_options():
    assert parse_args([]).pi_velocity == 0
    for wrong in (["--pi_velocity", "6"], ["--pi_velocity", "-1"], ["--pi_velocity", "3", "--pi_fall_share", "0.1"]):
        with np.testing.assert_raises(ValueError):
            parse_args(wrong)


def test_a_quarter_gets_larger_errors():
    velocity = np.r_[7:13, 13 + J : 13 + 2 * J]
    bound = np.r_[[0.4] * 3, [1.0] * 3, [2.0] * J]
    for mode in (1, 2, 3, 4, 5):
        motion, start, h, ref = case()
        old, old_h = np.asarray(start["s"]), np.asarray(h["s"])
        _velocity_starts(motion, start, h, mode)
        new, new_h = np.asarray(start["s"]), np.asarray(h["s"])
        rows, rest_rows = np.split(np.arange(B), [B // 4]) if mode != 5 else np.split(np.arange(B), [B - B // 4])[::-1]
        want = np.clip((-0.75 if mode == 4 else 0.75) * (old[rows][:, velocity] - ref[rows]), -bound, bound)
        want[:, 6:] *= mode != 1
        want[:, :6] *= mode != 2
        assert np.allclose((new - old)[rows][:, velocity], want, atol=1e-6)
        rest = np.setdiff1d(np.arange(old.shape[1]), velocity)
        assert np.array_equal(new[:, rest], old[:, rest]) and np.array_equal(new[rest_rows], old[rest_rows]), "poses and the other starts stay"
        assert np.array_equal(new_h[:, -1], new) and np.array_equal(new_h[:, :-1], old_h[:, :-1]), "only the last observed state changes"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("ok", name)
