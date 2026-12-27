"""--reset_push, on the CPU and without data: python tests/test_reset_push.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_first_pose import J, Library, simulator  # isort: skip, sets the paths

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np

from xmimic.config import parse_args
from xmimic.sim import PUSH, Sim

N = 4000


def draw(share, size=1.0, rising=-1.0, library=Library):
    sim = simulator(N)
    sim.owner = NS(cfg=NS(reset_push=share, reset_push_size=size, reset_push_rising=rising))
    return [np.asarray(x) for x in sim.noisy_reference(library, jnp.arange(N) % 500, jax.random.split(jax.random.PRNGKey(0), 8))]


def test_option():
    assert parse_args([]).reset_push == 0 and parse_args(["--reset_push", "0.25"]).reset_push == 0.25
    with np.testing.assert_raises(ValueError):
        parse_args(["--reset_push", "1.5"])
    assert parse_args([]).reset_push_pi == -1 and parse_args(["--reset_push_pi", "0"]).reset_push_pi == 0
    with np.testing.assert_raises(ValueError):
        parse_args(["--reset_push_pi", "-0.5"])


def test_the_imagined_starts_can_have_their_own_share():
    """Only reference_starts hands on --reset_push_pi, and only when it is set."""
    seen = []
    for real, own in ((0.25, -1.0), (0.25, 0.0), (0.0, 0.25)):
        sim = simulator(N)
        sim.owner = NS(cfg=NS(reset_push=real, reset_push_pi=own, pi_spread=0, reset_push_size=1.0, reset_push_rising=-1.0))
        sim.practice = NS(sample=lambda motion, practice, key, n, **_: jnp.arange(n) % 400)
        library = NS(**{k: getattr(Library, k) for k in dir(Library) if not k.startswith("_")})
        library.clip_id, library.clip_start, library.clip_end = jnp.zeros(1000, jnp.int32), jnp.zeros(1, jnp.int32), jnp.full(1, 1000)
        sim.mdp = NS(kin=NS(q_lo=-jnp.full(J, 9.0), q_hi=jnp.full(J, 9.0)))
        seen.append(np.asarray(sim.reference_starts(library, None, jax.random.PRNGKey(3), jnp.zeros((N, 2)), 32)["s"]))
    both, real_only, imagined_only = seen
    assert np.array_equal(both, imagined_only)
    assert 0.22 < (both != real_only).any(1).mean() < 0.28


def test_a_share_of_the_resets_gets_other_speeds():
    off, on = draw(0.0), draw(0.25)
    for i in (0, 1, 4):
        assert np.array_equal(off[i], on[i]), "the pose stays"
    pushed = (on[2] != off[2]).any(1)
    assert 0.22 < pushed.mean() < 0.28
    for i, most in zip((2, 3, 5), PUSH):
        change = on[i] - off[i]
        assert (change[~pushed] == 0).all() and (change[pushed] != 0).all(1).all(), "all speeds of a pushed robot, none of the others"
        assert np.abs(change).max() <= most and np.abs(change[pushed]).max() > 0.95 * most and abs(change[pushed].mean()) < 0.05 * most


def test_a_wider_range():
    off, on, wide = draw(0.0), draw(0.25), draw(0.25, 1.6)
    for i in (2, 3, 5):
        assert np.allclose(wide[i] - off[i], 1.6 * (on[i] - off[i]), atol=1e-6), "the same draws, only larger"
    assert parse_args([]).reset_push_size == 1 and parse_args(["--reset_push_size", "1.6"]).reset_push_size == 1.6


class Climb(Library):
    """In every clip of 50 frames the pelvis moves up at .3 m/s in the frames 20 to 24."""

    @staticmethod
    def ref_state(f):
        p, R, v, w, q, qd = Library.ref_state(f)
        return p, R, v.at[:, 2].set(jnp.where((f % 50 >= 20) & (f % 50 < 25), 0.3, 0.1)), w, q, qd


def test_starts_before_a_rise():
    frame = np.arange(N) % 500 % 50
    rises = np.asarray(Sim.rises(Climb, jnp.arange(N) % 500))
    assert np.array_equal(rises, (frame >= 5) & (frame < 25)), "from 15 steps before the rise to its end"
    late = np.asarray(Sim.rises(NS(clip_end=jnp.asarray([22]), clip_id=jnp.zeros(50, jnp.int32), ref_state=Climb.ref_state), jnp.arange(50)))
    assert late[5:23].all(), "never behind the end of the clip"
    off, on = draw(0.0, library=Climb), draw(0.05, rising=1.0, library=Climb)
    pushed = (on[2] != off[2]).any(1)
    assert pushed[rises].all() and 0.03 < pushed[~rises].mean() < 0.07
    same = draw(0.25, rising=0.25, library=Climb), draw(0.25, library=Climb)
    assert all(np.array_equal(a, b) for a, b in zip(*same))
    assert parse_args([]).reset_push_rising == -1 and parse_args(["--reset_push_rising", "1"]).reset_push_rising == 1


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("ok", name)
