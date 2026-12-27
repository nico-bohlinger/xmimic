"""CPU test of the clip draw of the practice rule. python tests/test_practice_draw.py"""

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic.practice import Practice, _pick

N = 129514  # clips of the store
LAST = 1 - 2.0**-23  # the largest number of jax.random.uniform


def shares(seed):
    """Very different shares, a third of them 0, among these the first and the last hundred."""
    rng = np.random.default_rng(seed)
    p = rng.random(N) ** 8 * (rng.random(N) > 1 / 3)
    p[:100] = p[-100:] = 0
    return (0.7 * p / p.sum()).astype(np.float32)


def draws(cdf, seed):
    """A million random numbers, both ends, and the numbers that land on the borders between two clips or right beside them."""
    border = cdf[np.random.default_rng(seed).integers(0, N, 50000)] / cdf[-1]
    near = np.concatenate([border, np.nextafter(border, 0, dtype=np.float32), np.nextafter(border, 1, dtype=np.float32)])
    u = np.asarray(jax.random.uniform(jax.random.PRNGKey(seed), (1000000,)))
    return jnp.asarray(np.concatenate([u, [0.0, 2.0**-23, LAST], near]).clip(0, LAST), jnp.float32)


def test_draws_the_same_clips_as_the_loop():
    for seed in range(3):
        cdf = jnp.cumsum(jnp.asarray(shares(seed)))
        u = draws(np.asarray(cdf), seed)
        loop = jnp.searchsorted(cdf, u * cdf[-1], side="right", method="scan").clip(0, N - 1)
        np.testing.assert_array_equal(jax.jit(_pick)(cdf, u), loop)


def test_a_clip_without_a_share_is_never_drawn():
    for seed in range(3):
        cdf = np.cumsum(shares(seed), dtype=np.float32)
        clip = np.asarray(_pick(jnp.asarray(cdf), draws(cdf, seed)))
        assert (np.diff(cdf, prepend=0)[clip] > 0).all()


def test_the_draw_has_no_loop():
    loops = lambda f: jax.jit(f).lower(jnp.arange(float(N)), jnp.ones(64)).compile().as_text().count(" while(")  # noqa: E731
    assert loops(_pick) == 0
    assert loops(lambda cdf, u: jnp.searchsorted(cdf, u, side="right")) == 1  # the default method


def test_the_phases_follow_each_other():
    s = {"share": jnp.float32(0.7), "risk_power": jnp.float32(3), "size_power": jnp.float32(0.5), "falls": jnp.ones(3)}
    at = lambda spec, it: [round(float(Practice.schedule(s, jnp.int32(it), Practice.phase(spec))[k]), 3) for k in ("share", "risk_power", "size_power")]  # noqa: E731
    one, two = "700,0.4,2,1", "700,0.4,2,1;900,0,3,0.5"
    for spec in ("", one, two):
        assert at(spec, 0) == at(spec, 699) == [0.7, 3, 0.5]
    assert at("", 5000) == [0.7, 3, 0.5] and at(one, 700) == at(one, 5000) == at(two, 700) == at(two, 899) == [0.4, 2, 1] and at(two, 900) == at(two, 5000) == [0, 3, 0.5]
    shapes = [jax.tree.map(jnp.shape, Practice.phase(spec)) for spec in (one, two)]
    assert shapes[0] == shapes[1], "one program for any number of phases"
    for wrong in ("700,0.4,3", "900,0,3,1;700,0,3,1", "0,0,3,1", "700,1.4,3,1", "700,0.4,-3,1", "700,0.4,nan,1", ";".join(f"{i},0,3,1" for i in range(1, 6))):
        try:
            Practice.phase(wrong)
        except ValueError:
            continue
        raise AssertionError(wrong)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("OK", name)
