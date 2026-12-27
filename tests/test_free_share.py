"""CPU test of --free_share: the last worlds start on any second of motion and have no episode limit, all others stay as they are (seconds).
python tests/test_free_share.py, or with pytest."""

import dataclasses
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic import sim
from xmimic.config import parse_args

N, NB = 4000, 50
RULE = dict(bones_curriculum=0, max_episode_steps=125, ep_long_share=0.25, def_share=1.0)


def robots(free):
    me = NS(N=N, eval_mode=False, max_episode_steps=500, fail_reset=0.0, gamma=0.99, bones_curriculum=0, practice=None, bin_iclip=np.ones(NB, np.float32),
            owner=NS(cfg=dataclasses.replace(parse_args([]), **RULE, free_share=free)))
    for name in ("_c", "_cap", "_free_worlds", "sample_frames", "soft_part"):
        setattr(me, name, getattr(sim.Sim, name).__get__(me))
    return me


def test_the_last_worlds_start_anywhere_and_play_on():
    start = jnp.arange(NB) * sim.BIN_FRAMES
    motion = NS(num_bins=NB, bin_start=start, bin_clip=jnp.zeros(NB, jnp.int32), clip_end=jnp.asarray([NB * sim.BIN_FRAMES - 1]))
    reward = jnp.ones(NB).at[7].set(0.0)  # only second 7 is tracked badly
    st = {"bin_G": jnp.ones(NB), "bin_r": reward, "bin_w_avg": jnp.ones(NB) / NB, "bin_fail": jnp.zeros(NB), "focus_share": jnp.zeros(()), "focus_q": jnp.ones(NB) / NB}
    draw = lambda free: np.asarray(robots(free).sample_frames(motion, st, jax.random.PRNGKey(3), jnp.asarray(True))[1])  # noqa: E731
    off, on, last = draw(0.0), draw(0.1), N - N // 10
    assert (off == 7).all() and (on[:last] == off[:last]).all()
    count = np.bincount(on[last:], minlength=NB)  # 400 starts over 50 seconds
    assert count.min() > 0 and count.max() < 25
    cap, plain = np.asarray(robots(0.1)._cap()), np.asarray(robots(0.0)._cap())
    assert (cap[:last] == plain[:last]).all() and set(plain[: N // 4]) == {500} and set(plain[N // 4 :]) == {125} and (cap[last:] == 2**30).all()


def test_needs_the_plain_start_rule():
    for wrong in (["--free_share", "1"], ["--free_share", "0.1", "--bones_curriculum", "2"], ["--free_share", "0.1", "--src_share", "0.2"]):
        try:
            parse_args(wrong)
        except ValueError:
            continue
        raise AssertionError(wrong)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
