"""python tests/test_wm_ema.py: --wm_ema gives the policy the averaged world model and leaves the fits on the last weights (CPU)."""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic.algorithm import XMimic
from xmimic.config import Config


class Stub(XMimic):
    """The iteration of XMimic around a world model of one number that every fit phase raises by 1."""

    def __init__(self, decay):
        self.cfg, self.probes, self.sim = Config(wm_ema=decay), False, SimpleNamespace(practice=None)

    lr_at = pi_mult = critic_lr = lambda self, *a: jnp.float32(1)
    wm_lr = lambda self, lr, it: lr
    decay_tick = lambda self, carry, it, stats: carry

    def collect(self, consts, carry, key, n):
        return carry, {}

    def wm_updates(self, carry, key, lr):
        return {**carry, "wm": carry["wm"] + 1}, {"wm": jnp.zeros(1), "wm8": jnp.zeros(1)}

    def policy_update(self, consts, carry, key, lr, pi_lr):
        return carry, {"imagined_with": carry["wm"]}


def run(decay, n=50):
    zero = jnp.zeros((), jnp.int32)
    carry = {"it": zero, "decay_at": zero, "nonfinite": zero, "key": jax.random.PRNGKey(0), "step_acc": jnp.zeros(()), "sim_steps": jnp.zeros(()), "wm": jnp.zeros(())}
    if decay > 0:
        carry["wm_avg"] = jnp.zeros(())
    x = Stub(decay)
    return jax.lax.scan(lambda c, _: x.iteration({}, c, None), carry, None, length=n)


def test_off():
    carry, st = run(0.0)
    assert "wm_avg" not in carry and np.allclose(st["imagined_with"], np.arange(1, 51))


def test_average():
    carry, st = run(0.9)
    avg, want = None, []
    for it in range(50):
        d = min(0.9, (1 + it) / (4 + it))
        avg = it + 1.0 if it == 0 else d * avg + (1 - d) * (it + 1)
        want.append(avg)
    assert np.allclose(st["imagined_with"], want, rtol=1e-5), "the policy sees the average"
    assert float(carry["wm"]) == 50 and np.isclose(float(carry["wm_avg"]), want[-1]), "the fits go on from the last weights"


if __name__ == "__main__":
    test_off()
    test_average()
    print("PASS")
