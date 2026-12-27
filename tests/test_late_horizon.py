"""--horizon_late, on the CPU: python tests/test_late_horizon.py, or with pytest.

The comparison of the real programs needs the LAFAN1 motions (XMIMIC_MOTION_DIR), the other tests need no data."""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax
import jax.numpy as jnp
import numpy as np

import harness
from xmimic.algorithm import XMimic
from xmimic.aot_cache import _structural_cfg
from xmimic.config import Config, parse_args
from xmimic.fast import FastXMimic
from xmimic.sim import Sim


def test_option():
    assert parse_args([]).late_horizon() is None
    cfg = parse_args(["--horizon_late", "600,64,1024", "--log_every", "50"])
    assert cfg.late_horizon() == (600, 64, 1024) and (cfg.horizon, cfg.pi_batch) == (32, 2048)
    names = [_structural_cfg(replace(cfg, horizon_late=text)) for text in ("", "600,64,1024", "600,48,1024", "600,64,1344")]
    assert all(a != b for i, a in enumerate(names) for b in names[:i]), "other values, other programs in the cache"
    for wrong in ("600", "600,64", "600,64,x", "610,64,1024", "0,64,1024", "600,0,1024", "600,64,-1"):
        try:
            parse_args(["--horizon_late", wrong, "--log_every", "50"])
        except ValueError:
            continue
        raise AssertionError(wrong)


def test_starts_leave_room_for_the_late_horizon():
    """Clips of 20 to 400 frames, most states close to the end of their clip: no start needs frames after the end of a clip that is long enough."""
    rng = np.random.default_rng(0)
    length = rng.integers(20, 400, 200)
    end = np.cumsum(length) - 1
    clip = np.repeat(np.arange(200), length)
    motion = SimpleNamespace(is_compact=True, clip_id=jnp.asarray(clip), clip_end=jnp.asarray(end), clip_start=jnp.asarray(end - length + 1))
    c = rng.integers(0, 200, (100, 32))
    f = np.maximum(end[c] - rng.integers(0, 120, c.shape), end[c] - length[c] + 1)
    zero = jnp.zeros((100, 32, 1))
    buf = {"s": zero, "a_prev": zero, "xi": zero, "f": jnp.asarray(f, jnp.int32), "ep_step": jnp.zeros((100, 32), jnp.int32), "ptr": jnp.int32(0), "size": jnp.int32(100)}
    sim = SimpleNamespace(practice=SimpleNamespace(sample=lambda *a, **k: jnp.asarray(f[0], jnp.int32)), mdp=SimpleNamespace(kin=SimpleNamespace(q_lo=-1, q_hi=1)),
                          _c=lambda name, default: default, _kick=lambda practice, name: (0.0, jnp.float32(1.0)), owner=None, noisy_reference=lambda motion, f, ks, practice=None: [jnp.zeros((len(f), *n)) for n in ((3,), (3, 3), (3,), (3,), (29,), (29,))])  # fmt: skip
    first = SimpleNamespace(cfg=parse_args("--horizon 32 --pi_batch 512 --horizon_late 50,64,256 --hard_slots 0 --hard_pi_p 0 --hard_follow_pi 0".split()))
    for xm, horizon in ((first, 32), (XMimic.with_late_horizon(first), 64)):
        start, _ = FastXMimic.sample_valid_starts(xm, motion, buf, jax.random.PRNGKey(1), xm.cfg.pi_rows)
        assert len(start["f"]) == xm.cfg.pi_batch and (np.asarray(start["f"]) + horizon <= end[clip[start["f"]]]).all()
        frame = np.asarray(Sim.reference_starts(sim, motion, None, jax.random.PRNGKey(2), jnp.zeros((32, 1)), xm.cfg.horizon)["f"])
        k = c[0]
        assert (clip[frame] == k).all() and ((frame + horizon <= end[k]) | (frame == end[k] - length[k] + 1)).all()
    assert first.cfg.horizon == 32, "the first trainer keeps its horizon"


class Learner(FastXMimic):
    """The iteration without the simulator: policy update and critic fit. The programs around it are the real ones."""

    def iteration(self, consts, carry, _):
        key, k = jax.random.split(carry["key"])
        return self.policy_update(consts, {**carry, "key": key, "env": {}}, k, jnp.float32(1e-3), jnp.float32(1e-3))


def test_programs():
    if not os.path.isdir(harness.MOTION_DIR):
        return print("no motions, programs not compared")
    make = lambda **change: harness.build(Learner, Config(**{**harness.SMALL, "log_every": 2, "horizon": 8, "pi_batch": 64, **change}))  # noqa: E731
    plain, both, long = make(), make(horizon_late="2,16,32"), make(horizon=16, pi_batch=32)
    consts, state = harness.make_state(plain)
    state |= {"key": jax.random.PRNGKey(3), "env": {}}
    for xm in (both, long):
        harness.make_state(xm)  # sets the masks of the optimizers
    fresh = lambda: jax.tree.map(jnp.copy, state)  # noqa: E731  (the programs donate their state)
    text = lambda chunk: chunk.lower(consts, state).as_text()  # noqa: E731
    first, late, reference = both.make_chunk(2), both.make_chunk(2, late=True), long.make_chunk(2)
    assert text(first) == text(plain.make_chunk(2)), "the option does not touch the first program"
    assert text(late) == text(reference) != text(first), "the late program is the one of a run with this horizon"
    form = lambda tree: jax.tree.map(lambda x: (x.shape, x.dtype), tree)  # noqa: E731
    out = [jax.eval_shape(chunk, consts, state) for chunk in (first, late)]
    assert form(out[0]) == form(out[1]) and form(out[0][0]) == form(state), "one state, and one log, for both programs"
    a, b = first(consts, fresh())[0], first(consts, fresh())[0]
    for x, y in zip(jax.tree.leaves(late(consts, a)), jax.tree.leaves(reference(consts, b))):
        np.testing.assert_array_equal(x, y)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name)
