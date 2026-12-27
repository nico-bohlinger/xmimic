"""--pi_hold, on the CPU: python tests/test_pi_hold.py. The gradient needs the LAFAN1 motions (XMIMIC_MOTION_DIR), the other tests need no data."""

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax
import jax.numpy as jnp
import numpy as np

import harness
from xmimic import nets, real_pass
from xmimic.config import Config, parse_args
from xmimic.fast import FastXMimic

PASS = ("--layout 1GPU --physics nabla --bones_curriculum 2 --log_every 50 --bones_store x --nabla_defer 1 --practice_moments 0:0.3 "
        "--practice_real_at 850 --practice_real_all 1").split()  # fmt: skip


def test_option():
    assert parse_args([]).pi_hold == 0 and parse_args(PASS + ["--pi_hold", "0.5"]).pi_hold == 0.5
    for wrong in (["--pi_hold", "0.5"], PASS + ["--pi_hold", "-1"], PASS + ["--pi_hold", "1", "--pi_hold_batch", "0"], PASS + ["--pi_hold", "1", "--action_noise", "0"]):
        with np.testing.assert_raises(ValueError):
            parse_args(wrong)


def test_the_clips_to_keep():
    """Clips 3 to 5 are the mirrored clips of 0 to 2. The list has clip 4 (it fell) and 2 (it came close): their pairs may change, pair 0 may not."""
    p = real_pass.RealPass.__new__(real_pass.RealPass)
    p.listed = np.array([0, 0, 1, 0, 1, 0], bool)
    p.xm = SimpleNamespace(cfg=SimpleNamespace(pi_hold=0.5), sim=SimpleNamespace(practice=SimpleNamespace(twin=jnp.array([0, 1, 2, 0, 1, 2]))))
    hold = p.hold({"w": jnp.arange(3.0)})
    assert hold["clips"].tolist() == [True, False, False, True, False, False] and float(hold["weight"]) == 0.5 and hold["policy"]["w"].tolist() == [0, 1, 2]


def test_gradient():
    if not os.path.isdir(harness.MOTION_DIR):
        return print("no motions, gradient not tested")
    xm = harness.build(FastXMimic, Config(**{**harness.SMALL, "horizon": 8, "pi_hold": 0.5, "pi_hold_batch": 256}))
    consts, carry = harness.make_state(xm)
    mo, n = xm.motion, len(xm.motion.clip_start)
    other = jax.tree.map(lambda x: x * 1.05, carry["pi"])
    state = lambda policy, clips, weight=0.5: {**carry, "hold": {"policy": (policy, carry["pi_b"]), "clips": jnp.asarray(clips), "weight": jnp.float32(weight)}}  # noqa: E731
    run, key, largest = jax.jit(xm.hold_grads), jax.random.PRNGKey(5), lambda g: max(float(jnp.abs(x).max()) for x in jax.tree.leaves(g))  # noqa: E731
    every, none = np.ones(n, bool), np.zeros(n, bool)
    far, g = run(consts, state(carry["pi"], every), key)
    pulled = run(consts, state(other, every), key)
    assert float(far) < 1e-6 * float(pulled[0]) and largest(g) < 1e-3 * largest(pulled[1]), "no pull at the checked policy"
    for clips, weight in ((none, 0.5), (every, 0.0)):
        far, g = run(consts, state(other, clips, weight), key)
        assert float(far) == 0 and largest(g) == 0, "nothing to keep, or no pass yet"
    keep = np.arange(n) == 1
    far, g = run(consts, state(other, keep), key)
    small = FastXMimic.__new__(FastXMimic)
    small.__dict__.update(xm.__dict__)
    small.cfg = Config(**{**harness.SMALL, "horizon": 1, "pi_batch": 256})
    start, obs = small.sample_policy_batch(consts, carry["buf"], key)
    mine = np.flatnonzero(keep[np.asarray(mo.clip_id[start["f"]])])
    assert 0 < len(mine) < 256
    obs, goal = obs[mine], mo.goal(start["f"][mine], xm.cfg.goal_frames)
    act = lambda pi: nets.pi_apply(pi, carry["pi_b"], obs, goal, xm.ref)  # noqa: E731
    loss = lambda pi: 0.5 * ((act(pi) - act(other)) ** 2).mean() / 0.1**2  # noqa: E731
    want = jax.grad(loss)(carry["pi"])
    np.testing.assert_allclose(0.5 * far, loss(carry["pi"]), rtol=1e-3)
    for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(want)):
        np.testing.assert_allclose(a, b, atol=2e-2 * largest(want))
    out, _ = jax.jit(xm.policy_update)(consts, {**state(other, keep), "env": {}}, key, jnp.float32(1e-3), jnp.float32(1e-3))
    plain, _ = jax.jit(xm.policy_update)(consts, {**carry, "env": {}}, key, jnp.float32(1e-3), jnp.float32(1e-3))
    off, _ = jax.jit(xm.policy_update)(consts, {**state(other, keep, 0.0), "env": {}}, key, jnp.float32(1e-3), jnp.float32(1e-3))
    gap = lambda a, b: largest(jax.tree.map(jnp.subtract, a["pi"], b["pi"]))  # noqa: E731
    assert gap(out, plain) > 1e-5 > gap(off, plain), "the pull changes the update, without weight it does not"
    assert jax.tree.structure(out["hold"]) == jax.tree.structure(state(other, keep)["hold"])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name)
