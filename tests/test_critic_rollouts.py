"""--critic_rollouts: the critic learns from every k-th imagined rollout.   JAX_PLATFORMS=cpu python tests/test_critic_rollouts.py   (needs data/lafan1_g1 or XMIMIC_MOTION_DIR)"""

from dataclasses import replace
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import harness as H  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xmimic.config import Config, parse_args  # noqa: E402
from xmimic.fast import FastXMimic  # noqa: E402

CFG = Config(**{**H.SMALL, "horizon": 4})  # 64 rollouts per update


def trainer(cfg, like=None):
    xm = H.build(FastXMimic, cfg)
    if like is not None:
        xm.pi_mask, xm.wm_mask, xm.critic_mask = like.pi_mask, like.wm_mask, like.critic_mask
    return xm


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def test_critic_sees_every_kth_rollout():
    everything = trainer(CFG)
    _, carry = H.make_state(everything)
    part = trainer(replace(CFG, critic_rollouts=16), everything)
    k = jax.random.split(jax.random.PRNGKey(0), 4)
    X = jax.random.normal(k[0], (5, 64, everything.critic_in))
    r, d = 0.1 * jax.random.uniform(k[1], (4, 64)), 0.1 * jax.random.uniform(k[2], (4, 64))
    fit = lambda xm, *x: xm.critic_fit(carry, *x, k[3], 1e-3, ok=jnp.bool_(True))  # noqa: E731  (not compiled as a whole: the same operations)
    got = fit(part, X, r, d)
    assert same(got, fit(everything, X[:, ::4], r[:, ::4], d[:, ::4])), "the fit on 16 of 64 is the fit on a batch of these 16"
    assert not same(got, fit(everything, X, r, d))
    others = jnp.arange(64) % 4 != 0  # nothing of them reaches the critic, its normalizer or its targets
    lost = lambda x, m: jnp.where(m, jnp.nan, x)  # noqa: E731
    assert same(got, fit(part, lost(X, others[:, None]), lost(r, others), lost(d, others)))


def test_the_policy_learns_from_all():
    everything = trainer(CFG)
    consts, carry = H.make_state(everything)
    carry["env"] = {}  # no practice rule
    run = lambda xm: jax.jit(lambda c: xm.policy_update(consts, c, jax.random.PRNGKey(1), 4e-4, 1.6e-3))(carry)  # noqa: E731
    (a, sa), (b, sb) = run(everything), run(trainer(replace(CFG, critic_rollouts=32), everything))
    for name in ("pi", "opt_pi", "avg", "nonfinite"):
        assert same(a[name], b[name]), name
    assert not same(a["critic"], b["critic"]) and float(sa["v"]) != float(sb["v"])
    assert all(np.array_equal(sa[x], sb[x]) for x in ("pi", "ir", "gn", "surv")), "the log is about all rollouts"


def test_every_kind_of_start_keeps_its_share():
    c = Config(pi_batch=2048, pi_ref_share=0.25, pi_fall_share=0.125, critic_rollouts=1024)
    n_ref, n_fall = round(c.pi_ref_share * c.pi_batch), c.fall_slots  # the batch: replayed | before a fall | on the reference
    kind = np.repeat([0, 1, 2], [c.pi_rows - n_ref - n_fall, n_fall, n_ref])
    chosen = kind[:: c.pi_rows // c.critic_rollouts]
    assert len(chosen) == 1024 and (np.bincount(chosen) * 2 == np.bincount(kind)).all()


def test_late_horizon_keeps_the_share():
    late = trainer(replace(CFG, critic_rollouts=32, horizon_late="50,8,32", log_every=50)).with_late_horizon().cfg
    assert (late.horizon, late.pi_batch, late.critic_rollouts) == (8, 32, 16)
    assert trainer(replace(CFG, horizon_late="50,8,32", log_every=50)).with_late_horizon().cfg.critic_rollouts == 0


def test_options():
    assert parse_args([]).critic_rollouts == 0
    fine = ["--pi_batch", "2048", "--critic_rollouts"]
    assert parse_args([*fine, "1024"]).critic_rollouts == 1024
    for bad in ([*fine, "1000"], [*fine, "4096"], [*fine, "-1024"], [*fine, "1024", "--learner", "reference"], [*fine, "1024", "--layout", "AL"]):
        try:
            parse_args(bad)
        except ValueError as err:
            assert "--critic_rollouts" in str(err), err
        else:
            raise AssertionError(bad)


if __name__ == "__main__":
    for test in (test_options, test_late_horizon_keeps_the_share, test_every_kind_of_start_keeps_its_share, test_critic_sees_every_kth_rollout, test_the_policy_learns_from_all):
        test()
        print(f"PASS {test.__name__}", flush=True)
