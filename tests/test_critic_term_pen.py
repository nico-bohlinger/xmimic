"""--critic_term_pen: the critic's reward contains the penalty near the fall limits.   JAX_PLATFORMS=cpu python tests/test_critic_term_pen.py   (needs data/lafan1_g1 or XMIMIC_MOTION_DIR)"""

from dataclasses import replace
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import harness as H  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402

from xmimic.config import Config, parse_args  # noqa: E402
from xmimic.fast import FastXMimic  # noqa: E402

CFG = Config(**{**H.SMALL, "horizon": 4, "term_pen": 2.0, "leg_gap_w": 0.0, "body_gap_w": 0.0})


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def test_only_the_critic_changes():
    first = H.build(FastXMimic, CFG)
    consts, carry = H.make_state(first)
    carry["env"] = {}  # no practice rule
    for k in ("s", "s1"):  # 15 cm too high: between the start of the penalty and the limit
        carry["buf"][k] = carry["buf"][k].at[..., 2].add(0.15)

    def run(**options):
        xm = H.build(FastXMimic, replace(CFG, **options))
        xm.pi_mask, xm.wm_mask, xm.critic_mask = first.pi_mask, first.wm_mask, first.critic_mask
        return jax.jit(lambda c: xm.policy_update(consts, c, jax.random.PRNGKey(1), 4e-4, 1.6e-3))(carry)[0]

    off, on, all_penalties = run(), run(critic_term_pen=1), run(critic_gap_pen=1)
    for name in ("pi", "opt_pi", "avg", "nonfinite"):
        assert same(off[name], on[name]), name
    assert not same(off["critic"], on["critic"])
    assert same(on["critic"], all_penalties["critic"]), "without gap penalties both options are the same reward"


def test_options():
    assert parse_args([]).critic_term_pen == 0 and parse_args(["--term_pen", "2", "--critic_term_pen", "1"]).critic_term_pen == 1
    for bad in (["--term_pen", "0", "--critic_term_pen", "1"], ["--term_pen", "2", "--critic_term_pen", "2"], ["--term_pen", "2", "--critic_term_pen", "1", "--critic_gap_pen", "1"]):
        try:
            parse_args(bad)
        except ValueError as err:
            assert "--critic_term_pen" in str(err), err
        else:
            raise AssertionError(bad)


if __name__ == "__main__":
    for test in (test_options, test_only_the_critic_changes):
        test()
        print(f"PASS {test.__name__}", flush=True)
