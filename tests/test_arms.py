"""--practice_real_arms, on the CPU: python tests/test_arms.py"""

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from xmimic.aot_cache import _TRANSIENT_NON_STRUCTURAL_CFG
from xmimic.config import parse_args
from xmimic.practice import REAL, Practice
from xmimic.real_pass import join

FULL = ("--layout 1GPU --physics nabla --bones_curriculum 2 --log_every 50 --bones_store x --nabla_defer 1 --practice_moments 0:0.3 --practice_real_at 850 --practice_real_all 1 "
        "--practice_real_close 64,32 --practice_real_body 64 --practice_real_lead 75,145").split()  # fmt: skip


def test_options():
    assert parse_args([]).practice_real_arms == 0 and parse_args(FULL + ["--practice_real_arms", "8"]).practice_real_arms == 8
    for wrong in (["--practice_real_arms", "-1"], ["--practice_real_arms", "8", "--practice_real_body", "0"], ["--practice_real_arms", "8", "--practice_real_lead", ""]):
        with np.testing.assert_raises(ValueError):
            parse_args(FULL + wrong)
    assert "practice_real_arms" in _TRANSIENT_NON_STRUCTURAL_CFG, "the compiled programs do not depend on it"


def test_join():
    n, rng = 5000, np.random.default_rng(0)
    for falls in (1, 12, 36, 100):
        clips = rng.permutation(n)
        fell, near, arms = clips[:falls], clips[falls : falls + 128], clips[-8:]
        weight, when = np.zeros(n), rng.integers(33, 500, n)
        weight[fell], weight[near] = 1, falls / 256
        old = Practice.fell_for_real(np.arange(n), weight, 0.1, when, (75, 145))
        new = {**old, **join(old, arms, when[arms] + 1, near)}
        assert all(new[k].shape == old[k].shape and new[k].dtype == old[k].dtype for k in old)
        draw = lambda s, u: (lambda i: (np.asarray(s["real_clips"])[i], np.asarray(s["real_fall"])[i]))(np.minimum(np.searchsorted(np.asarray(s["real_cdf"]), u, "right"), REAL - 1))  # noqa: E731
        u = rng.random(400_000, np.float32)
        (a, at), (b, bt) = draw(old, u), draw(new, u)
        moved = np.isin(b, arms)
        assert np.array_equal(a[~moved], b[~moved]) and np.array_equal(at[~moved], bt[~moved]), "every other draw stays"
        assert np.isin(a[moved], near).all() and np.array_equal(bt[moved], when[b[moved]] + 1)
        assert abs(moved.mean() - 1 / 26) < 2e-3, "3/26 of the third that the near misses have"
        assert np.bincount(b[moved], minlength=n)[arms].min() > 0.8 * moved.sum() / 8
    with np.testing.assert_raises(ValueError):
        join(old, clips[-7:], when[clips[-7:]], near)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
