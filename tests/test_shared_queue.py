"""--practice_real_part and --practice_real_mirrors, on the CPU with the stand-in for the physics of test_second_look.py: python tests/test_shared_queue.py"""

import copy
import os
import sys
import tempfile
from unittest.mock import patch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from test_second_look import ACT, FULL, PAIRS, make  # noqa: E402  (first: it chooses the CPU)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xmimic import real_pass  # noqa: E402
from xmimic.aot_cache import _TRANSIENT_NON_STRUCTURAL_CFG  # noqa: E402
from xmimic.config import parse_args  # noqa: E402

POLICY, PLAYED = (jnp.ones(2), None), np.tile(np.arange(PAIRS), 2)


def test_options():
    assert parse_args([]).practice_real_part == 1 and parse_args([]).practice_real_mirrors == 0
    cfg = parse_args(FULL + ["--practice_real_part", "0.8", "--practice_real_mirrors", "1"])
    assert (cfg.practice_real_part, cfg.practice_real_mirrors) == (0.8, 1)
    for wrong in (["--practice_real_part", "0"], ["--practice_real_part", "1.1"], ["--practice_real_mirrors", "2"], ["--practice_real_mirrors", "1", "--practice_real_kinds", ""],
                  ["--practice_real_mirrors", "1", "--practice_real_second", "950,600"], ["--practice_real_part", "0.8", "--practice_real_all", "0", "--practice_real_kinds", ""]):  # fmt: skip
        with np.testing.assert_raises(ValueError):
            parse_args(FULL + wrong)
    assert {"practice_real_part", "practice_real_mirrors"} <= _TRANSIENT_NON_STRUCTURAL_CFG, "no program of the training depends on them"


def shared(rows, **more):
    """A SharedQueue with the stand-ins of ``rows``, a RealQueue."""
    xm = copy.copy(rows.xm)
    xm.cfg = copy.copy(xm.cfg)
    vars(xm.cfg).update(more)
    q = real_pass.SharedQueue(xm, rows.motion, None, PLAYED)
    q._simulator, q._start, q._margin = rows._simulator, rows._start, rows._margin
    play = jax.jit(lambda *rest: q._run(rows.motion, None, *rest))
    q.program = lambda motion, start_q, *rest: play(*rest)
    return q


@patch.object(real_pass.nets, "pi_apply", ACT)
@patch.object(real_pass, "body_mse", lambda mdp, motion, S, f: jnp.square(S[0][:, 0]))
def test_the_queue():
    rows, _, rule, _ = make()
    old = rows(POLICY, rows.clips, 0)
    for wait, limit in ((600, 0.6), (60, 0.6), (600, 0.0), (0, 0.6)):
        with patch.multiple(real_pass, WAIT=wait, MIRROR=limit):
            q = shared(rows)
            fell, margin, when, steps = q(POLICY, q.clips, 0)
        assert np.array_equal(q.clips, rows.clips)
        ran, original = when > 0, np.searchsorted(q.clips, PLAYED[q.clips])  # only right where the original plays
        waits = (PLAYED[q.clips] != q.clips) & (q.steps[PLAYED[q.clips]] > 0) & (q.steps[q.clips] <= wait)
        assert np.array_equal(ran, ~waits | old[0][original % len(ran)] | (old[1][original % len(ran)] >= limit)), "a mirrored clip plays if its original came close, all others always"
        for new, x in zip((fell, margin, when, q.body_error[q.clips], q.body_step[q.clips]), (*old[:3], rows.body_error[q.clips], rows.body_step[q.clips])):
            assert np.array_equal(new[ran], x[ran]) and not new[~ran].any(), "every clip plays as in a row of its own world, or not at all"
        assert (limit == 0 or wait == 0) == ran.all()
        least = np.where(old[0], old[2], q.steps[q.clips])[ran]
        assert least.sum() / 24 <= steps <= least.sum() / 24 + 2 * q.steps.max() + 8 * 14 and (steps < old[3] or ran.all())


@patch.object(real_pass.nets, "pi_apply", ACT)
@patch.object(real_pass, "body_mse", lambda mdp, motion, S, f: jnp.square(S[0][:, 0]))
def test_the_list():
    rows, _, rule, _ = make()
    rows.book(POLICY, rows.scores(rule, 0), PLAYED)
    with patch.object(real_pass, "MIRROR", 0.6):
        q = shared(rows)
        state = q.book(POLICY, q.scores(rule, 0), PLAYED)
    ran = q.found[0]["played"]
    assert 0 < (~ran[q.clips]).sum() and np.array_equal(q.played, ran) and f"clips={ran.sum()} " in q.report
    lost = rows.found[0]["fell"] & ~ran
    assert not lost.any() or not q.fell[PLAYED[lost]].any()
    found = q.found[0]["fell"]
    assert np.array_equal(q.fell, (found | found[(np.arange(2 * PAIRS) + PAIRS) % (2 * PAIRS)])), "both clips of a pair are in the list if one of them fell"
    listed = q.listed & ~q.fell
    assert ran[listed].all(), "no near miss without a play"
    assert np.asarray(state["real_cdf"])[-1] == 1


def test_the_part():
    rng, n = np.random.default_rng(0), 400
    played, steps = np.tile(np.arange(n), 2), np.tile(rng.integers(0, 900, n) * (rng.random(n) < 0.7), 2)
    tip, marked = rng.random(2 * n), rng.integers(1, 100, 2 * n)
    for part in (0.5, 0.8, 1.0):
        some = real_pass.best_part(steps, played, tip, marked, part)
        assert np.array_equal(some[:n], some[n:]) and set(np.unique(some[some != steps])) <= {0}, "whole pairs"
        assert part * steps.sum() - 1800 < some.sum() <= part * steps.sum()
    assert np.array_equal(some, steps)
    kept = real_pass.best_part(steps, played, np.where(np.arange(2 * n) % n < 20, 5.0, tip), marked, 0.3) > 0
    assert kept[:20][steps[:20] > 0].mean() > kept[20:n][steps[20:n] > 0].mean()
    rows, *_ = make()
    with tempfile.TemporaryDirectory() as store:
        np.save(store + "/tip_speed.npy", rng.random((2 * PAIRS, 2)).astype(np.float32))
        q = shared(rows, bones_store=store, practice_real_part=0.6)
    assert 0.4 < q.steps.sum() / rows.steps.sum() <= 0.6 and np.array_equal(q.steps[q.clips], rows.steps[q.clips])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
