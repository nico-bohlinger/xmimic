"""--practice_real_second, on the CPU with a stand-in for the physics: python tests/test_second_look.py"""

import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic import real_pass
from xmimic.aot_cache import _TRANSIENT_NON_STRUCTURAL_CFG
from xmimic.config import parse_args
from xmimic.practice import Practice

PLAIN = "--layout 1GPU --physics nabla --bones_curriculum 2 --log_every 50 --bones_store x --nabla_defer 1 --practice_moments 0:0.3 --practice_real_at 850 --practice_real_all 1".split()
FULL = PLAIN + "--practice_real_kinds 1,2 --practice_real_close 3,5 --practice_real_body 3 --practice_real_min_steps 8 --practice_real_steps 200 --practice_real_lead 75,145".split()
PAIRS, BUDGET = 80, 130


def test_options():
    assert parse_args([]).real_second() == (-1, 0) and parse_args(FULL + ["--practice_real_second", "950,600"]).real_second() == (950, 600)
    for wrong in ("950", "950,x", "950,0", "975,600", "850,600", "800,600"):
        with np.testing.assert_raises(ValueError):
            parse_args(FULL + ["--practice_real_second", wrong])
    for base in (PLAIN, FULL + ["--practice_real_at", "850,900"], FULL + ["--practice_real_body", "0"]):
        with np.testing.assert_raises(ValueError):
            parse_args(base + ["--practice_real_second", "950,600"])
    assert "practice_real_second" in _TRANSIENT_NON_STRUCTURAL_CFG, "the compiled programs do not depend on it"


def test_fill():
    rng = np.random.default_rng(0)
    for worlds, budget, longest in ((64, 600, 600), (64, 600, 60), (5, 100, 90)):  # the second: rows with too many clips for a table
        steps = rng.integers(30, longest + 1, 4000)
        order = rng.permutation(4000)
        groups = order[:20], order[20:1500], order[1500:]
        clips, (row, world) = real_pass.fill(groups, steps, worlds, budget)
        load = np.bincount(world, steps[clips], worlds)
        assert load.max() <= budget and row.max() < real_pass.ROOM - 1 and len(set(zip(row, world))) == len(clips) == len(set(clips.tolist()))
        inside = [np.isin(g, clips) for g in groups]
        assert all(i[: i.sum()].all() for i in inside), "every group in its order"
        if worlds == 64:
            assert inside[0].all()
            if longest == 600:
                rest = load.sum() - steps[groups[0]].sum()
                assert load.sum() > 0.93 * worlds * budget and abs(steps[groups[1][inside[1]]].sum() / rest - real_pass.LEFT_OUT) < 0.03
    clips, _ = real_pass.fill((np.arange(3), np.arange(0), np.arange(3, 9)), np.full(9, 50), 64, 600)
    assert clips.tolist() == list(range(9)), "all of a small library"


def make():
    """A library of PAIRS clips and their mirrored ones, with a policy that is two numbers, and its RealQueue with 24 worlds."""
    rng, n = np.random.default_rng(1), 2 * PAIRS
    length = np.tile(rng.integers(25, 170, PAIRS), 2)
    end = np.cumsum(length) - 1
    pose = jnp.asarray(rng.normal(size=(length.sum(), 2)), jnp.float32)
    motion = SimpleNamespace(names=[f"c{k}{m}" for m in ("", "_M") for k in range(PAIRS)], clip_start=jnp.asarray(end - length + 1), clip_end=jnp.asarray(end), goal=lambda f, n: pose[f])
    first = rng.integers(0, length - 20)
    rows = np.stack((rng.integers(1, 3, n), np.arange(n), first, first + rng.integers(1, 20, n)), 1)
    rows = rows[np.argsort(rows[:, 0], kind="stable")].astype(np.int32)
    rule = Practice(motion, np.arange(n), moments=rows, moment_share=0.1, real=True)
    cfg = parse_args(FULL + ["--num_envs", "24", "--practice_real_clips", "24", "--practice_real_second", f"950,{BUDGET}"])
    limit = jnp.asarray(rng.uniform(4.0, 14.0, n), jnp.float32)[jnp.repeat(jnp.arange(n), jnp.asarray(length))]
    mdp = SimpleNamespace(obs=lambda motion, S, a, xi, f: jnp.concatenate((S[0], a, pose[f]), -1), termination=lambda motion, S, f: jnp.abs(S[0]).max(-1) > limit[f])
    sim = SimpleNamespace(J=2, default_q=0.0, alpha=1.0, practice=rule, state=lambda d: (d["q"],),
                          physics_nabla=lambda d, target, xi: {"q": 0.9 * d["q"] + 0.3 * target + 0.05 * d["warm"], "warm": d["q"] - target})  # fmt: skip

    def queue(worlds, kind, *more):
        xm = SimpleNamespace(sim=sim, mdp=mdp, ref=None, cfg=SimpleNamespace(**{**vars(cfg), "num_envs": worlds, "hist": 4, "goal_frames": 1}), layout=SimpleNamespace(dim=3, friction=slice(0, 1)))
        for name in ("real_kinds", "real_second", "real_close", "real_lead"):
            setattr(xm.cfg, name, getattr(cfg, name))
        p = kind(xm, motion, None, *more)
        p._simulator, p._start = lambda: sim, lambda sim, motion, start_q, clip, frame: {"q": pose[frame], "warm": jnp.zeros((worlds, 2))}
        p._margin, run = lambda motion, S, f: jnp.abs(S[0]).max(-1) / limit[f], p._run
        p.play = jax.jit(lambda *rest: run(motion, None, *rest))
        p.program = lambda motion, start_q, *rest: p.play(*rest)
        return p

    return queue(24, real_pass.RealQueue, np.tile(np.arange(PAIRS), 2)), queue(1, real_pass.RealPass), rule, length


ACT = lambda pi, pi_b, hist, goal, ref, **_: pi * jnp.tanh(hist.sum(1)[:, :2] + hist[:, 0, 2:4] - goal)  # noqa: E731


@patch.object(real_pass.nets, "pi_apply", ACT)
@patch.object(real_pass, "body_mse", lambda mdp, motion, S, f: jnp.square(S[0][:, 0]))
def test_the_second_look():
    q, alone, rule, length = make()
    before, after = (jnp.ones(2), None), (jnp.asarray([2.0, 0.8]), None)
    s1 = q.book(before, q.scores(rule, 0), np.tile(np.arange(PAIRS), 2))
    first, list1, clips1, error1 = {k: v.copy() for k, v in q.found[0].items()}, q.listed.copy(), q.clips.copy(), q.body_error.copy()
    fell1, margin1 = q.fell.copy(), q.margin.copy()
    s2 = q.second(after)
    assert q.play._cache_size() == 1, "one compiled program for both passes"
    assert {k: (v.shape, v.dtype) for k, v in s1.items()} == {k: (v.shape, v.dtype) for k, v in s2.items()}, "the form of the practice state stays"
    second, twin = q.found[1], np.tile(np.arange(PAIRS), 2)
    clips = np.flatnonzero(second["played"])
    assert all((q.found[0][k] == v).all() for k, v in first.items()), "what the first pass found stays as it was"

    # who plays: nobody longer than the budget, the list with its twins, clips that the first pass left out, and no clip without a moment
    row, world = q.second_place
    assert np.bincount(world, q.short[clips], 24).max() <= BUDGET and (np.minimum(rule.last_moment + 30, length - 1)[clips] <= q.short[clips]).all()
    listed = list1 | list1[(np.arange(2 * PAIRS) + PAIRS) % (2 * PAIRS)]
    assert listed[clips].any() and np.isin(clips, q.left).any() and not np.isin(q.left, clips1).any() and np.isin(clips, clips1[~listed[clips1]]).any()
    others = [c for c in q.clips[np.argsort(-error1[q.clips], kind="stable")] if q.fits[c] and not listed[c]]
    inside = np.isin(others, clips)
    assert inside[: inside.sum()].all() and not inside.all(), "the largest body errors first"

    # each play is that of a world of its own
    for c in clips:
        fell, peak, when, _ = alone(after, [c], int(q.short[c]))
        assert (bool(fell[0]), int(when[0])) == (bool(second["fell"][c]), int(second["when"][c])) and np.isclose(peak[0], second["margin"][c], rtol=1e-5)

    # the list: the falls of both passes, on both clips of a pair; margins and errors of the last play
    union = fell1 | second["fell"]
    assert (q.fell == (union | union[(np.arange(2 * PAIRS) + PAIRS) % (2 * PAIRS)])).all() and (second["fell"] & ~fell1).any() and (fell1 & ~second["fell"])[clips].any()
    safe, old = ~q.fell, np.setdiff1d(np.arange(2 * PAIRS), clips)
    assert (q.margin[clips][safe[clips]] == second["margin"][clips][safe[clips]]).all() and (q.margin[old][safe[old]] == margin1[old][safe[old]]).all()
    assert (q.body_error[old] == error1[old]).all() and (q.body_error[clips] != error1[clips]).all()
    weight = second["weight"]
    assert (weight[q.fell] == 1).all() and set(np.asarray(s2["real_clips"])[: (weight > 0).sum()].tolist()) == set(np.flatnonzero(weight).tolist())
    near = np.flatnonzero((weight > 0) & ~q.fell)
    assert len(near) and np.allclose(weight[near].sum(), q.fell.sum() / 2) and not q.fell[twin[near]].any()
    assert "new:" in q.report and f"clips={len(clips)} " in q.report


@patch.object(real_pass.nets, "pi_apply", ACT)
@patch.object(real_pass, "body_mse", lambda mdp, motion, S, f: jnp.square(S[0][:, 0]))
def test_save():
    q, _, rule, _ = make()
    q.book((jnp.ones(2), None), q.scores(rule, 0), np.tile(np.arange(PAIRS), 2))
    q.second((jnp.asarray([2.0, 0.8]), None))
    with tempfile.TemporaryDirectory() as folder:
        q.save(folder, (850, 950), {"falls": jnp.arange(4.0), "distance": jnp.ones(4), "share": 0.7})
        assert sorted(os.listdir(folder)) == ["practice_end.npz", "real_pass_000850.npz", "real_pass_000950.npz"]
        end = np.load(folder + "/practice_end.npz")
        assert set(end.files) == {"falls", "distance"} and end["falls"].tolist() == [0, 1, 2, 3]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("OK", name)
