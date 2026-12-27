"""python tests/test_real_pass.py: the pass of the worst clips through the real simulator (--practice_real_at), on the CPU with a stand-in for the physics,
and equal practice shares for the suspects of the screens (--practice_even)."""

import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic import real_pass
from xmimic.config import parse_args
from xmimic.practice import REAL, Practice

RECIPE = "--layout 1GPU --physics nabla --bones_curriculum 2 --log_every 50 --num_envs 4096 --practice_screen_at 450,900".split()


class Library:
    """100 clips of 200 frames."""

    names, clip_start = tuple(map(str, range(100))), jnp.arange(100) * 200
    clip_end, clip_id, num_frames = clip_start + 199, jnp.repeat(jnp.arange(100), 200), 20000


def test_shares():
    n, key, r = 400000, jax.random.PRNGKey(0), Practice(Library, np.arange(100), share=0.7, real=True)
    s = r.init()
    f0 = np.asarray(r.sample(Library, s, key, n))
    assert (f0 == np.asarray(Practice(Library, np.arange(100), share=0.7).sample(Library, s, key, n))).all(), "before the pass nothing changes"
    f = np.asarray(r.sample(Library, {**s, **r.fell_for_real([3, 7, 8, 9], [1, 1, 0.5, 0], 0.1)}, key, n))
    extra = f[f != f0]
    assert np.isin(extra // 200, (3, 7, 8)).all() and abs(len(extra) / n - 0.1) < 2e-3
    assert all(abs((extra // 200 == c).mean() - p) < 0.01 for c, p in ((3, 0.4), (7, 0.4), (8, 0.2))) and abs((extra % 200 == 0).mean() - 0.5) < 0.01
    assert (np.asarray(r.sample(Library, {**s, **r.fell_for_real([4], [0], 0.1)}, key, n)) == f0).all(), "no falls, no extra starts"


def test_the_state_keeps_its_form():
    r = Practice(Library, np.arange(100), real=True)
    s, form = r.init(), lambda s: {k: (v.shape, v.dtype, v.weak_type) for k, v in s.items()}  # noqa: E731
    for clips in ([], [5], np.arange(REAL + 9)):
        new = {**s, **r.fell_for_real(clips, np.arange(len(clips)) + 1.0, 0.1)}
        assert form(new) == form(s) and int((new["real_cdf"] < 1).sum()) == max(min(len(clips), REAL) - 1, 0)
    assert int(new["real_clips"][0]) == REAL + 8 and float(new["real_cdf"][-1]) == 1, "too many clips: the heaviest stay"


def test_nothing_changes_when_the_option_is_off():
    plain, off = Practice(Library, np.arange(100)), Practice(Library, np.arange(100), real=False)
    assert set(off.init()) == set(plain.init()) and not any(k.startswith("real") for k in off.init()) and parse_args([]).real_passes() == ()


def test_options():
    c = parse_args(RECIPE + ["--practice_real_at", "1200"])
    assert (c.practice_real_clips, c.practice_real_steps, c.practice_real_share, c.practice_real_near) == (4096, 600, 0.1, 1.0)
    assert c.real_passes() == (1200,) and parse_args(RECIPE + ["--practice_real_at", "1200,1450"]).real_passes() == (1200, 1450)
    for wrong in ("--practice_real_at 1210", "--practice_real_at 1200,1210", "--practice_real_at 1450,1200", "--practice_real_at x", "--practice_real_at 400", "--practice_real_at 1200 --practice_real_clips 5000", "--practice_real_at 1200 --practice_real_share 2", "--practice_real_at 1200 --practice_real_near 0", "--practice_real_at 1200 --practice_real_lead 75", "--practice_real_at 1200 --practice_real_lead 145,75", "--practice_real_at 1200 --practice_real_aim 16", "--practice_real_at 1200 --practice_real_lead 75,145 --practice_real_aim -1", "--practice_real_from_avg 1", "--practice_real_at 1200 --practice_real_from_avg 2", "--practice_even 2"):
        try:
            parse_args(RECIPE + wrong.split())
        except ValueError:
            continue
        raise AssertionError(wrong)


def test_the_loop():
    """Clip k has 10 (k + 1) frames. Clips 2 and 4 fall when they reach frame 7 and 33, clip 5 at 55, after the end of the pass."""
    frames = 10 * np.arange(1, 7)
    end = np.cumsum(frames) - 1
    fall = np.full(6, -1)
    fall[[2, 4, 5]] = end[[2, 4, 5]] - frames[[2, 4, 5]] + 1 + [7, 33, 55]
    motion = SimpleNamespace(clip_start=jnp.asarray(end - frames + 1), clip_end=jnp.asarray(end), goal=lambda f, n: f[:, None])
    mdp = SimpleNamespace(obs=lambda motion, S, a, xi, f: jnp.zeros((len(f), 3)), termination=lambda motion, S, f: jnp.isin(f, jnp.asarray(fall)))
    sim = SimpleNamespace(J=2, default_q=0.0, alpha=1.0, state=lambda d: (d,), physics_nabla=lambda d, target, xi: d + 1)
    xm = SimpleNamespace(sim=sim, mdp=mdp, ref=None, cfg=SimpleNamespace(num_envs=8, hist=4, goal_frames=1), layout=SimpleNamespace(dim=3, friction=slice(0, 1)))
    p = real_pass.RealPass(xm, motion, None)
    p._margin = lambda motion, S, f: jnp.where(f == motion.clip_start[1] + 9, 0.8, 0.1)  # clip 1 comes close at its frame 9
    p._simulator, p._start = lambda: sim, lambda *a: jnp.zeros((8, 1))
    p.program = lambda _, start_q, *rest: p._play(None, start_q, *rest)
    run = p._run
    p._play = jax.jit(lambda _, q, *rest: run(motion, q, *rest))
    with patch.object(real_pass.nets, "pi_apply", lambda pi, pi_b, hist, goal, ref, **_: jnp.zeros((8, 2))):
        fell, _, when, steps = p((None, None), [5, 4, 0, 2], 50)
        assert (fell.tolist(), when[[1, 3]].tolist(), steps) == ([False, True, False, True], [33, 7], 50)
        fell, _, when, steps = p((None, None), [5, 4, 0, 2], 600)
        assert (fell.tolist(), when[[0, 1, 3]].tolist(), steps) == ([True, True, False, True], [55, 33, 7], 55), "the pass ends with its last clip"
        fell, margin, when, steps = p((None, None), [0, 1], 600)
        assert not fell.any() and steps == 19, "19 control steps lead through 20 frames"
        np.testing.assert_allclose(margin, (0.1, 0.8))
        assert when.tolist() == [1, 9], "without a fall: the step of the largest margin"
        np.testing.assert_allclose(real_pass.weights(fell, margin, 0.6), (0, 0.5), atol=1e-6)


def test_a_clip_plays_the_same_after_another_one():
    """--practice_real_all with 3 worlds for 11 clips against one world per clip. The state, the history and the policy carry over from step to
    step in the stand-in, so a start that kept anything of the clip before would change the numbers. Clips 11 to 21 mirror 0 to 10."""
    rng, frames = np.random.default_rng(0), np.array([30, 55, 12, 80, 41, 23, 67, 18, 90, 35, 60])
    pose, length = jnp.asarray(rng.normal(size=(2 * frames.sum(), 2)), jnp.float32), np.tile(frames, 2)
    end = np.cumsum(length) - 1
    motion = SimpleNamespace(clip_start=jnp.asarray(end - length + 1), clip_end=jnp.asarray(end), goal=lambda f, n: pose[f])
    last = np.zeros(22, int)  # the control step at which the last moment of a clip ends, 0: it has none
    last[[0, 1, 13, 3, 4, 5, 6, 8, 9, 10]] = [5, 20, 3, 60, 41, 9, 30, 85, 1, 7]
    rule = SimpleNamespace(moments_in=(last > 0) * 2.0, last_moment=last)
    limit = jnp.asarray(rng.uniform(1.5, 6.0, 22), jnp.float32)[jnp.repeat(jnp.arange(22), length)]
    mdp = SimpleNamespace(obs=lambda motion, S, a, xi, f: jnp.concatenate((S[0], a, pose[f]), -1), termination=lambda motion, S, f: jnp.abs(S[0]).max(-1) > limit[f])
    sim = SimpleNamespace(J=2, default_q=0.0, alpha=1.0, practice=rule, state=lambda d: (d["q"],),
                          physics_nabla=lambda d, target, xi: {"q": 0.9 * d["q"] + 0.3 * target + 0.05 * d["warm"], "warm": d["q"] - target})  # fmt: skip

    def make(kind, worlds, *more):
        cfg = SimpleNamespace(num_envs=worlds, hist=4, goal_frames=1, practice_real_steps=70, real_kinds=lambda: (), practice_real_min_steps=0, practice_real_floor_tail=30, practice_real_part=1.0, practice_real_body=0, practice_real_arms=0, practice_real_second="")
        p = kind(SimpleNamespace(sim=sim, mdp=mdp, ref=None, cfg=cfg, layout=SimpleNamespace(dim=3, friction=slice(0, 1))), motion, None, *more)
        p._simulator, p._start = lambda: sim, lambda sim, motion, start_q, clip, frame: {"q": pose[frame], "warm": jnp.zeros((worlds, 2))}
        p._margin, run = lambda motion, S, f: jnp.abs(S[0]).max(-1) / limit[f], p._run
        play = jax.jit(lambda *rest: run(motion, None, *rest))
        p.program = lambda motion, start_q, *rest: play(*rest)
        return p

    act = lambda pi, pi_b, hist, goal, ref, *, native=False: jnp.tanh(hist.sum(1)[:, :2] + hist[:, 0, 2:4] - goal)  # noqa: E731
    with patch.object(real_pass.nets, "pi_apply", act):
        q = make(real_pass.RealQueue, 3, np.tile(np.arange(11), 2))
        assert q.clips.tolist() == [0, 1, 2, 3, 4, 5, 6, 8, 9, 10], "clip 7 has no moment, clip 2 only in its mirrored clip"
        steps = np.minimum(np.minimum(np.array([5, 20, 3, 60, 41, 9, 30, 85, 1, 7]) + 30, frames[q.clips] - 1), 70)
        fell, peak, when, total = q((None, None), q.clips, 70)
        alone = make(real_pass.RealPass, 1)
        one = [alone((None, None), [c], int(n)) for c, n in zip(q.clips, steps)]
        assert fell.tolist() == [bool(x[0][0]) for x in one]
        assert 2 < fell.sum() < 9, "some fall, some do not"
        assert when.tolist() == [int(x[2][0]) for x in one]
        np.testing.assert_array_equal(peak, [x[1][0] for x in one])
        row, world = q.place
        assert total == max(sum(x[3] for x, w in zip(one, world) if w == k) for k in range(3)), "no step is lost between two clips"
        assert (np.bincount(world, steps) <= steps.sum() / 3 + steps.max()).all() and row.max() >= 2 and np.asarray(q.table)[:, -1].max() == -1
        with np.testing.assert_raises(ValueError):
            real_pass.plan(np.ones(real_pass.ROOM * 3, int), 3)


def test_every_clip_with_a_moment():
    """The options, the last moment of every clip, and the list of a pass: the falls and margins of the table reach both clips of a pair."""
    rows = np.array([[1, 20, 0, 9], [1, 21, 30, 40], [2, 20, 50, 70], [6, 90, 10, 10]], np.int32)
    r = Practice(Library, np.arange(100), moments=rows, moment_share=0.1)
    assert (r.last_moment[[19, 20, 21, 90]].tolist(), r.moments_in[[19, 20, 21, 90]].tolist()) == ([0, 70, 40, 10], [0, 2, 1, 1])
    plain = [x for x in RECIPE if x not in ("--practice_screen_at", "450,900")] + "--practice_real_at 850 --bones_store x --nabla_defer 1".split()
    c = parse_args([*plain, *"--practice_moments 0:0.3 --practice_real_all 1 --practice_real_steps 1000".split()])
    assert c.real_alone and not c.practice_screen_enabled and not parse_args(RECIPE).real_alone
    for wrong in ("--practice_real_all 1", "--practice_moments 0:0.3 --practice_real_all 2", "--practice_moments 0:0.3 --practice_postures 0:0.1 --practice_real_rare 1 --practice_real_all 1"):
        with np.testing.assert_raises(ValueError):
            parse_args(plain + wrong.split())
    with np.testing.assert_raises(ValueError):
        parse_args([*RECIPE, *"--bones_store x --nabla_defer 1 --practice_moments 0:0.3 --practice_real_all 1".split()])
    played = np.array([0, 1, 2, 0, 1, 2])
    p = real_pass.RealQueue.__new__(real_pass.RealQueue)
    cfg = SimpleNamespace(practice_real_clips=1, practice_real_steps=600, practice_real_near=1.0, practice_real_close="", practice_real_by_margin=0, practice_real_body=0, practice_real_arms=0, practice_real_share=0.1, practice_first_pose=0, practice_real_aim=0, real_lead=lambda: (0, 0))
    p.xm = SimpleNamespace(cfg=cfg, sim=SimpleNamespace(practice=SimpleNamespace(fell_for_real=lambda clips, weight, *a: weight)))
    p.fell, p.margin, p.when, p.played = np.zeros(6, bool), np.zeros(6, np.float32), np.zeros(6, np.int32), np.zeros(6, bool)
    p.found = []
    p.clips, p.place, p.table = np.array([0, 2]), (np.array([1, 0]), np.array([0, 0])), None
    p.motion = p.start_q = None
    p.program = lambda *a: (np.array([[False], [True], [False]]), np.array([[0.4], [1.2], [0.0]]), np.array([[33], [8], [0]]), 41)
    assert p.book((None, None), np.arange(6.0), played).tolist() == [1, 0, 0, 1, 0, 0]
    assert p.when.tolist() == [8, 0, 33, 8, 0, 33] and p.report == "clips=2 falls=1 (again: 0 of 0) listed=2 steps=41"
    with tempfile.TemporaryDirectory() as folder:
        p.save(folder, (850,))
        z = dict(np.load(folder + "/real_pass_000850.npz"))
        assert {k: x.tolist() for k, x in z.items() if k != "margin"} == {"fell": [1, 0, 0, 1, 0, 0], "when": [8, 0, 33, 8, 0, 33], "played": [1, 0, 1, 1, 0, 1], "weight": [1, 0, 0, 1, 0, 0]}
        np.testing.assert_allclose(z["margin"], (1.2, 0, 0.4, 1.2, 0, 0.4))


def test_both_clips_of_the_pairs_with_some_kinds():
    """Clips 4 to 7 are the mirrored clips of 0 to 3. Kinds 1 and 2: pairs 0 (by its own clip) and 1 (by its mirrored one); clip 5 has no other
    moment, clip 4 none at all, so it does not play. Pair 2 has kind 3 only."""
    played, start = np.array([0, 1, 2, 3, 0, 1, 2, 3]), np.arange(8) * 100
    rows = np.array([[1, 0, 0, 20], [2, 5, 50, 60], [3, 0, 30, 40], [3, 1, 5, 9], [3, 2, 0, 9], [3, 6, 0, 9]], np.int32)
    library = SimpleNamespace(names=tuple(map(str, range(8))), clip_start=jnp.asarray(start), clip_end=jnp.asarray(start + 99))
    rule = Practice(library, np.arange(8), moments=rows, moment_share=0.1, real=True)
    cfg = parse_args([x for x in RECIPE if x not in ("--practice_screen_at", "450,900")] + "--practice_real_at 850 --bones_store x --nabla_defer 1 --practice_moments 0:0.3 --practice_real_all 1 --practice_real_kinds 1,2".split())
    assert cfg.real_kinds() == (1, 2) and parse_args([]).real_kinds() == ()
    p = real_pass.RealQueue(SimpleNamespace(cfg=cfg, sim=SimpleNamespace(practice=rule), layout=SimpleNamespace(dim=3, friction=slice(0, 1))), library, None, played)
    table = np.asarray(p.table)
    assert p.both and p.clips.tolist() == [0, 1, 5] and dict(zip(table[0][p.place].tolist(), table[1][p.place].tolist())) == {0: 70, 1: 139, 5: 590}
    out = {0: (False, 0.95, 60), 1: (False, 0.5, 12), 5: (True, 1.3, 55)}
    p.program = lambda *a: tuple(np.array([[out[c][k] if c >= 0 else 0 for c in row] for row in table[0]], (bool, np.float32, np.int32)[k]) for k in range(3)) + (90,)
    s = p.book((None, None), p.scores(rule, 0), played)
    assert np.flatnonzero(p.fell).tolist() == [1, 5] and p.when.tolist() == [60, 55, 0, 0, 0, 55, 0, 0], "both clips of the pair, at the step of the fall"
    assert sorted(np.asarray(s["real_clips"])[:2].tolist()) == [1, 5] and np.asarray(s["real_fall"])[:2].tolist() == [55, 55]
    x = p.found[0]
    assert (x["fell"].nonzero()[0].tolist(), x["played"].nonzero()[0].tolist(), x["when"].tolist()) == ([5], [0, 1, 5], [60, 12, 0, 0, 0, 55, 0, 0]) and x["weight"].nonzero()[0].tolist() == [1, 5]
    plain = "--practice_real_at 850 --practice_real_kinds 1,2".split()
    for wrong in (plain, ["--practice_moments", "0:0.3", "--practice_real_all", "1", "--practice_real_at", "850", "--practice_real_kinds", "1,x"], ["--practice_moments", "0:0.3", "--practice_real_all", "1", "--practice_real_at", "850", "--practice_real_kinds", "0"]):
        with np.testing.assert_raises(ValueError):
            parse_args([x for x in RECIPE if x not in ("--practice_screen_at", "450,900")] + "--bones_store x --nabla_defer 1".split() + wrong)


def test_the_stored_program_of_the_initial_state():
    """It is found by the form of its inputs. Two runs whose states differ must not find the same one."""
    form = lambda r: jax.tree.map(lambda x: (jnp.shape(x), jnp.result_type(x)), r.inputs())  # noqa: E731
    rules = [Practice(Library, np.arange(100), real=real, even=even) for real in (False, True) for even in (False, True)]
    for r in rules:
        assert set(r.init()) == set(r.inputs()) | {"falls", "distance"} and set(r.init(r.inputs())) == set(r.init())
    assert len({str(sorted(form(r).items())) for r in rules}) == 4


def test_a_pass_for_both_clips_of_a_pair():
    """Clips 3 to 5 are the mirrored clips of 0 to 2. Two clips play: those whose pair holds the highest scores."""
    seen, played = [], np.array([0, 1, 2, 0, 1, 2])
    cfg = SimpleNamespace(practice_real_clips=2, practice_real_steps=600, practice_real_near=1.0, practice_real_close="", practice_real_by_margin=0, practice_real_body=0, practice_real_arms=0, practice_real_share=0.1, practice_first_pose=0, practice_real_aim=0, real_lead=lambda: (0, 0))
    p = real_pass.RealPass.__new__(real_pass.RealPass)
    p.xm = SimpleNamespace(cfg=cfg, sim=SimpleNamespace(practice=SimpleNamespace(fell_for_real=lambda clips, weight, *a: weight)))
    p.fell, p.margin, p.when, p.played = np.zeros(6, bool), np.zeros(6, np.float32), np.zeros(6, np.int32), np.zeros(6, bool)
    p.found = []
    p.__class__ = type("Fake", (real_pass.RealPass,), {"__call__": lambda self, policy, clips, steps: seen.append(clips.tolist()) or (clips == 2, np.where(clips == 2, 1.0, 0.3), clips + 7, 50)})
    scores = np.array([0.5, 0.1, 0.2, 0.0, 0.3, 0.9])
    assert p.book(None, scores, played).tolist() == [0, 0, 1, 0, 0, 1] and seen == [[2, 0]] and p.when.tolist() == [7, 0, 9, 7, 0, 9]
    assert scores.tolist() == [0.5, 0.1, 0.2, 0.0, 0.3, 0.9] and "falls=1" in p.report and "listed=2" in p.report
    # With 2, a later pass plays the clips with the most risky moments that have not played: clip 2 fell and plays again, 1 is new, 0 has played
    practice = SimpleNamespace(rarity=scores, moments_in=np.array([9.0, 1.0, 5.0, 9.0, 1.0, 5.0]))
    assert p.played.tolist() == [True, False, True, True, False, True] and p.scores(practice, 1) is scores and p.scores(practice, 2).tolist() == [0, 1, 0, 0, 1, 0]
    p.book(None, p.scores(practice, 2), played)
    assert seen[1] == [2, 1] and p.played.all()
    p.played[:] = False
    assert p.scores(practice, 2) is scores, "the first pass"
    # Clip 0 passed with a margin of 0.3 at step 7: it gets half of what the two clips that fell have together, its mirrored clip 3 nothing
    p.xm.sim.practice.twin, cfg.practice_real_close = played, "1,6"
    for after, extra in ((6, 1), (7, 0)):
        p.fell, p.margin, p.when, cfg.real_close = np.zeros(6, bool), np.zeros(6, np.float32), np.zeros(6, np.int32), lambda after=after: (1, after)
        assert p.book(None, scores, played).tolist() == [extra, 0, 1, 0, 0, 1]


def test_the_rarest_postures():
    seen = np.array([[3, 20, 0, 9], [90, 20, 30, 40], [90, 21, 300, 300], [90, 22, 10, 700]], np.int32)
    r = Practice(SimpleNamespace(names=Library.names, clip_start=jnp.arange(100) * 1000, clip_end=jnp.arange(100) * 1000 + 999), np.arange(100), postures=seen, posture_share=0.1)
    np.testing.assert_allclose(r.rarity[[19, 20, 21, 22]], (0, 4 / 3, 1 / 3, 1 / 3))
    plain = [x for x in RECIPE if x not in ("--practice_screen_at", "450,900")] + "--practice_real_at 900 --bones_store x --nabla_defer 1".split()
    c = parse_args(plain + "--practice_postures 0:0.15 --practice_real_rare 1".split())
    assert c.real_passes() == (900,) and not c.practice_screen_enabled and not c.screen_due(900, 40.0, -1e9, -1)
    assert parse_args([*plain, *"--practice_postures 0:0.15 --practice_moments 0:0.3 --practice_real_rare 2 --practice_real_at 900,950".split()]).real_passes() == (900, 950)
    for wrong in ("--practice_postures 0:0.15 --practice_real_rare 2 --practice_real_at 900,950".split(), "--practice_postures 0:0.15 --practice_moments 0:0.3 --practice_real_rare 2".split(), "--practice_postures 0:0.15 --practice_real_rare 3".split(), [], ["--practice_real_rare", "1"], "--practice_postures 0:0.15".split(), "--practice_postures 0:0.15 --practice_real_rare 2".split()):
        try:
            parse_args(plain + wrong)
        except ValueError:
            continue
        raise AssertionError(wrong)


def test_equal_shares():
    n, key, r = 400000, jax.random.PRNGKey(0), Practice(Library, np.arange(100), share=0.7, even=True)
    s = r.init()
    s["falls"] = s["falls"].at[50].set(9.0)  # the risk rule prefers this clip, the list does not have it
    f0 = np.asarray(r.sample(Library, s, key, n))
    assert (f0 == np.asarray(Practice(Library, np.arange(100), share=0.7).sample(Library, s, key, n))).all(), "before the first screen nothing changes"
    new = {**s, **r.evenly([3, 7])}
    assert {k: (v.shape, v.dtype, v.weak_type) for k, v in new.items()} == {k: (v.shape, v.dtype, v.weak_type) for k, v in s.items()}
    clip = np.asarray(r.sample(Library, new, key, n)) // 200
    assert all(abs((clip == c).mean() - (0.35 + 0.003)) < 3e-3 for c in (3, 7)) and abs((clip == 50).mean() - 0.003) < 1e-3
    assert "even" not in Practice(Library, np.arange(100)).init()


def test_a_later_pass_adds_its_falls():
    """Eight clips, five worlds. Clip 6 falls in the first pass, clip 1 comes close; both play again although their scores are low now."""
    rule = Practice(Library, np.arange(100), real=True)
    cfg = SimpleNamespace(num_envs=5, practice_real_clips=5, practice_real_steps=600, practice_real_near=1.0, practice_real_close="", practice_real_by_margin=0, practice_real_body=0, practice_real_arms=0, practice_real_share=0.1, practice_first_pose=0, practice_real_aim=0, real_lead=lambda: (75, 145))
    xm = SimpleNamespace(cfg=cfg, sim=SimpleNamespace(practice=rule), layout=SimpleNamespace(dim=3, friction=slice(0, 1)))
    p = real_pass.RealPass(xm, SimpleNamespace(clip_start=jnp.arange(8)), None)
    played = []

    def program(motion, start_q, pi, pi_b, clip, steps):
        played.append(clip.tolist())
        fell = jnp.isin(clip, jnp.array([[6], [2]][len(played) - 1]))
        return fell, jnp.where(fell, 1.1, jnp.where(clip == 1, 0.95, 0.3)), jnp.where(fell, 200, 50) + clip, 600

    p.program = program
    listed = lambda s: set(np.asarray(s["real_clips"])[: int((s["real_cdf"] < 1).sum()) + 1].tolist())  # noqa: E731
    assert listed(p.book((None, None), np.array([0, 9, 1, 2, 3, 4, 8, 7.0]))) == {6} and played[0] == [1, 6, 7, 5, 4]
    s = p.book((None, None), np.array([7, 0, 9, 8, 1, 1, 0, 1.0]))
    assert sorted(played[1][:2]) == [1, 6] and played[1][2:] == [2, 3, 0] and listed(s) == {2, 6} and abs(float(s["real_share"]) - 0.1) < 1e-6
    assert "falls=1 (again: 0 of 1) listed=2" in p.report
    assert dict(zip(s["real_clips"].tolist(), s["real_fall"].tolist())) == {6: 206, 2: 202, 0: 0} and s["real_lead"].tolist() == [75, 145]
    with tempfile.TemporaryDirectory() as folder:
        p.save(folder, (850, 900))
        one, two = (np.load(f"{folder}/real_pass_000{k}.npz") for k in (850, 900))
        assert [np.flatnonzero(x["fell"]).tolist() for x in (one, two)] == [[6], [2]] and [np.flatnonzero(x["weight"]).tolist() for x in (one, two)] == [[6], [2, 6]]
        assert np.flatnonzero(one["played"]).tolist() == [1, 4, 5, 6, 7] and not two["played"][[4, 5, 7]].any() and two["when"][2] == 202


def test_an_aim_after_the_fall():
    """--practice_real_aim 16: the falls at step 100 of clip 1 and at 190 of clip 2, which has 199 steps, count from 116 and 199, the one at step 30 of clip 3 stays."""
    cfg = SimpleNamespace(num_envs=4, practice_real_clips=4, practice_real_steps=600, practice_real_near=1.0, practice_real_close="", practice_real_by_margin=0, practice_real_body=0, practice_real_arms=0, practice_real_share=0.1, practice_first_pose=0, practice_real_aim=16, real_lead=lambda: (75, 145))
    xm = SimpleNamespace(cfg=cfg, sim=SimpleNamespace(practice=Practice(Library, np.arange(100), real=True)), layout=SimpleNamespace(dim=3, friction=slice(0, 1)))
    p = real_pass.RealPass(xm, SimpleNamespace(clip_start=200 * jnp.arange(4), clip_end=200 * jnp.arange(4) + 199), None)
    p.program = lambda motion, start_q, pi, pi_b, clip, steps: (clip > 0, jnp.ones(4), jnp.array([50, 100, 190, 30])[clip], 600)
    s = p.book((None, None), np.zeros(4))
    assert dict(zip(s["real_clips"].tolist()[:3], s["real_fall"].tolist())) == {1: 116, 2: 199, 3: 30} and p.when.tolist() == [50, 100, 190, 30]


def test_the_policy_goes_on_from_its_average():
    carry = {"pi": {"w": jnp.zeros(3)}, "avg": ({"w": jnp.arange(3.0)}, "normalizers"), "opt_pi": "momentum", "pi_b": "live"}
    new = real_pass.from_average(carry)
    assert new["pi"]["w"].tolist() == [0, 1, 2] and all(new[k] is carry[k] for k in ("avg", "opt_pi", "pi_b"))
    assert new["pi"]["w"].unsafe_buffer_pointer() != carry["avg"][0]["w"].unsafe_buffer_pointer(), "a copy: the program gives the memory of its inputs away"


def test_starts_before_the_fall():
    """Falls at step 160 of clip 3 and at step 90 of clip 7."""
    n, key, r = 200000, jax.random.PRNGKey(0), Practice(Library, np.arange(100), share=0.0, real=True)
    s = {**r.init(), **r.fell_for_real([3, 7], [1, 1], 1.0, [160, 90], (75, 145))}
    f = np.asarray(r.sample(Library, s, key, n))
    a, b = f[f // 200 == 3] % 200, f[f // 200 == 7] % 200
    assert (a.min(), a.max(), b.min(), b.max()) == (15, 85, 0, 15) and abs((b == 0).mean() - 56 / 71) < 0.01 and abs(a.mean() - 50) < 0.3
    f = np.asarray(r.sample(Library, s, key, n, imagined=True))
    a, b = f[f // 200 == 3] % 200, f[f // 200 == 7] % 200
    assert (a.min(), a.max(), b.min(), b.max()) == (15, 160, 0, 90) and abs(len(a) / n - 0.5) < 0.01


def test_weights():
    fell, margin = np.array([True, False, False, False]), np.array([1.3, 0.99, 0.7, 0.2])
    np.testing.assert_allclose(real_pass.weights(fell, margin, 1.0), (1, 0, 0, 0))
    np.testing.assert_allclose(real_pass.weights(fell, margin, 0.6), (1, 0.975, 0.25, 0), atol=1e-6)


def test_the_closest_passes():
    """Clips 0 and 1 are a pair, 2 and 3, and so on."""
    fell, twin = np.arange(10) == 1, np.arange(10) // 2 * 2
    margin = np.array([0.99, 1, 0.95, 0.7, 0.8, 0.91, 0.92, 0.93, 0.5, 0])
    when = np.array([80, 90, 32, 33, 40, 50, 90, 90, 52, 0])
    near = lambda count, after: real_pass.closest(fell, margin, when, twin, count, after).tolist()  # noqa: E731
    assert near(9, 32) == [7, 5, 3, 8], "the closer one of each pair, clip 2 too early, nothing from the pair that fell"
    assert near(2, 32) == [7, 5] and near(0, 32) == [] and near(9, 100) == [] and near(9, 0)[0] == 2
    rare = [*RECIPE, "--practice_real_at", "900", "--practice_screen_at", "450"]
    assert parse_args(rare).real_close() == (0, 0) and parse_args([*rare, "--practice_real_close", "64,32"]).real_close() == (64, 32)
    for bad in ("0,32", "64", "64,-1", "a,b"):
        with np.testing.assert_raises(ValueError):
            parse_args([*rare, "--practice_real_close", bad])


def test_the_screen_names_the_suspects():
    from xmimic.screen import Screen

    s = Screen.__new__(Screen)
    s.high, s.played = np.array([0.1, 0.9, 0.0, 0.5], np.float32), np.array([0, 1, 1, 3])  # clip 2 is the twin of clip 1
    assert s.suspects(3).tolist() == [1, 2, 3]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("OK", name)
