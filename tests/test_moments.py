"""python tests/test_moments.py: practice starts before the moments at which policies fall most (--practice_moments), on the CPU."""

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic.config import parse_args
from xmimic.moment_kinds import DEEP, FALLS, KINDS, ON_FLOOR, moment_kinds, starts_inside, stretches
from xmimic.practice import MOMENT_LEAD, MOMENTS, Practice
from xmimic.screen import Screen

RECIPE = "--layout 1GPU --physics nabla --bones_store /store --log_every 50 --num_envs 4096 --bones_curriculum 2".split()


class Library:
    """100 clips of 1,000 frames."""

    names, clip_start = tuple(map(str, range(100))), jnp.arange(100) * 1000
    clip_end, clip_id, num_frames = clip_start + 999, jnp.repeat(jnp.arange(100), 1000), 100000


# kind, clip, first step, last step. Clip 5 has its moment at the very beginning; no moment of kind 5. Clip 12 starts inside the floor
ROWS = np.array([[1, 5, 20, 40], [1, 6, 500, 544], [2, 7, 300, 320], [3, 8, 400, 429], [4, 9, 200, 799], [6, 10, 600, 640], [6, 11, 950, 999], [7, 12, 0, 0]], np.int32)


def rule(share):
    return Practice(Library, np.arange(100), share=0.7, moments=ROWS, moment_share=share)


def test_draw():
    n, key, plain = 400000, jax.random.PRNGKey(0), Practice(Library, np.arange(100), share=0.7)
    f0 = np.asarray(plain.sample(Library, plain.init(), key, n))
    assert (np.asarray(rule(0.0).sample(Library, rule(0.0).init(), key, n)) == f0).all(), "without a share nothing changes"
    r = rule(0.2)
    f = np.asarray(r.sample(Library, r.init(), key, n))
    new = f[f != f0]
    clip, step = new // 1000, new % 1000
    assert abs(len(new) / n - 0.2) < 3e-3 and set(clip) == {5, 6, 7, 8, 9, 10, 11, 12}
    total = sum(FALLS) - FALLS[4]  # the library has no moment of this kind
    for clips, kind in (((5, 6), 0), ((7,), 1), ((8,), 2), ((9,), 3), ((10, 11), 5), ((12,), 6)):
        assert abs(np.isin(clip, clips).mean() - FALLS[kind] / total) < 0.01, KINDS[kind]
    assert abs((clip == 5).sum() / (clip == 6).sum() - 1) < 0.03, "every moment of a kind is equally likely"
    low, high = MOMENT_LEAD
    assert (step[clip == 5] == 0).all(), "no room before the moment: the first frame"
    assert (step[clip == 12] == 0).all(), "a clip that starts inside the floor starts exactly on its first frame"
    assert step[clip == 6].min() == 500 - high and step[clip == 6].max() == 544 - low and abs(step[clip == 6].mean() - (522 - (low + high) / 2)) < 0.5
    late = step[clip == 9] >= 799 - 49 - high  # half of the draws aim at the last 50 steps on the floor, and 95 % of the others at an earlier one
    assert 0.5 < late.mean() < 0.72 and step[clip == 9].min() < 200 - low


def test_the_way_up_from_the_floor():
    """--practice_moment_tail 150: the stretch on the floor (clip 9, 200 to 799) goes on to 949, its late half still begins 50 steps before the old end. Clip 13 has
    no room for all of it. A tail of 0 as data gives the draws of the rule without one."""
    rows = np.concatenate((ROWS[:5], [[4, 13, 900, 960], [5, 14, 300, 310]], ROWS[5:])).astype(np.int32)
    make = lambda tail: Practice(Library, np.arange(100), share=0.7, moments=rows, moment_share=1.0, moment_tail=tail)  # noqa: E731
    r, usual, key, n = make(150), make(0), jax.random.PRNGKey(3), 400000
    draw = lambda s: np.asarray(r.sample(Library, s, key, n))  # noqa: E731
    f, f0 = draw(r.init()), draw(usual.init())
    assert "moment_tail" not in usual.init() and (draw({**usual.init(), "moment_tail": jnp.int32(0)}) == f0).all()
    clip, (low, high) = f // 1000, MOMENT_LEAD
    assert (f[~np.isin(clip, (9, 13, 14))] == f0[~np.isin(clip, (9, 13, 14))]).all() and (clip == f0 // 1000).all(), "the other kinds stay"
    step = {k: f[clip == k] % 1000 for k in (9, 13, 14)}
    for clip, first, last in ((9, 200, 949), (13, 900, 999), (14, 300, 460)):  # (the corners themselves are rare)
        assert 0 <= step[clip].min() - (first - high) < 9 and 0 <= last - low - step[clip].max() < 9, clip
    late = (step[9] > 799 - low).mean()  # beyond the old end: three quarters of the late half, a fifth of the others, less what the lead takes
    assert 0.3 < late < 0.5, late


def test_imagined_starts_cover_the_way():
    r = rule(1.0)
    f = np.asarray(r.sample(Library, r.init(), jax.random.PRNGKey(1), 200000, imagined=True))
    step = f[f // 1000 == 6] % 1000
    assert step.min() == 500 - MOMENT_LEAD[1] and step.max() == 544
    assert (f[f // 1000 == 12] == 12000).all() and (f == 12000).any()


def test_a_shorter_imagined_lead():
    """Only the starts of imagined rollouts move, for the moments and for the postures."""
    rows = np.array([[1, 6, 500, 500], [2, 7, 300, 300]], np.int32)
    make = lambda lead: Practice(Library, np.arange(100), share=0.7, moments=ROWS, moment_share=0.5, postures=rows, posture_share=0.5, imagined_lead=lead)  # noqa: E731
    near, usual, key = make((24, 72)), make(None), jax.random.PRNGKey(2)
    draw = lambda r, imagined: np.asarray(r.sample(Library, r.init(), key, 200000, imagined=imagined))  # noqa: E731
    assert (draw(near, False) == draw(usual, False)).all(), "resets of the simulator stay as they are"
    for r, low, high in ((near, 24, 72), (usual, 0, MOMENT_LEAD[1])):
        step = {clip: f[f // 1000 == clip] % 1000 for f in (draw(r, True),) for clip in (7, 8)}  # clip 7: moment at 300 to 320 and posture at 300, clip 8: moment at 400 to 429
        assert (step[7].min(), step[7].max()) == (300 - high, 320 - low) and (step[8].min(), step[8].max()) == (400 - high, 429 - low)
    postures = Practice(Library, np.arange(100), share=0.0, postures=rows, posture_share=1.0, imagined_lead=(24, 72))
    step = draw(postures, True) % 1000
    assert set(np.unique(step)) == {*range(428, 477), *range(228, 277)}
    lead = lambda *x: parse_args([*RECIPE, "--practice_moments", "0:0.2", *x]).imagined_lead()  # noqa: E731
    assert lead() is None and lead("--practice_imagined_lead", "24,72") == (24, 72)
    for bad in ("72,24", "24", "-1,5", "a,b"):
        with np.testing.assert_raises(ValueError):
            lead(f"--practice_imagined_lead={bad}")
    with np.testing.assert_raises(ValueError):
        parse_args([*RECIPE, "--practice_imagined_lead", "24,72"])


def test_an_episode_passes_the_moment():
    """The shortest episode cap of the recipe is 150 control steps."""
    assert MOMENT_LEAD[1] < 150


def test_schedule():
    c = parse_args(RECIPE + ["--practice_moments", "0:0.3,1200:0.2"])
    phases = Practice.share_phases(c.start_phases("moment"))
    share = lambda it: round(float(Practice.share_now({}, jnp.int32(it), "moment", phases)["moment_share"]), 6)  # noqa: E731
    assert [share(k) for k in (0, 1199, 1200, 1650)] == [0.3, 0.3, 0.2, 0.2]
    phases = Practice.share_phases(parse_args(RECIPE + ["--practice_moments", "1200:0.2"]).start_phases("moment"))
    assert [share(k) for k in (0, 1199, 1200)] == [0.0, 0.0, 0.2]
    s, form = rule(0.3).init(), lambda s: {k: (v.shape, v.dtype, v.weak_type) for k, v in s.items()}  # noqa: E731
    assert form(Practice.share_now(s, jnp.int32(5), "moment", phases)) == form(s) and s["moments"].shape == (MOMENTS, 3)


def test_options():
    assert parse_args([]).start_phases("moment") == ()
    for wrong in ("0:0.3,0:0.2", "1200:0.2,0:0.3", "0:2", "x", "0:0.1,1:0.1,2:0.1,3:0.1,4:0.1"):
        try:
            parse_args(RECIPE + ["--practice_moments", wrong])
        except ValueError:
            continue
        raise AssertionError(wrong)
    for extra in ("--bones_curriculum 0", "--bones_limit 5"):
        try:
            parse_args(RECIPE + ["--practice_moments", "0:0.3"] + extra.split())
        except ValueError:
            continue
        raise AssertionError(extra)


def test_another_library():
    for row in ([1, 100, 0, 5], [1, 3, 990, 1000], [1, 3, 9, 5]):
        try:
            Practice(Library, np.arange(100), moments=np.array([row]))
        except ValueError:
            continue
        raise AssertionError(row)


def test_kinds_and_stretches():
    """Two clips of 200 frames: a jump in the first, a turn at the end of the second."""
    n = 400
    p, turn = np.tile([0.0, 0.0, 0.8], (n, 1)), np.zeros(n)
    low = np.zeros((n, 3)) + [0.0, 0.0, 0.6]
    low[100:120] = 0.1, 0.1, 0.7
    turn[390:] = 4
    at = {tuple(q): i for i, q in enumerate(p + np.arange(n)[:, None] * [1.0, 0, 0])}
    p[:, 0] = np.arange(n)
    lowest = lambda p, R, q: low[[at[tuple(x)] for x in p]]  # noqa: E731
    start, end = np.array([0, 200]), np.array([199, 399])
    kind = moment_kinds(lowest, p, np.zeros((n, 3, 3)), turn, np.zeros((n, 29)), start, end)
    rows = stretches(kind, start, end)
    assert rows.tolist() == [[1, 0, 105, 154], [6, 1, 190, 199]], rows.tolist()  # from the second pose in the air until 40 steps after the last one


def test_clips_that_start_inside_the_floor():
    depth = np.array([0.0, DEEP + 0.01, DEEP - 0.01, DEEP + 0.001], np.float32)
    rows = starts_inside(depth)
    assert rows.tolist() == [[7, 1, 0, 0], [7, 3, 0, 0]] and rows.dtype == np.int32 and starts_inside(0 * depth).shape == (0, 4)
    assert len(FALLS) == len(KINDS) == 7


def test_a_list_without_the_last_kind_draws_as_before():
    """The lists written before this kind existed still serve, with the same shares."""
    r = Practice(Library, np.arange(100), share=0.7, moments=ROWS[:-1], moment_share=0.2)
    cdf = np.asarray(r.init()["moment_cdf"])
    old = np.cumsum(np.array(FALLS[:6]) * (np.arange(6) != 4))
    assert np.allclose(cdf[:6], old / old[-1]) and cdf[6] == 1
    f = np.asarray(r.sample(Library, r.init(), jax.random.PRNGKey(0), 400000))
    assert abs((f == 12000).mean() - 0.8 * 0.7 / 100 / 2) < 5e-4, "only what the practice of whole clips gives it"


def test_together_with_a_first_screen_that_replaces_the_falls():
    """--practice_screen_fresh clears what the clips have booked, --practice_moments has its own part of the state: neither touches the other."""
    c = parse_args(RECIPE + "--practice_moments 0:0.3,700:0.2 --practice_screen_at 250,700,900 --practice_screen_short 1 --practice_screen_fresh 1 --practice_next 700,0.4,3,0.5 --pi_batch 2048".split())
    r, n, key = rule(0.3), 400000, jax.random.PRNGKey(3)
    score = np.full(100, 0.1, np.float32)
    score[42] = 2.5
    screen = type("S", (Screen,), {"__init__": lambda self: None, "__call__": lambda self, networks, kind="full": score})()
    screen.cfg, screen.device, screen._book, screen.offset = c, jnp.zeros(1).device, jax.jit(r.screened), lambda: None
    old = {**r.init(), "falls": jnp.zeros(100).at[7].set(50.0), "distance": jnp.full(100, 3.0, jnp.float32)}
    new = screen.book(old, None)
    form = lambda s: {k: (v.shape, v.dtype, v.weak_type) for k, v in s.items()}  # noqa: E731
    assert form(new) == form(old), "the compiled programs still fit"
    assert float(new["falls"][7]) < 1 and int(np.argmax(r.chance(new))) == 42, "the falls so far are gone, the clip that the screen saw falling leads"
    for k in ("moments", "moment_from", "moment_cdf", "moment_share"):
        assert (np.asarray(new[k]) == np.asarray(old[k])).all(), k
    plan, phases = r.phase(c.practice_next), r.share_phases(c.start_phases("moment"))
    for it, moments, practice in ((699, 0.3, 0.7), (700, 0.2, 0.4)):  # both schedules change at the same iteration
        s = r.share_now(r.schedule(new, jnp.int32(it), plan), jnp.int32(it), "moment", phases)
        f = np.asarray(r.sample(Library, s, key, n))
        without = np.asarray(r.sample(Library, {**s, "moment_share": jnp.float32(0)}, key, n))
        assert abs((f != without).mean() - moments) < 4e-3 and abs(float(s["share"]) - practice) < 1e-6
        share = float(r.chance(s)[42]) + (1 - practice) / 100
        assert abs((f // 1000 == 42).mean() - share * (1 - moments)) < 4e-3, "the moments take their share from practice and uniform starts alike"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
