"""python tests/test_screen.py: windows, queues, mirrored clips and the scores of the world-model screen (CPU)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax.numpy as jnp
import numpy as np

from xmimic import screen as sc
from xmimic.practice import Practice

rng = np.random.default_rng(0)
frames = np.r_[2, 51, 500, 501, 1100, 1100, rng.integers(2, 3000, 300)]
end = np.cumsum(frames) - 1
start = end - frames + 1


def test_windows_cover_every_frame():
    win = sc.windows(start, end)
    seen = np.zeros(end[-1] + 1, bool)
    for a, b in win:
        seen[a : b + 1] = True
        c = np.searchsorted(end, a)
        assert start[c] <= a <= b <= end[c], "a window stays inside its clip"
    assert seen.all() and set(start) <= set(win[:, 0])


def test_queues_hold_every_window_once():
    win = sc.windows(start, end)
    table = sc.queues(win, 32)
    held = table[table[..., 0] >= 0]
    assert sorted(map(tuple, held)) == sorted(map(tuple, win)) and (table[-1] == -1).all()
    assert sc.queues(win, len(win)).shape == (2, len(win), 2), "one window per lane: the shape of the watch pass"


def test_mirrored_clips_take_the_verdict_of_their_twin():
    names = ["a", "a_M", "b_M", "c", "c_M"]
    s, e = np.array([0, 10, 20, 30, 40]), np.array([9, 19, 29, 39, 47])
    assert sc.played_clips(names, s, e).tolist() == [0, 0, 2, 3, 4], "no twin, or a twin of another length: played itself"


def fake(watch=2):
    """A screen of three clips (3, 2 and 2 bins) without networks."""
    s = object.__new__(sc.Screen)
    s.bin_clip, s.bin_start = np.array([0, 0, 0, 1, 1, 2, 2]), np.array([0, 50, 100, 150, 200, 400, 450])
    s.clip_start, s.clip_end = np.array([0, 150, 400]), np.array([149, 399, 499])
    s.first_bin, s.played = np.array([0, 3, 5]), np.arange(3)
    s.score, s.high, s.worst, s.watch = np.zeros(3, np.float32), np.zeros(3, np.float32), np.zeros(3, np.int64), watch
    return s


def test_a_fall_is_booked_as_a_fall():
    s = fake()
    margin, body = np.array([0.1, 0.2, 0.1, 1.0, 0.0, 0.3, 0.6]), np.array([0.05, 0.1, 0.05, 0.0, 0.0, 0.05, 0.05])
    s._judge(np.arange(3), margin, body)
    assert s.score[1] == sc.FALL_SCORE, "a fall in the first control steps has no body error yet"
    np.testing.assert_allclose(s.score[[0, 2]], [0.2 + 0.4, 0.6 + 0.2], rtol=1e-6)
    assert s.worst.tolist() == [50, 150, 450]
    clip, win = s._watched()
    assert sorted(clip) == [1, 2] and win[list(clip).index(1)].tolist() == [150, 250] and win[list(clip).index(2)].tolist() == [400, 499]


def library(watch=64):
    """The clips above as a screen without networks."""
    s = fake(watch)
    s.clip_start, s.clip_end, s.motions, s.rng = start, end, {0: None}, np.random.default_rng(0)
    s.family = np.arange(len(start)) % 40
    s.played, s.own, s.high = np.arange(len(start)), np.arange(len(start)), rng.permutation(len(start)).astype(np.float32)
    s.worst = start.copy()
    return s


def test_the_first_pass_can_play_a_part_of_every_family_and_all_of_the_suspicious_ones():
    s, passes = library(), []
    s.score, s.high = np.zeros((2, len(start)), np.float32)
    truth = np.where(s.family == 7, 0.8, 0.2).astype(np.float32)
    s._run = lambda networks, clip, tables, full=False: (passes.append(clip), s.score.__setitem__(clip, truth[clip]))
    score = s(None, "first")
    probe, rest = passes
    assert set(s.family[probe]) == set(range(40)) and len(set(probe)) == len(probe) == 40, "a tenth of 8 clips is one clip"
    assert sorted([*rest, *probe[s.family[probe] == 7]]) == np.flatnonzero(s.family == 7).tolist()
    np.testing.assert_allclose(score, truth, err_msg="the others get the score of their family")


def test_later_passes_play_the_worst_clips_so_far_and_a_part_of_the_others():
    s = library()
    clip, worst = s._again(), set(np.argsort(-s.high)[: round(sc.WORST * len(start))])
    assert worst <= set(clip) and len(clip) == len(set(clip)) == len(worst) + round(sc.CHECK * (len(start) - len(worst)))


def test_what_a_short_pass_leaves_out():
    s = library()
    s.first_bin, s.bin_clip, s.bin_start = np.arange(len(start)), np.arange(len(start)), start  # one bin per clip
    s.library, s.device = {0: ()}, None
    s.programs = {(0, False): lambda *_: [np.full(len(start), 0.9, np.float32), *np.zeros((3, len(start)), np.float32)]}
    put, sc.jax.device_put = sc.jax.device_put, lambda x, d=None: x
    try:
        for kind, count in (("again", len(s._again())), ("watch", s.watch)):
            s.score, s.high = np.full((2, len(start)), 0.5, np.float32)
            score = s(None, kind)
            played = np.isclose(score, 0.9)
            assert played.sum() == count and (np.isclose(score[~played], 0.5) if kind == "again" else np.isnan(score[~played])).all()
    finally:
        sc.jax.device_put = put


def test_a_high_score_is_remembered():
    s = fake()
    for margin in (0.9, 0.1):
        s._judge(np.array([1]), np.full(7, margin), np.zeros(7))
    np.testing.assert_allclose((s.score, s.high), ([0, 0.1, 0], [0, 0.9, 0]), rtol=1e-6)


def test_short_passes_have_one_shape_and_hold_every_window():
    s = library()
    for clip in (s.own[:5], s.own[:80]):
        win = s._windows(clip)
        for n in (1, 2):  # GPUs
            s.motions = dict.fromkeys(range(n))
            tables = s._short(win)
            assert [t.shape for t in tables] == [(sc.DEPTH, 64 // n, 2)] * n and all((t[-1] == -1).all() for t in tables)
            assert sorted(tuple(w) for t in tables for w in t[t[..., 0] >= 0]) == sorted(map(tuple, win))


def test_which_pass_is_due():
    from xmimic.config import Config

    c = Config(bones_curriculum=2, practice_screen_at="450,900,1200", log_every=50)
    due = lambda: [c.screen_due(i, 0.0, -1e9, last) for i, last in ((400, -1), (450, -1), (900, 450), (1200, 900))]  # noqa: E731
    assert due() == ["", "full", "full", "full"]
    c.practice_screen_short = 1
    assert due() == ["", "full", "again", "again"]
    c.practice_screen_short = 2
    assert due() == ["", "first", "again", "again"]


def test_only_played_clips_are_booked():
    class M:
        names, clip_start = ("a", "a_M", "b"), np.zeros(3)

    p = Practice(M, [0, 0, 1])
    s = p.screened(p.init(), jnp.array([jnp.nan, jnp.nan, 2.5]))
    assert s["distance"].tolist() == [0, 0, 1] and s["falls"][0] == 0 and 1.5 < s["falls"][2] < 1.7


def test_the_first_pass_can_replace_the_falls_so_far():
    from xmimic.config import Config

    class M:
        names, clip_start = ("a", "a_M", "b"), np.zeros(3)

    p = Practice(M, [0, 0, 1])
    score = np.array([0.1, 0.1, 2.5], np.float32)
    for fresh in (0, 1):
        s = library()
        s.cfg, s.device, s._book = Config(practice_screen_fresh=fresh), jnp.zeros(1).device, p.screened
        s.offset, s._run = lambda: None, lambda *_, **__: None
        type(s).__call__, call = lambda self, networks, kind="full": score, type(s).__call__
        try:
            old = {**p.init(), "falls": jnp.array([5.0, 0.0, 0.0]), "distance": jnp.array([7.0, 1.0, 1.0])}
            one = s.book(old, None)
            two = s.book(one, None, "again")
        finally:
            type(s).__call__ = call
        alone = p.screened(p.init(), jnp.asarray(score))
        for k, before in (("falls", 5.0), ("distance", 7.0)):
            np.testing.assert_allclose(one[k][0], alone[k][0] + (1 - fresh) * before, rtol=1e-6)
            np.testing.assert_allclose(two[k], one[k] + alone[k], rtol=1e-6, err_msg="only the first pass replaces")
        assert one["share"] == old["share"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("OK", name)
