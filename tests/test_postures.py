"""python tests/test_postures.py: starts spread evenly over the postures of the library (--practice_postures), on the CPU."""

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp
import numpy as np
from test_moments import RECIPE, ROWS, Library

from xmimic.config import parse_args
from xmimic.postures import FEWEST, HEIGHTS, POSTURES, posture, visits
from xmimic.practice import MOMENT_LEAD, Practice

# posture, clip, first step, last step: one posture is taken by a single clip here, the other by two
SEEN = np.array([[3, 20, 500, 519], [90, 21, 300, 300], [90, 22, 10, 700]], np.int32)


def test_directions():
    rng = np.random.default_rng(0)
    down = rng.standard_normal((200000, 3)).astype(np.float32)
    down /= np.linalg.norm(down, axis=1, keepdims=True)
    k = posture(down, np.full(len(down), 0.1))
    n = np.bincount(k, minlength=POSTURES + 1)
    n = n[n > 0]
    assert len(n) == 32 and k.min() >= 1 and k.max() <= POSTURES and n.max() / n.min() < 1.6, "directions of about equal size"
    up = np.array([[0, 0, 1.0]], np.float32)
    assert len({int(posture(up, np.array([h]))[0]) for h in (0.1, 0.3, 0.5, 0.8)}) == len(HEIGHTS) + 1
    assert posture(up, np.array([0.8]))[0] != posture(-up, np.array([0.8]))[0]


def test_visits():
    """300 clips of 100 steps, all in posture 1; nine of them also take posture 7 twice, two take posture 9."""
    n, poses = 300, 20
    clip, step = np.repeat(np.arange(n), poses), np.tile(5 * np.arange(poses), n)
    kind = np.ones((n, poses), int)
    kind[:9, 3:5] = 7
    kind[:9, 10:14] = 7
    kind[20:22, 5] = 9
    rows = visits(kind.ravel(), clip, step, np.full(n, 97))
    assert FEWEST <= 9 and (rows[:, 0] == 7).all() and rows[:, 1].tolist() == list(range(9)), "neither the posture of all clips nor one of two clips counts"
    assert (rows[:, 2] == 50).all() and (rows[:, 3] == 69).all(), "the longest visit"
    kind[:9, 15:] = 7
    assert (visits(kind.ravel(), clip, step, np.full(n, 97))[:, 3] == 97).all(), "a visit ends with its clip"


def test_draw():
    n, key = 400000, jax.random.PRNGKey(0)
    make = lambda **k: Practice(Library, np.arange(100), share=0.0, **k)  # noqa: E731
    draw = lambda r, **k: np.asarray(r.sample(Library, r.init(), key, n, **k))  # noqa: E731
    f0 = draw(make())
    assert (draw(make(postures=SEEN, posture_share=0.0)) == f0).all()
    f = draw(make(postures=SEEN, posture_share=0.15))
    new = f[f != f0]
    clip, step = new // 1000, new % 1000
    assert abs(len(new) / n - 0.15) < 3e-3 and set(clip) == {20, 21, 22}
    assert abs((clip == 20).mean() - 0.5) < 0.01 and abs((clip == 21).mean() - 0.25) < 0.01, "every posture the same, then every clip that takes it"
    lead = MOMENT_LEAD[1]
    assert step[clip == 20].min() == 500 - lead and step[clip == 20].max() == 519 and step[clip == 21].min() == 300 - lead and step[clip == 22].min() == 0
    both, alone = make(moments=ROWS, moment_share=0.3, postures=SEEN, posture_share=0.15), draw(make(moments=ROWS, moment_share=0.3))
    g = draw(both)
    assert abs(np.isin(g // 1000, (20, 21, 22)).mean() - 0.15 - 0.55 * 0.03) < 4e-3 and abs((g != f0).mean() - 0.45) < 4e-3, "the shares add up"
    assert (g[alone != f0] == alone[alone != f0]).all(), "the postures take nothing from the moments"


def test_options():
    c = parse_args(RECIPE + "--practice_share 0 --practice_moments 0:0.3,900:0.2 --practice_postures 0:0.15,900:0.05".split())
    assert c.start_phases("posture") == ((0, 0.15), (900, 0.05)) and not c.practice_screen_enabled
    phases = Practice.share_phases(c.start_phases("posture"))
    s = Practice.share_now({"moment_share": 1}, jnp.int32(900), "posture", phases)
    assert abs(float(s["posture_share"]) - 0.05) < 1e-7 and s["moment_share"] == 1
    for wrong in ("--practice_postures 0:2", "--practice_postures x", "--practice_moments 0:0.6 --practice_postures 0:0.1,50:0.5"):
        try:
            parse_args(RECIPE + wrong.split())
        except ValueError:
            continue
        raise AssertionError(wrong)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
