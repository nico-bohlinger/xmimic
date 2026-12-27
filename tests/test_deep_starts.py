"""CPU test of --practice_deep_share: which starts it chooses and how many. python tests/test_deep_starts.py"""

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from xmimic.config import parse_args
from xmimic.floor import Floor
from xmimic.kin import Kinematics
from xmimic.model import load_model
from xmimic.practice import Practice
from xmimic.rot import quat_to_mat


class Library:
    """100 clips of 200 frames."""

    names, clip_start = tuple(map(str, range(100))), jnp.arange(100) * 200
    clip_end, clip_id, num_frames = clip_start + 199, jnp.repeat(jnp.arange(100), 200), 20000


def test_depth_equals_the_contact_distance_of_mujoco():
    m, meta = load_model()
    floor, d, rng = Floor(m, meta, Kinematics(meta)), mujoco.MjData(m), np.random.default_rng(0)
    plane = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    seen = 0
    for _ in range(60):
        quat = rng.normal(size=4)
        d.qpos[:3], d.qpos[3:7] = [0, 0, rng.uniform(0.1, 0.6)], quat / np.linalg.norm(quat)
        q = rng.uniform(meta["q_lo"], meta["q_hi"]) * 0.5
        d.qpos[np.asarray(meta["qpos_adr"])] = q
        mujoco.mj_forward(m, d)
        want = max([-c.dist for c in d.contact[: d.ncon] if plane[c.geom].any()], default=0.0)
        got = float(floor.depth(jnp.asarray(d.qpos[:3], jnp.float32), quat_to_mat(jnp.asarray(d.qpos[3:7], jnp.float32)), jnp.asarray(q, jnp.float32)))
        assert abs(got - max(want, 0.0)) < 4e-3, (got, want)
        seen += want > 0.02
    assert seen > 10, "the test needs poses inside the floor"


class Low(Library):
    """The same clips, and one of them lies low."""


def rule(share, practice_share=0.7, **others):
    deep = np.isin(np.arange(100), (1, 5))
    return Practice(Library, np.arange(100), share=practice_share, deep=deep, deep_share=share, **others)


def test_share():
    n, key = 400000, jax.random.PRNGKey(0)
    f0, f = (np.asarray(r.sample(Library, r.init(), key, n)) for r in (rule(0.0), rule(0.02)))
    extra = f[f != f0]
    assert np.isin(extra // 200, (1, 5)).all(), "all other starts are the same as without the share"
    assert abs(len(extra) / n - 0.02) < 1e-3
    assert abs((extra // 200 == 1).mean() - 0.5) < 0.03 and abs((extra % 200 == 0).mean() - 0.5) < 0.03


def test_it_goes_on_top_of_the_other_shares():
    Low.root_p = jnp.where((jnp.arange(20000) // 200 == 9)[:, None], 0.3, 0.8) * jnp.ones(3)
    n, key, deep = 200000, jax.random.PRNGKey(0), np.isin(np.arange(100), (1, 5))
    f = np.asarray(Practice(Low, np.arange(100), share=0.0, low_end_share=0.5, deep=deep, deep_share=0.02).sample(Low, Practice(Low, np.arange(100), share=0.0).init(), key, n))
    clip = f // 200
    assert abs((clip == 9).mean() - (0.5 + 0.5 * 0.01) * 0.98) < 5e-3 and abs(np.isin(clip, (1, 5)).mean() - (0.02 + 0.98 * 0.5 * 0.02)) < 2e-3


def test_a_clip_that_is_never_learned_does_not_push_the_others_out():
    r = rule(1.0, practice_share=0.0)
    s = r.init()
    for _ in range(200):  # the first of the two falls again and again
        s = r.update(Library, s, jnp.array([209]), jnp.array([9.0]), jnp.array([1.0]), jnp.array([True]))
    clip = np.asarray(r.sample(Library, s, jax.random.PRNGKey(1), 40000)) // 200
    assert abs((clip == 5).mean() - 0.5) < 0.01


def test_nothing_changes_when_the_option_is_off():
    plain, off = Practice(Library, np.arange(100), share=0.7), rule(0.0)
    programs = [str(jax.make_jaxpr(lambda s, k: r.sample(Library, s, k, 64))(r.init(), jax.random.PRNGKey(0))) for r in (plain, off)]  # noqa: B023
    assert programs[0] == programs[1] and parse_args([]).practice_deep_share == 0.0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("OK", name)
