"""--practice_first_pose, on the CPU and without data: python tests/test_first_pose.py"""

import os
import sys
import unittest
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic import real_pass
from xmimic.config import parse_args
from xmimic.practice import FIRST, Practice
from xmimic.sim import Sim

PASS = ("--layout 1GPU --physics nabla --bones_curriculum 2 --log_every 50 --bones_store x --nabla_defer 1 --practice_moments 0:0.3 "
        "--practice_real_at 850 --practice_real_all 1").split()  # fmt: skip
CLIPS, LENGTH, J = 10, 50, 29
LEGS = np.arange(12)


class Library:
    names = [f"clip{k}" for k in range(CLIPS)]
    clip_start, clip_end = LENGTH * jnp.arange(CLIPS), LENGTH * jnp.arange(CLIPS) + LENGTH - 1
    clip_id, num_frames = jnp.repeat(jnp.arange(CLIPS), LENGTH), CLIPS * LENGTH

    @staticmethod
    def ref_state(f):
        n = len(f)
        return jnp.zeros((n, 3)), jnp.tile(jnp.eye(3), (n, 1, 1)), jnp.zeros((n, 3)), jnp.zeros((n, 3)), jnp.tile(f[:, None] / 1000.0, (1, J)), jnp.zeros((n, J))


def simulator(n):
    sim = Sim.__new__(Sim)
    sim.N, sim.J, sim.gap_nets = n, J, {"leg_joints": jnp.asarray(LEGS)}
    sim.reset_pos = sim.reset_rot = sim.reset_lin_vel = sim.reset_ang_vel = jnp.zeros(3)
    sim.reset_joint_pos, sim.reset_joint_vel, sim.practice, sim.owner = 0.1, 0.0, Practice, None
    return sim


def test_option():
    assert parse_args([]).practice_first_pose == 0 and parse_args(PASS + ["--p_init_gap", "0.01", "--practice_first_pose", "1"]).practice_first_pose == 1
    for wrong in (["--practice_first_pose", "1"], PASS + ["--practice_first_pose", "1"], PASS + ["--p_init_gap", "0.01", "--practice_first_pose", "2"]):
        with np.testing.assert_raises(ValueError):
            parse_args(wrong)


def test_state():
    off, on = (Practice(Library, np.arange(CLIPS), real=True, first_pose=k).init() for k in (0, J))
    assert set(on) - set(off) == {"first_clip", "first_q"} and on["first_q"].shape == (FIRST, J) and (on["first_clip"] == CLIPS).all()
    new = Practice.first_poses([3, 7], np.ones((2, J)), CLIPS)
    assert {k: (v.shape, v.dtype) for k, v in new.items()} == {k: (on[k].shape, on[k].dtype) for k in new}, "the program keeps its inputs"
    with np.testing.assert_raises(ValueError):
        Practice.first_poses(np.arange(FIRST + 1), np.zeros((FIRST + 1, J)), 1000)


def test_starts():
    """Only the first frames of clips 3 and 7 change: to the given pose, with the usual noise on all joints but the legs."""
    n = Library.num_frames
    frames, ks, sim = jnp.arange(n), jax.random.split(jax.random.PRNGKey(0), 8), simulator(n)
    usual = np.asarray(sim.noisy_reference(Library, frames, ks)[4])
    draw = lambda s: np.asarray(sim.noisy_reference(Library, frames, ks, s)[4])  # noqa: E731
    pose = np.random.default_rng(0).normal(size=(2, J)).astype(np.float32)
    empty = Practice.first_poses((), np.zeros((0, J)), CLIPS)
    assert (draw({"other": 0}) == usual).all() and (draw(empty) == usual).all()
    q, at = draw(Practice.first_poses([3, 7], pose, CLIPS)), np.array([3, 7]) * LENGTH
    rest = np.setdiff1d(np.arange(n), at)
    noise = usual[at] - np.asarray(Library.ref_state(jnp.asarray(at))[4])
    assert (q[rest] == usual[rest]).all() and (q[at][:, LEGS] == pose[:, LEGS]).all()
    assert np.allclose(q[at][:, 12:], pose[:, 12:] + noise[:, 12:], atol=1e-6) and np.abs(noise[:, 12:]).max() > 0.05


def test_the_pass_hands_its_first_poses_over():
    p = real_pass.RealPass.__new__(real_pass.RealPass)
    start = np.array(Library.ref_state(Library.clip_start)[4])
    start[[2, 9], 4] += 0.3
    p.start_q, p.motion = jnp.asarray(start), Library
    p.xm = SimpleNamespace(mdp=SimpleNamespace(kin=SimpleNamespace(q_lo=-3.0, q_hi=3.0)), sim=SimpleNamespace(practice=Practice))
    s = p.first_poses()
    assert s["first_clip"][:3].tolist() == [2, 9, CLIPS] and (np.asarray(s["first_q"][:2]) == start[[2, 9]]).all()
    p.reference, p.motion = np.clip(np.asarray(Library.ref_state(Library.clip_start)[4]), -3.0, 3.0), None
    with jax.log_compiles(), unittest.TestCase().assertNoLogs("jax", "WARNING"):
        again = p.first_poses()
    assert all((again[k] == v).all() and again[k].dtype == v.dtype and again[k].shape == v.shape for k, v in s.items()), "with the angles given it is the same and compiles nothing"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("OK", name)
