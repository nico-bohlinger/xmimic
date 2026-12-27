"""From a patched xm42 tree, run python /path/to/test_fast.py."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from xmimic.kin import Kinematics
from xmimic.mdp import MDP
from xmimic.real_pass import body_mse
from xmimic.rot import quat_to_mat


class FastBodyTest(unittest.TestCase):
    def setUp(self):
        # A branched tree with offsets and rotations. Include the root, skip some internal links.
        rng = np.random.default_rng(42)
        self.draw = lambda *shape: jnp.asarray(rng.normal(size=shape), jnp.float32)
        kin = Kinematics(dict(kin_parent=[-1, 0, 0, 1, 3, 2, 5], kin_joint_idx=list(range(-1, 6)),
                              kin_axes=np.eye(3)[np.arange(7) % 3], kin_off_p=self.draw(7, 3) * .2,
                              kin_off_R=quat_to_mat(self.draw(7, 4)), kin_tracked_idx=[0, 2, 3, 4, 6],
                              q_lo=[-1] * 6, q_hi=[1] * 6))
        self.mdp = MDP.__new__(MDP)
        self.mdp.kin = kin
        self.f = jnp.arange(67)
        ref = self.make_state()
        self.ref = ref
        self.motion = SimpleNamespace(is_compact=True, ref_state=lambda f: ref, ref_root=lambda f: ref[:2],
                                      reference_bodies=lambda f, kin: kin.forward(*ref))
        self.run_scan = jax.jit(lambda state: body_mse(self.mdp, self.motion, state, self.f))

    def make_state(self):
        n = len(self.f)
        return (self.draw(n, 3), quat_to_mat(self.draw(n, 4)), self.draw(n, 3),
                self.draw(n, 3), self.draw(n, 6), self.draw(n, 6))

    def test_alignment(self):
        state = self.make_state()
        target = self.mdp._anchored_ref(self.motion, state[0], state[1], self.f)[3]
        pred = self.mdp.kin.forward(*state)[0]
        gold = jnp.square(pred - target).sum(-1).mean(-1)
        np.testing.assert_allclose(self.run_scan(state), gold, atol=2e-6, rtol=2e-6)

    def test_root_translation(self):
        for height in (0., -.5, 1.):
            p = self.ref[0] + jnp.array([100., -25., height])
            actual = self.run_scan((p, *self.ref[1:]))
            np.testing.assert_allclose(actual, height ** 2, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
