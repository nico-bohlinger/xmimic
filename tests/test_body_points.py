"""CPU checks for G1 body features using only Torch and the shipped metadata."""

from importlib.util import find_spec
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xmimic.body_layout import PARTNER, point_layout  # noqa: E402

META = json.loads((ROOT / "assets/g1/meta.json").read_text())


class Layout(unittest.TestCase):
    def test_order_and_offsets(self):
        points = point_layout(META["kin_body_names"])
        self.assertEqual([b for b, _, _ in points],
                         [6, 6, 6, 6, 4, 4, 2, 18, 19, 22, 12, 12, 12, 12, 10, 10, 8, 25, 26, 29, 0, 15, 15])
        for i, (_, (x, y, z), radius) in enumerate(points):
            self.assertEqual(PARTNER[PARTNER[i]], i)
            self.assertEqual(points[PARTNER[i]][1:], ((x, -y, z), radius))


@unittest.skipUnless(find_spec("torch"), "Requires Torch")
class Kinematics(unittest.TestCase):
    def test_velocity(self):
        import torch
        from tools.body_points import BodyPoints

        points = BodyPoints()
        self.assertFalse(points.state_dict())
        torch.testing.assert_close(points.pos, torch.tensor(META["kin_off_p"][1:]), atol=0, rtol=0)
        # Differentiate position along a trajectory, then add the root angular velocity term.
        rng = torch.Generator().manual_seed(7)
        q, qd = torch.randn(2, 3, 29, generator=rng)
        w = torch.randn(3, 3, generator=rng)
        x, v = points.points(q, qd, w)
        dt = .001
        plus, _ = points.points(q + dt * qd, qd, w)
        minus, _ = points.points(q - dt * qd, qd, w)
        expected = (plus - minus) / (2 * dt) + torch.linalg.cross(w[:, None], x)
        torch.testing.assert_close(v, expected, atol=2e-4, rtol=2e-4)

    def test_raw_inputs(self):
        import torch
        from tools.body_points import BodyPoints

        points = BodyPoints()
        rng = torch.Generator().manual_seed(11)
        obs = torch.randn(2, 99, generator=rng)
        goals = torch.zeros(2, 10, 73)
        goals[..., 3] = goals[..., 6] = 1
        goals[..., 12:15] = obs[:, None, 58:61]
        goals[..., 15:44] = obs[:, None, :29] + torch.tensor(META["default_joint_pos"])
        goals[..., 44:73] = obs[:, None, 29:58] / 10
        obs[:, 61:64] = torch.tensor([0., 0., -1.])
        coords, first = points.goal(goals.flatten(1))
        now = points.now(obs, first)
        self.assertEqual(coords.shape, (2, 1104))
        self.assertEqual(now.shape, (2, 368))
        torch.testing.assert_close(coords, first.repeat(1, 6))
        torch.testing.assert_close(now[:, :138], torch.zeros(2, 138), rtol=0, atol=2e-6)
        torch.testing.assert_close(now[:, 138:184], first[:, 138:])
        torch.testing.assert_close(now[:, 184:], first)


if __name__ == "__main__":
    unittest.main()
