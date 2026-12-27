"""Reconstruct the G1 policy's body features in Torch from raw observations and goals."""

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:  # Running python tools/mimicnow_actor.py from any working directory.
    sys.path.insert(0, str(ROOT))

from xmimic.body_layout import POINTS, point_layout  # noqa: E402

FRAMES = (0, 1, 2, 4, 6, 9)  # zero-based indices into the raw goal
XYZ = 3 * POINTS
ENC = len(FRAMES) * 8 * POINTS
DEC = 16 * POINTS


def mv(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


class BodyPoints(torch.nn.Module):
    """Forward kinematics in the root frame. Fixed G1 data follow the actor's device and stay out of checkpoints."""

    def __init__(self):
        super().__init__()
        meta = json.loads((ROOT / "assets/g1/meta.json").read_text())
        self.parent = meta["kin_parent"]
        if meta["kin_joint_idx"] != list(range(-1, 29)) or len(self.parent) != 30:
            raise ValueError("Expected the G1 pelvis followed by its 29 joints in policy order")
        body, offset, radius = zip(*point_layout(meta["kin_body_names"]))
        self.register_buffer("body", torch.tensor(body), persistent=False)
        self.register_buffer("frames", torch.tensor(FRAMES), persistent=False)
        # Keep each link's own transform, including the small difference between shoulder origins.
        for name, value in (("offset", offset), ("radius", radius), ("axis", meta["kin_axes"][1:]),
                            ("rot", meta["kin_off_R"][1:]), ("pos", meta["kin_off_p"][1:]),
                            ("q0", meta["default_joint_pos"])):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32), persistent=False)
        x, y, z = self.axis.unbind(-1)
        o = torch.zeros_like(x)
        skew = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(29, 3, 3)
        self.register_buffer("skew", skew, persistent=False)
        self.register_buffer("outer", self.axis[:, :, None] * self.axis[:, None, :], persistent=False)
        self.register_buffer("eye", torch.eye(3, dtype=torch.float32), persistent=False)

    def points(self, q, qd, w):
        """Shape (..., 29) to two (..., 23, 3) arrays of point positions and velocities."""
        lead = q.shape[:-1]
        q = q.reshape(-1, 29)
        qd = qd.reshape(-1, 29)
        w = w.reshape(-1, 3)
        c = q.cos()[..., None, None]
        rotations = c * self.eye + (1 - c) * self.outer + q.sin()[..., None, None] * self.skew
        zero = torch.zeros_like(w)
        state = [(zero, self.eye.expand(len(q), 3, 3), zero, w)]
        for j, parent in enumerate(self.parent[1:]):
            p, R, v, omega = state[parent]
            pos = p + mv(R, self.pos[j])
            base = R @ self.rot[j]
            state.append((pos, base @ rotations[:, j], v + torch.linalg.cross(omega, pos - p),
                          omega + mv(base, self.axis[j]) * qd[:, j:j+1]))
        p, R, v, omega = (torch.stack(parts, 1).index_select(1, self.body) for parts in zip(*state))
        d = (R * self.offset[:, None, :]).sum(-1)
        return (p + d).reshape(*lead, POINTS, 3), (v + torch.linalg.cross(omega, d)).reshape(*lead, POINTS, 3)

    def goal(self, goal):
        """Encoder input and first-frame target. Even decoder-only actors use the floor across all six frames."""
        g = goal.unflatten(-1, (-1, 73)).index_select(-2, self.frames)
        # The rotation is given by its first two columns in row-major order.
        side = g[..., 3] * g[..., 6] - g[..., 5] * g[..., 4]
        up = torch.stack([g[..., 7], g[..., 8], side], -1)
        x, v = self.points(g[..., 15:44], g[..., 44:73] * 10, g[..., 12:15])
        h = g[..., 2:3] + (x * up.unsqueeze(-2)).sum(-1) - self.radius
        h = h - h.amin((-2, -1), keepdim=True)
        f = torch.cat((x.flatten(-2) / .3, v.flatten(-2), h / .3, torch.exp(-h / .03)), -1)
        return f.flatten(-2), f[..., 0, :]

    def now(self, obs, first):
        """Decoder features from the newest raw observation and the target returned by goal()."""
        x, v = self.points(obs[..., :29] + self.q0, obs[..., 29:58], obs[..., 58:61])
        h = (x * -obs[..., None, 61:64]).sum(-1) - self.radius
        h = h - h.amin(-1, keepdim=True)
        e = torch.cat(((x.flatten(-2) - .3 * first[..., :XYZ]) / .1, v.flatten(-2) - first[..., XYZ:2*XYZ]), -1)
        return torch.cat((e.clamp(-5, 5), h / .3, torch.exp(-h / .03), first), -1)
