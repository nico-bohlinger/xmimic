"""Body coordinates for the policy (--pi_body 1): what the reward measures, given to the network and not left for it to work out from joint angles.

Everything follows from what the policy sees anyway (the goal and the newest observation), so a real robot has it too. For the 23 points of body_features.py:
  encoder, for the goal frames FR: position and velocity from the root in its frame, height over the lowest point of all these frames (the floor, if the reference
      touches it within them), closeness exp(-height / 3 cm).                                                       184 numbers per frame
  decoder: position and velocity errors of the robot against goal frame 1, the robot's heights over its own lowest point and the closeness, goal frame 1 as above.  138 + 46 + 184
No running normalizer: fixed units, so that typical values are about 1."""

import types

import jax
import jax.numpy as jnp
import numpy as np

from .put import put

FR, P = (1, 2, 3, 5, 7, 10), 23
ENC, DEC = 8 * P * len(FR), 6 * P + 2 * P + 8 * P
NEAR = 0.03


class PolicyBody:
    def __init__(self, meta, part=1):
        self.far, self.near = part in (1, 2), part in (1, 3)  # the encoder's numbers, the decoder's
        from .body_features import BodyFeatures
        from .kin import Kinematics
        from .sim import XiLayout

        self.J = len(meta["joint_names"])
        self.q0 = put(meta["default_joint_pos"], np.float32)
        self.kin = Kinematics(meta)
        self.bf = BodyFeatures(self.kin, meta, types.SimpleNamespace(kp=1.0, kd=1.0, alpha=1.0, effort=1.0), XiLayout(meta), "pos+vel")
        self.r = put(self.bf.r, np.float32)
        self.dim_xi = XiLayout(meta).dim

    def points(self, q, qd, w, native=False):
        """(positions, velocities) (..., 23, 3) from the root in its frame. native: by our kernel (imagined steps on the card), else by plain kinematics, which also runs on the CPU"""
        if not (native and self.bf.native):
            zero, eye = jnp.zeros(q.shape[:-1] + (3,)), jnp.broadcast_to(jnp.eye(3), q.shape[:-1] + (3, 3))
            p, R, v, om = self.kin.forward(zero, eye, zero, w, q, qd, all_bodies=True)
            b, off = np.asarray(self.bf.body), jnp.asarray(self.bf.off, jnp.float32)
            d = (R[..., b, :, :] * off[:, None, :]).sum(-1)
            return p[..., b, :] + d, v[..., b, :] + jnp.cross(om[..., b, :], d)
        lead, n = q.shape[:-1], int(np.prod(q.shape[:-1]))
        eye = jnp.broadcast_to(jnp.eye(3).reshape(9), (n, 9))
        zero = jnp.zeros((n, 3))
        X = jnp.concatenate((zero, eye, zero, w.reshape(n, 3), q.reshape(n, -1), qd.reshape(n, -1)), -1).astype(jnp.float32)  # fast_nets.pack_state
        y = self.bf(X, jnp.zeros((n, self.J)), jnp.zeros((n, self.dim_xi)))
        a, b = self.bf.at["pos"], self.bf.at["vel"]
        return y[:, a : a + 3 * P].reshape(*lead, P, 3), y[:, b : b + 3 * P].reshape(*lead, P, 3)

    def _rollout_points(self, goal, native):
        """One FK per successive reference frame, including the tail. Each row of goal is a K-frame window."""
        H, B, _ = goal.shape
        J = self.J
        u = goal.reshape(H, B, -1, 15 + 2 * J)
        u = jnp.concatenate((jnp.moveaxis(u[0], 1, 0), u[1:, :, -1]), 0)  # (K + H - 1, B, 73)
        return self.points(u[..., 15 : 15 + J], 10.0 * u[..., 15 + J :], u[..., 12:15], native)

    def first_rollout(self, goal, native=False):
        """Decoder-only GF8 rollout. Keep frame one and a running minimum over the six selected offsets.

        Static slices avoid the two [H,B,6,23,3] point gathers. The up vector is source-dependent even
        for repeated frames: yaw_mat's regularization matters when the root faces straight up or down.
        The floor includes all 23 points, also during rolls and hand-supported poses.
        """
        H, B, _ = goal.shape
        g = goal.reshape(H, B, -1, 15 + 2 * self.J)
        if g.shape[2] < max(FR):
            raise ValueError(f"--pi_body_stencil requires at least {max(FR)} goal frames")
        x, v = self._rollout_points(goal, native)

        def heights(t):
            a = g[:, :, t - 1]
            up = jnp.stack((a[..., 7], a[..., 8], a[..., 3] * a[..., 6] - a[..., 5] * a[..., 4]), -1)
            return a[..., 2:3] + (x[t - 1 : t - 1 + H] * up[..., None, :]).sum(-1) - self.r

        first = low = heights(1)
        for t in FR[1:]:
            low = jnp.minimum(low, heights(t))
        h = first - low.min(-1, keepdims=True)
        return jnp.concatenate((x[:H].reshape(H, B, 3 * P) / 0.3, v[:H].reshape(H, B, 3 * P), h / 0.3, jnp.exp(-h / NEAR)), -1)

    def goal(self, goal, native=False, rollout=False, once=False):
        """(encoder's numbers (..., ENC), goal frame 1 for the decoder (..., 8 P)) of raw goals (..., K * 73)"""
        J, lead = self.J, goal.shape[:-1]
        g = goal.reshape(*lead, -1, 15 + 2 * J)[..., jnp.asarray(FR) - 1, :]
        c1, c2 = g[..., 3:9:2], g[..., 4:9:2]  # columns of the root's rotation (rot.mat_to_6d is row-major)
        up = jnp.stack((c1[..., 2], c2[..., 2], c1[..., 0] * c2[..., 1] - c1[..., 1] * c2[..., 0]), -1)
        if rollout:  # goal: (H, B, K * 73) of consecutive steps. Frame t (from 1 on) of the rollout is frame t of step 0's goal, from K + 1 on the last frame of step t - K
            K = goal.shape[-1] // (15 + 2 * J)
            u = goal.reshape(*lead, K, 15 + 2 * J)
            u = jnp.concatenate((jnp.moveaxis(u[0], 1, 0), u[1:, :, -1]), 0)  # (K + H - 1, B, 73)
            x, v = self.points(u[..., 15 : 15 + J], 10.0 * u[..., 15 + J :], u[..., 12:15], native)
            t = jnp.asarray(np.arange(lead[0])[:, None] + np.asarray(FR) - 1)
            x, v = (jnp.moveaxis(a[t], 1, 2) for a in (x, v))
        else:
            x, v = self.points(g[..., 15 : 15 + J], 10.0 * g[..., 15 + J :], g[..., 12:15], native)
        h = g[..., 2:3] + (x * up[..., None, :]).sum(-1) - self.r
        if once:  # two of the four features read it
            h = jax.lax.optimization_barrier(h)
        h = h - h.min((-2, -1), keepdims=True)
        flat = lambda a: a.reshape(*a.shape[: a.ndim - 2], 3 * P)  # noqa: E731
        f = jnp.concatenate((flat(x) / 0.3, flat(v), h / 0.3, jnp.exp(-h / NEAR)), -1)
        return f.reshape(*lead, ENC), f[..., 0, :]

    def now(self, o, first, native=False):
        """The decoder's numbers (..., DEC) from the newest raw observation and goal(...)'s second output"""
        J = self.J
        x, v = self.points(o[..., :J] + self.q0, o[..., J : 2 * J], o[..., 2 * J : 2 * J + 3], native)
        up = -o[..., None, 2 * J + 3 : 2 * J + 6]
        h = (x * up).sum(-1) - self.r
        h = h - h.min(-1, keepdims=True)
        flat = lambda a: a.reshape(*a.shape[:-2], 3 * P)  # noqa: E731
        e = jnp.concatenate(((flat(x) - 0.3 * first[..., : 3 * P]) / 0.1, flat(v) - first[..., 3 * P : 6 * P]), -1)
        return jnp.concatenate((jnp.clip(e, -5, 5), h / 0.3, jnp.exp(-h / NEAR), first), -1)

    def mirror(self):
        """(perm, sign) of the encoder's and of the decoder's numbers"""
        p = self.bf.partner
        s3 = np.tile(np.asarray([1.0, -1.0, 1.0], np.float32), P)
        vec, one = ((3 * p[:, None] + np.arange(3)).ravel(), s3), (np.asarray(p), np.ones(P, np.float32))

        def cat(*maps):
            perm, sign, off = [], [], 0
            for a, b in maps:
                perm.append(a + off)
                sign.append(b)
                off += len(a)
            return np.concatenate(perm), np.concatenate(sign)

        frame = cat(vec, vec, one, one)
        return cat(*[frame] * len(FR)), cat(vec, vec, one, one, frame)
