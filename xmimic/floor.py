"""How deep a pose of the robot stands in the floor.

Some references put knees, hands or the trunk several centimetres into the floor. A simulation that starts there throws the robot
up: 12 cm of depth give an upward speed of 2.2 m/s, more than the task's height limit forgives.
"""

import hashlib
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from .aot_cache import _normalize_mode


def _directions(n: int):
    """``n`` directions spread evenly over the sphere (a Fibonacci spiral)."""
    k = np.arange(n) + 0.5
    up, turn = 1 - 2 * k / n, np.pi * (1 + 5**0.5) * k
    flat = np.sqrt(1 - up**2)
    return np.stack((flat * np.cos(turn), flat * np.sin(turn), up), -1)


def _rotation(quat):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat)
    return R.reshape(3, 3)


def _surface(m, g, directions):
    """Points of a geom in its own frame and the radius of the ball around each of them."""
    kind, size = m.geom_type[g], m.geom_size[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        start, count = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
        vertices = np.asarray(m.mesh_vert[start : start + count], np.float64)
        return vertices[np.unique((vertices @ directions.T).argmax(0))], 0.0  # only the vertex that lies furthest in each direction can touch first
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return np.zeros((1, 3)), size[0]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return np.array([[0, 0, size[1]], [0, 0, -size[1]]]), size[0]
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        turn = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        rim = np.stack((size[0] * np.cos(turn), size[0] * np.sin(turn), np.zeros(16)), -1)
        return np.concatenate((rim + [0, 0, size[1]], rim - [0, 0, size[1]])), 0.0
    raise ValueError(f"no surface points for geom type {kind}")


class Floor:
    """Surface points of all collision geoms, each fixed to a body of the kinematic tree ``kin``."""

    def __init__(self, m, meta, kin, directions: int = 128):
        names = {f"robot/{n.split('/')[-1]}": i for i, n in enumerate(meta["kin_body_names"])}
        self.kin, body, point, radius = kin, [], [], []
        for g in range(m.ngeom):
            collides = m.geom_contype[g] or m.geom_conaffinity[g]
            if not collides or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            x, r = _surface(m, g, _directions(directions))
            x, b = m.geom_pos[g] + x @ _rotation(m.geom_quat[g]).T, m.geom_bodyid[g]
            while mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) not in names:  # a body welded to its parent
                x, b = m.body_pos[b] + x @ _rotation(m.body_quat[b]).T, m.body_parentid[b]
            body += [names[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)]] * len(x)
            point.append(x)
            radius += [r] * len(x)
        self.body, self.point, self.radius = np.asarray(body), np.concatenate(point).astype(np.float32), np.asarray(radius, np.float32)

    def heights(self, p, R, q):
        """Height of every surface point above the floor: (..., points)."""
        zero, still = jnp.zeros_like(p), jnp.zeros_like(q)
        P, Rs, _, _ = self.kin.forward(p, R, zero, zero, q, still, all_bodies=True)
        return P[..., self.body, 2] + (Rs[..., self.body, 2, :] * self.point).sum(-1) - self.radius

    def depth(self, p, R, q):
        """How far the lowest point is inside the floor, 0 for a pose above it."""
        return jnp.maximum(-self.heights(p, R, q).min(-1), 0.0)

    def first_depths(self, motion, block: int = 4096):
        """Depth of the first frame of every clip, block by block because each pose has some thousand surface points.
        When XMIMIC_AOT_CACHE is enabled and the motion store exposes ``library_sha256``, reuse a pure geometry/library
        cache under <aot_cache_dir>/floor/ so warm launches skip re-running JAX on startup."""
        starts = np.asarray(motion.clip_start)
        n = len(starts)
        mode = _normalize_mode(os.environ.get("XMIMIC_AOT_CACHE", "0"))
        lib_sha = getattr(motion, "library_sha256", "")
        cache_path = None
        if mode != "off" and lib_sha:
            cache_dir = os.environ.get("XMIMIC_AOT_CACHE_DIR", "")
            if not cache_dir:
                xdg = os.environ.get("XDG_CACHE_HOME", "")
                base = Path(xdg) / "xmimic" if xdg else Path.home() / ".cache" / "xmimic"
                cache_dir = str(base / "aot_v1")
            digest = hashlib.sha256()
            digest.update(str(lib_sha).encode("utf-8") + b"\0")
            digest.update(self.body.tobytes() + b"\0" + self.point.tobytes() + b"\0" + self.radius.tobytes() + b"\0")
            digest.update(str(n).encode("utf-8"))
            cache_path = Path(cache_dir).expanduser() / "floor" / f"{digest.hexdigest()[:24]}.npy"
            if cache_path.is_file():
                arr = np.load(cache_path, allow_pickle=False)
                if arr.shape == (n,) and arr.dtype == np.float32:
                    return arr
        depth = jax.jit(lambda m, f: self.depth(*m.ref_state(f)[:2], m.ref_q(f)))
        padded = np.concatenate((starts, np.repeat(starts[-1:], -n % block))).reshape(-1, block)
        out = np.concatenate([np.asarray(depth(motion, jnp.asarray(f))) for f in padded])[:n].astype(np.float32, copy=False)
        if cache_path is not None and mode == "readwrite":
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.parent / f".{cache_path.name}.{os.getpid()}.tmp.npy"
            try:
                np.save(tmp, out, allow_pickle=False)
                os.replace(tmp, cache_path)
            finally:
                tmp.unlink(missing_ok=True)
        return out
