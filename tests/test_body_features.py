"""python tests/test_body_features.py: the body features (--wm_body) against the repository's forward kinematics, their gradient in closed form against
automatic differentiation, their mirror map, and with a GPU the CUDA kernels against the jax form (seconds)."""

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic import body_features as bf
from xmimic import fast_nets
from xmimic.kin import Kinematics
from xmimic.model import load_model
from xmimic.rot import mv3, tr3
from xmimic.sim import XiLayout

ALL = "h+pos+vel+near+fine+nvel+pd"
MJ, META = load_model(full_sc=False)
KIN, LAYOUT = Kinematics(META), XiLayout(META)
ACT = np.asarray(META["actuator_of_joint"])
f32 = lambda x: np.asarray(x, np.float32)  # noqa: E731
SIM = NS(alpha=f32(META["action_scale"]), kp=f32(MJ.actuator_gainprm[ACT, 0]), kd=f32(-MJ.actuator_biasprm[ACT, 2]), effort=f32(MJ.actuator_forcerange[ACT, 1]))
Q0 = f32(META["default_joint_pos"])


def make(sets):
    return bf.BodyFeatures(KIN, META, SIM, LAYOUT, sets)


def states(n=300, seed=0):
    r = np.random.default_rng(seed)
    R = np.linalg.qr(r.normal(size=(n, 3, 3)))[0]
    R[np.linalg.det(R) < 0, :, 0] *= -1
    X = np.c_[r.normal(size=(n, 2)), r.uniform(0.05, 0.8, n), R.reshape(n, 9), r.normal(size=(n, 3)), 2 * r.normal(size=(n, 3)), Q0 + 0.4 * r.normal(size=(n, 29)), 3 * r.normal(size=(n, 29))]
    return X.astype(np.float32), f32(r.normal(size=(n, 29))), f32(r.uniform(-1, 1, (n, LAYOUT.dim)))


def direct(X, a, xi_n):
    """The definition, from Kinematics.forward."""
    b = make("h")
    p, R, v, w, q, qd = X[:, :3], X[:, 3:12].reshape(-1, 3, 3), X[:, 12:15], X[:, 15:18], X[:, 18:47], X[:, 47:]
    P, Rs, V, W = KIN.forward(p, R, v, w, q, qd, all_bodies=True)
    i, off = np.asarray(b.body), f32(b.off)
    d = mv3(Rs[:, i], jnp.broadcast_to(off, (len(X), len(i), 3)))
    pos, vel = P[:, i] + d, V[:, i] + jnp.cross(W[:, i], d)
    h, Rt = pos[..., 2] - f32(b.r), jnp.broadcast_to(tr3(R)[:, None], (len(X), len(i), 3, 3))
    near = jnp.exp(-jnp.maximum(h, -0.02) / 0.03)
    xi = xi_n * LAYOUT.scale + LAYOUT.center
    tau = SIM.kp * (Q0 + SIM.alpha * a + xi[:, LAYOUT.joint_offset] - q) - SIM.kd * qd
    out = (jnp.clip(h, -0.05, 1.5), mv3(Rt, pos - p[:, None]), mv3(Rt, vel - v[:, None]), near, jnp.tanh(h / 0.01), mv3(Rt, vel) * near[..., None], jnp.clip(tau / SIM.effort, -1, 1))
    return jnp.concatenate([x.reshape(len(X), -1) for x in out], -1)


def turn(X, g):
    """The gradient with that of the rotation matrix reduced to what a rotation can feel."""
    g, R = np.array(g, np.float64), np.asarray(X[:, 3:12], np.float64).reshape(-1, 3, 3)
    M = np.einsum("nki,nkj->nij", R, g[:, 3:12].reshape(-1, 3, 3))
    return np.c_[g[:, :3], (M - M.swapaxes(1, 2)).reshape(-1, 9), g[:, 12:]]


def close(name, a, b, tol):
    e = float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max() / max(np.abs(np.asarray(b)).max(), 1e-9))
    print(f"{name:60s} {e:.1e}")
    assert e < tol, name


def test_values_and_gradient():
    X, a, xi = states()
    for sets in (ALL, "h+pos+vel+pd", "near+nvel", "fine", "pd"):
        b = make(sets)
        y, vjp = jax.vjp(lambda X, a: b(X, a, xi), X, a)
        if sets == ALL:
            close("all sets: value against Kinematics.forward", y, direct(X, a, xi), 2e-4)
        close(f"{sets}: value, numpy form", b.np_forward(X.astype(np.float64), a, xi), y, 2e-4)
        G = np.random.default_rng(1).normal(size=y.shape).astype(np.float32)
        gX, ga = vjp(jnp.asarray(G))
        oX, oa = b.np_backward(X.astype(np.float64), a, xi, G)
        close(f"{sets}: gradient of the state", turn(X, oX), turn(X, gX), 1e-3)
        close(f"{sets}: gradient of the action", oa, ga, 1e-3)


def test_mirror():
    from xmimic.algorithm import Mirror
    from xmimic.sym import M3

    m = Mirror(META["joint_names"], LAYOUT, meta=META, mj_model=MJ)
    perm, sign = np.asarray(m.perm), f32(m.sign)
    X, a, xi = states()
    A = np.diag(M3)
    Y = X.copy()
    Y[:, :3], Y[:, 12:15], Y[:, 15:18] = X[:, :3] * M3, X[:, 12:15] * M3, -X[:, 15:18] * M3
    Y[:, 3:12] = (A @ X[:, 3:12].reshape(-1, 3, 3) @ A).reshape(-1, 9)
    Y[:, 18:47], Y[:, 47:] = X[:, 18:47][:, perm] * sign, X[:, 47:][:, perm] * sign
    x2 = xi.copy()
    jo = np.arange(LAYOUT.dim)[LAYOUT.joint_offset]
    x2[:, jo] = xi[:, jo][:, perm] * sign
    b = make(ALL)
    p, s = b.mirror((perm, sign))
    close("features of the mirrored state = mirrored features", b(Y, a[:, perm] * sign, x2), np.asarray(b(X, a, xi))[:, p] * s, 5e-3)


def test_kernels():
    if jax.default_backend() != "gpu":
        print("no GPU: the kernels are not tested")
        return
    X, a, xi = states(1000)  # not a multiple of 32
    for sets in (ALL, "h+pos+vel+pd", "pd"):
        b = make(sets)
        r = np.random.default_rng(2)
        mean, std = f32(r.normal(size=b.F)), f32(0.5 + r.random(b.F))
        G = jnp.asarray(f32(r.normal(size=(len(X), b.F))))
        f = lambda X, a, b=b: b(X, a, xi, mean, std)  # noqa: E731
        y, vjp = jax.vjp(f, X, a)
        g = vjp(G)
        for opts in (frozenset(), frozenset(["bodywarp"])):
            fast_nets.OPTS, b.native = opts, None
            bf.load(b)
            assert b.native, "native/bin/libxmf.so is missing (native/build_xmk.sh)"
            y1, vjp1 = jax.vjp(lambda X, a: f(X, a), X, a)
            g1 = vjp1(G)
            close(f"{sets}: kernel {''.join(opts)}, value", y1, y, 1e-3)
            close(f"{sets}: kernel {''.join(opts)}, gradient of the state", turn(X, g1[0]), turn(X, g[0]), 1e-3)
            close(f"{sets}: kernel {''.join(opts)}, gradient of the action", g1[1], g[1], 1e-3)


def test_flags():
    from xmimic.config import parse_args

    assert parse_args([]).wm_body == "" and parse_args([]).wm_low_share == 0.0 and parse_args([]).wm_ema == 0.0
    for layout in ("1GPU", "AWLL"):
        c = parse_args(["--layout", layout, "--learner", "fast", "--wm_strapdown", "1", "--wm_body", "h+pos", "--wm_ema", "0.9", "--wm_low_share", "0.3"])
        assert (c.wm_body, c.wm_ema, c.wm_low_share) == ("h+pos", 0.9, 0.3)
    fast = ["--learner", "fast", "--wm_strapdown", "1"]
    for bad in (["--layout", "AWL", *fast, "--wm_body", "h"], ["--learner", "fast", "--wm_strapdown", "0", "--wm_body", "h"], [*fast, "--wm_low_share", "1.5"], ["--layout", "AWL", *fast, "--wm_ema", "0.9"], [*fast, "--wm_ema", "1.0"]):
        try:
            parse_args(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    test_flags()
    test_values_and_gradient()
    test_mirror()
    test_kernels()
    print("BODY_FEATURES_OK")
