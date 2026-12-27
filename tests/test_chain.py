"""python tests/test_chain.py [check_body3.npz]: every kernel of the imagined chain (xmimic/chain.py) against the JAX form that it replaces, on random numbers and with a
number of rows that is a multiple of nothing (one GPU, seconds). First without, then with the body coordinates in the policy's inputs (--pi_body 3). The file: stored
inputs and results of xmimic/pi_body.py."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax
import jax.numpy as jnp
import numpy as np
from test_body_features import KIN, LAYOUT, META, Q0, SIM, close, f32, make, states, turn

from xmimic import body_features as bf
from xmimic import chain, fast, fast_nets, nets
from xmimic import ffi_kernels as ffk
from xmimic.pi_body import DEC, PolicyBody

BF16, H, B, K, SKIP = jnp.bfloat16, 4, 1001, 2, 219  # K: the step of the test, one before the last
R = np.random.default_rng(3)
NF, NO, NH = ffk.STEP_F, ffk.STEP_O, chain.HIST * ffk.STEP_O
rand = lambda *shape, size=1.0: jnp.asarray(f32(size * R.normal(size=shape)))  # noqa: E731
half = lambda x: x.astype(BF16)  # noqa: E731
wide = lambda x: x.astype(jnp.float32)  # noqa: E731
norm2 = lambda *x: sum(jnp.square(wide(y)).sum(-1) for y in x)  # noqa: E731


def setup():
    nets.PI_SKIP, fast_nets.OPTS = SKIP, frozenset(["chain"])
    body = make("h+pos+vel+near+nvel+pd")
    assert ffk.available(), "a GPU and native/bin/libxmk.so (native/build_xmk.sh)"
    X, a, xi = (jnp.asarray(x) for x in states(B))
    inputs = dict(X=X, a=a, xi=xi, xi_norm=rand(B, LAYOUT.dim), ft=rand(B, NF), body=jnp.concatenate((rand(body.F), 0.5 + jnp.abs(rand(body.F)))),
                  scale=jnp.concatenate((rand(29, size=0.1), rand(29, size=0.1), 1.0 + jnp.abs(rand(29)))), ref=rand(H, B, 29))  # fmt: skip
    return body, inputs


def world_inputs(body, i):
    """The JAX form of the world model's inputs, as fast.FastXMimic.imagine has them."""
    mean, std = i["body"][: body.F], 1.0 / i["body"][body.F :]
    native, body.native = body.native, None

    def f(X, a):
        x = jnp.concatenate((i["ft"], (a - i["scale"][29:58]) * i["scale"][58:], i["xi_norm"], body(X, a, i["xi"], mean, std)), -1)
        return chain.pad(x, B, chain.padded(x.shape[1]))

    y, vjp = jax.vjp(f, i["X"], i["a"])
    body.native = native
    return f, y, vjp


def test_action(s, body, i):
    u = half(chain.pad(rand(B, 29), B, 32))
    a, x = chain.act(s, u, i["ref"], i["X"], i["ft"], i["xi"], i["xi_norm"], i["body"], i["scale"], K)
    want = wide(u)[:, :29] + i["scale"][:29] + i["ref"][K]
    close("act: action", a, want, 1e-6)
    close("act: inputs of the world model", wide(x), world_inputs(body, {**i, "a": want})[1], 5e-3)


def test_action_backward(s, body, i):
    vjp = world_inputs(body, i)[2]
    dw, gX, ga, rA, rAp, scale = half(rand(B, chain.padded(NF + 29 + LAYOUT.dim + body.F))), rand(B, 76), rand(B, 29), rand(H, B, 29), rand(H, B, 29), jnp.abs(rand(B))
    vX, va = vjp(wide(dw))
    for last in (False, True):
        cX, da, n, nc = chain.act_bwd(s, i["X"], i["a"], i["xi"], i["body"], i["scale"], dw, gX, ga, scale, rA, rAp, K, last)
        want = gX + vX
        close(f"act_bwd, last {last}: state", turn(i["X"], cX), turn(i["X"], want), 1e-3)
        wa = ga + va + rA[K] + (0.0 if last else scale[:, None] * rAp[K + 1])
        close(f"act_bwd, last {last}: action", da, wa, 1e-3)
        close(f"act_bwd, last {last}: norm of the action", n, norm2(da), 1e-5)
        close(f"act_bwd, last {last}: norm of what goes back", nc, norm2(cX, dw[:, :NF], rAp[K]), 1e-5)


def test_action_clip(s, body, i):
    da = rand(B, 29) * jnp.exp(rand(B, 1, size=2.0))
    want = jax.vjp(lambda a: fast._ACT_CLIP["rms"](a, jnp.float32(s.act_clip)), da)[1](da)[0]
    got = wide(chain.act_clip(s, da, norm2(da)))
    close("act_clip", got[:, :29], want, 5e-3)
    assert float(jnp.abs(got[:, 29:]).max()) == 0.0 and float(jnp.abs(want - da).max()) > 0.0


def test_history_backward(s, body, i):
    front = chain.CODE + SKIP
    dz, dh, scale, n = half(rand(B, chain.padded(front + NH + chain.seen()))), half(rand(B, NH)), jnp.abs(rand(B)), jnp.abs(rand(B))
    C, _, nz, dq0, *_ = step_inputs(i)
    more = seen_bwd(s, dz, i["X"], nz, dq0, C, goal1()) if s.see else None
    for last in (False, True):
        got, m, *do = chain.hist_bwd(s, dz, dh, scale, n, last, *(more[0] if s.see else ()))
        want = wide(dz)[:, front : front + NH].at[:, NO:].add(0.0 if last else scale[:, None] * wide(dh)[:, :-NO])
        close(f"hist_bwd, last {last}: history", wide(got), want, 5e-3)
        close(f"hist_bwd, last {last}: norm", m, n + norm2(want) + (norm2(more[1]) if s.see else 0.0), 1e-5)
        if s.see:
            close(f"hist_bwd, last {last}: newest observation", do[0], more[1], 1e-4)


KINDS = (("errors of the positions", 0, 69), ("errors of the velocities", 69, 138), ("heights", 138, 161), ("closeness", 161, 184))
OMEAN, OSTD = slice(169, 268), slice(268, 367)  # the observation's normalizer in the constants of the step


def goal1():
    """Goal frame 1 of every step and row, near the robot in some rows and far away in others."""
    near = jnp.exp(rand(H, B, 1) - 1.0)
    o = jnp.concatenate((0.4 * rand(H, B, 29), 3.0 * rand(H, B, 29), 2.0 * rand(H, B, 3), rand(H, B, 3)), -1)
    x, v = nets.PBODY.points(o[..., :29] * near + Q0, o[..., 29:58] * near, o[..., 58:61])
    return jnp.concatenate((x.reshape(H, B, 69) / 0.3, v.reshape(H, B, 69), jnp.abs(rand(H, B, 23)), jnp.exp(-jnp.abs(rand(H, B, 23)))), -1)


def observed(X, nz, dq0):
    """The newest observation behind the state X, un-normalized: its first numbers, from which the body coordinates come."""
    R = X[:, 3:12].reshape(-1, 3, 3)
    return jnp.concatenate((X[:, 18:47] - Q0 - dq0, X[:, 47:], jnp.einsum("nij,ni->nj", R, X[:, 15:18]), -R[:, 2]), -1) + nz[:, : chain.SEEN]


def seen_bwd(s, dz, X, nz, dq0, C, goal):
    """(the arguments of chain.hist_bwd for the body coordinates, the cotangent of the newest normalized observation by the JAX form)."""
    mean, std, at = C[OMEAN][: chain.SEEN], C[OSTD][: chain.SEEN], chain.CODE + SKIP + NH
    o = (observed(X, nz[K - 1], dq0) - mean) / std
    want = jax.vjp(lambda o: nets.PBODY.now(o * std + mean, goal[K]), o)[1](wide(dz)[:, at : at + DEC])[0]
    return (K, (X, nz, dq0, C, goal)), want


def step_inputs(i):
    C = jnp.concatenate((0.1 * jnp.abs(rand(70)), rand(70, size=0.1), jnp.asarray(Q0), rand(NO, size=0.1), 1.0 + jnp.abs(rand(NO)), rand(NF, size=0.1), 1.0 + jnp.abs(rand(NF))))
    rr = jnp.asarray(f32(np.linalg.qr(R.normal(size=(H, B, 3, 3)))[0].reshape(H, B, 9)))
    return C, rr, rand(H, B, NO, size=0.1), rand(B, 29, size=0.1), half(chain.pad(rand(B, 70), B, 72)), rand(70, size=0.1)


def test_step(s, body, i):
    C, rr, nz, dq0, u, bias = step_inputs(i)
    front = chain.CODE + SKIP
    Z, zh, goal = rand(H, B, front), half(chain.pad(rand(B, front + NH), B, chain.padded(front + NH + chain.seen()))), goal1() if s.see else None
    for last in (False, True):
        X1, zh1, ft = chain.step(s, i["X"], u, bias, i["a"], rr, nz, dq0, C, Z, zh, K, last, *((goal,) if s.see else ()))
        wX, wO, wF = fast_nets.step_glue_jax(i["X"], wide(u)[:, :70] + bias, i["a"], rr[K], nz[K], dq0, C, strapdown=True)
        close(f"step, last {last}: state", X1, wX, 1e-4)
        close(f"step, last {last}: features", ft, wF, 1e-4)
        want = chain.pad(jnp.concatenate((Z[K + (not last)], wide(zh)[:, front + NO : front + NH], wO), -1), B, chain.padded(front + NH))[:, : front + NH]
        close(f"step, last {last}: inputs of the policy", wide(zh1)[:, : front + NH], want, 5e-3)
        assert float(jnp.abs(wide(zh1)[:, front + NH + chain.seen() :]).max()) == 0.0, "the padding"
        if s.see:  # every kind of number for itself, they have different sizes
            want = nets.PBODY.now(wO * C[OSTD] + C[OMEAN], goal[K + (not last)])
            for name, a, b in (*KINDS, ("goal frame 1", DEC // 2, DEC)):
                close(f"step, last {last}: {name}", wide(zh1)[:, front + NH + a : front + NH + b], want[:, a:b], 5e-3)


def test_step_backward(s, body, i):
    C, rr, nz, dq0, u, bias = step_inputs(i)
    cX, rX, dh, dw = rand(B, 76), rand(H, B, 76), half(rand(B, NH)), half(rand(B, chain.padded(NF + 29 + LAYOUT.dim + body.F)))
    n = jnp.square(rand(B)) * jnp.exp(rand(B, size=2.0))
    r = jnp.sqrt(n)
    scale = fast._gclip_scale(r, jnp.float32(s.clip), "rms")
    vjp = jax.vjp(lambda X, y, a: fast_nets.step_glue_jax(X, y, a, rr[K], nz[K], dq0, C, strapdown=True), i["X"], wide(u)[:, :70] + bias, i["a"])[1]
    c = scale[:, None]
    do = (rand(B, chain.SEEN),) if s.see else ()
    dO = wide(dh)[:, -NO:] + (jnp.pad(do[0], ((0, 0), (0, NO - chain.SEEN))) if s.see else 0.0)
    wX, wy, wa = vjp((c * cX + rX[K], c * dO, c * wide(dw)[:, :NF]))
    gX, dy, ga, got = chain.step_bwd(s, i["X"], u, bias, rr, C, cX, dh, dw, n, rX, K, *do)
    assert float(scale.min()) < 0.9
    close("step_bwd: scale of the rows", got, scale, 1e-5)
    close("step_bwd: state", turn(i["X"], gX), turn(i["X"], wX), 1e-3)
    close("step_bwd: last product of the world model", wide(dy), chain.pad(wy, B, 72), 5e-3)
    close("step_bwd: action", ga, wa, 1e-3)
    bad = chain.step_bwd(s, i["X"], u, bias, rr, C, cX, dh, dw, n.at[7].set(jnp.nan), rX, K, *do)[3]
    assert bool(jnp.isnan(bad).all()), "a NaN in one row must stay visible in all, as with fast._gclip_scale"


def test_file(s, path):
    """Stored inputs and results of xmimic/pi_body.py (64 rows, some with errors beyond the clip) through the two kernels."""
    f = {k: jnp.asarray(v) for k, v in np.load(path).items()}
    n = f["obs"].shape[0]
    X, a, _ = (jnp.asarray(x) for x in states(n, 5))
    front = chain.CODE + SKIP
    C = jnp.concatenate((jnp.zeros(140), jnp.asarray(Q0), rand(NO, size=0.1), 1.0 + jnp.abs(rand(NO)), jnp.zeros(NF), jnp.ones(NF)))
    rr, dq0, u, bias = jnp.zeros((H, n, 9)), rand(n, 29, size=0.1), jnp.zeros((n, 72), BF16), rand(70, size=0.01)
    goal = jnp.broadcast_to(f["first"], (H, n, DEC // 2))
    raw = lambda nz: fast_nets.step_glue_jax(X, wide(u)[:, :70] + bias, a, rr[K], nz, dq0, C, strapdown=True)[1] * C[OSTD] + C[OMEAN]  # noqa: E731
    nz = jnp.broadcast_to(f["obs"] - raw(jnp.zeros((n, NO))), (H, n, NO))  # the noise that makes the stored observation out of any state
    zh = chain.step(s, X, u, bias, a, rr, nz, dq0, C, jnp.zeros((H, n, front)), jnp.zeros((n, chain.padded(front + NH + DEC)), BF16), K, False, goal)[1]
    for name, p, q in KINDS:
        close(f"file: {name}", wide(zh)[:, front + NH + p : front + NH + q], f["now"][:, p:q], 5e-3)
    zero = jnp.zeros((n, chain.SEEN))
    nz = jnp.broadcast_to(jnp.pad(f["obs"][:, : chain.SEEN] - observed(X, zero, dq0), ((0, 0), (0, NO - chain.SEEN))), (H, n, NO))
    dz = half(chain.pad(jnp.concatenate((jnp.zeros((n, front + NH)), f["cotangent"]), -1), n, zh.shape[1]))
    do = chain.hist_bwd(s, dz, jnp.zeros((n, NH), BF16), jnp.ones(n), jnp.zeros(n), False, K, (X, nz, dq0, C, goal))[2]
    close("file: gradient of the observation (its cotangent rounded to bf16)", do / C[OSTD][: chain.SEEN], f["obs_grad"][:, : chain.SEEN], 5e-3)


def test_acting():
    """The robots that act in the simulator: body coordinates and actions by the kernel (pi_apply(native=True)) against the plain kinematics, 4,096 robots."""
    r, n = np.random.default_rng(11), 4096
    g = r.normal(size=(n, 10, 73)) * np.r_[[0.1] * 3, [0] * 6, [0.5] * 6, [0.3] * 29, [0.1] * 29]
    R = np.linalg.qr(np.eye(3) + 0.3 * r.normal(size=(n, 10, 3, 3)))[0]
    R *= np.sign(np.einsum("nkii->nki", R))[:, :, None]
    R[..., 0] *= np.linalg.det(R)[..., None]
    g[..., 3:9] = R[..., :2].reshape(n, 10, 6)
    o = r.normal(size=(n, 10, NO)) * np.r_[[0.05] * 29, [0.7] * 29, [0.4] * 3, [0] * 3, [1.0] * 29, [0.1] * 6]
    o[:, -1, :29] += g[:, 0, 15:44] - np.asarray(Q0)
    o[:, -1, 61:64] = -R[:, 0, 2]
    o, g = f32(o), f32(g.reshape(n, -1))
    bf.load(nets.PBODY.bf, alone=True)
    assert nets.PBODY.bf.native, "without the kernel points() quietly takes the plain kinematics and this test compares nothing"
    here, plain = nets.PBODY.goal(g, True)[1], nets.PBODY.goal(g)[1]
    close("acting: goal frame 1", here, plain, 1e-4)
    assert not np.array_equal(np.asarray(here), np.asarray(plain)), "equal to the last bit: both went the same way"
    here, plain = nets.PBODY.now(o[:, -1], here, True), nets.PBODY.now(o[:, -1], plain)
    for name, a, b in KINDS:
        close(f"acting: {name}", here[:, a:b], plain[:, a:b], 1e-4)
    skip, nets.PI_SKIP = nets.PI_SKIP, SKIP
    params, bufs = nets.pi_init(jax.random.PRNGKey(0), NO, g.shape[1], 29, 10, chain.CODE, dec_hidden=(2048, 1024, 1024, 512, 256), out_gain=1.0)
    act = lambda native: nets.pi_apply(params, bufs, o, g, (15, f32(Q0), jnp.full(29, 0.25)), native=native)  # noqa: E731
    close("acting: the action (bf16 products)", act(True), act(False), 2e-2)
    nets.PI_SKIP = skip


if __name__ == "__main__":
    for part in (0, 3):
        body, inputs = setup()
        nets.PBODY = PolicyBody(META, part) if part else None
        bf.load(body)
        print(f"--pi_body {part}")
        s = chain.Sizes(body.number, body.F, 2.0, 3.0, 0, False, bool(part))
        for test in (test_action, test_action_backward, test_action_clip, test_history_backward, test_step, test_step_backward):
            test(s, body, inputs)
    test_acting()
    if sys.argv[1:]:
        test_file(s, sys.argv[1])
    print("CHAIN_OK")
