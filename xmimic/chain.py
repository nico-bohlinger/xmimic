"""The imagined rollouts of the policy update with the glue between their matrix products in six own kernels (switch "chain" of XMIMIC_FAST_OPTS).

One imagined step is five products of the policy, four of the world model, their nonlinearities, and glue: action, body features, input normalization,
state integration, observation, history. XLA runs the glue and its gradient as 6 + 17 small kernels in a row, each about 1.3 us and .4 us of pause for next
to no work. Here it is 2 + 4:

    forward     policy -> act -> world model -> step
    backward    hist_bwd -> step_bwd -> world model -> act_bwd -> act_clip -> policy

The math is that of fast.FastXMimic.imagine (step_k) and of its gradient, clips included, in another order of rounding. The kernels are native/chain.cuh, native/chain_hist.cuh and
native/chain_step.cuh (the step, from tools/gen_step_kernel.py). They know the robot and the widths, not the number of rows. The products stay with cuBLAS.
Weights are padded to whole multiples of 8 once per update, XLA would pad the inputs of every product.

With --pi_body 3 the policy also reads body coordinates of the robot against goal frame 1 (pi_body.py). They are part of the same kernels (native/see.cuh): the step writes
them behind the history, and hist_bwd takes their gradient back to the newest observation."""

from __future__ import annotations

import os
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import fast_nets as fn
from . import ffi_kernels as ffk
from . import nets, pi_body

F32, BF16 = jnp.float32, jnp.bfloat16
CODE, HIST = 32, 10  # the encoder's output and the observations of the history
SEEN = 2 * ffk.STEP_J + 6  # the numbers of an observation that the body coordinates come from


class Sizes(NamedTuple):
    """What the kernels need beside their arrays."""

    text: int  # number of the kernel text (body_features.load)
    features: int  # body features of the world model
    clip: float = 0.0  # bound of the state's cotangent, fast._gclip with the rms
    act_clip: float = 0.0  # bound of the action's
    group: int = 0  # steps between two graph barriers, 0 = none
    place: bool = False  # the stacks of the policy are written in place (switch place)
    see: bool = False  # body coordinates among the policy's inputs (--pi_body 3)
    native: bool = False  # the whole rollout is one call, native/rollout.cpp (switch native)
    res: bool = False  # --pi_res 1 residual decoder skips with nets.fold


def seen():
    """The number of body coordinates in the policy's inputs."""
    return pi_body.DEC if nets.PBODY and nets.PBODY.near else 0


def text():
    """The CUDA text, after that of the body features (BodyFeatures.warp_text)."""
    native = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native")
    sizes = f"#define NZ ({CODE + nets.PI_SKIP})\n#define HIST ({HIST})\n#define NS ({seen()})\n"
    see = ("see.cuh",) if seen() else ()
    parts = [open(os.path.join(native, name)).read() for name in ("chain.cuh", *see, "chain_hist.cuh", "chain_step.cuh")]
    return sizes + "".join(parts)


def padded(n):
    return -(-n // 8) * 8


def pad(x, *shape):
    return jnp.pad(x, [(0, n - m) for n, m in zip(shape, x.shape)]) if x.shape != shape else x


def usable(c, body, obs_dim, front, dec, wm):
    """Whether the switch chain is on and the configuration is the one the kernels are written for."""
    from .fast import _gclip_mode

    if not fn.opt("chain"):
        return False

    # Both implementations consume a gain per hidden model layer. The native
    # rollout also applies ELU across the padded matrix width with the original bias.
    if getattr(c, "pi_res", 0) and (fn.opt("place") or fn.opt("native") or seen()):
        return False
    if getattr(c, "pi_res", 0):
        hs = [int(x) for x in c.dec_hidden.split(",")]
        if not (len(hs) >= 1 and all(h % 8 == 0 and h % 2 == 0 and padded(h) == h for h in hs) and all(max(a, b) % min(a, b) == 0 for a, b in zip(hs, hs[1:]))):
            return False
    return _usable("chain", body, {
        "--wm_norm rms": all("rms_g" in layer and ffk.can_rms(layer["w"].shape[1]) for layer in wm[:-1]),
        "--wm_act silu": nets.WM_ACT is jax.nn.silu,
        "--pi_norm none": c.pi_norm == "none", "--pi_act elu": nets.PI_ACT is jax.nn.elu,
        "decoder hidden widths divisible by eight": all(layer["w"].shape[1] % 8 == 0 for layer in dec[:-1]),
        "widest model layer first": not fn.opt("native") or all(layer["w"].shape[1] <= wm[0]["w"].shape[1] for layer in wm[1:]),
        "--wm_strapdown 1": bool(c.wm_strapdown), "a history of 10": c.hist == HIST, "observations of 99 numbers": obs_dim == ffk.STEP_O, "--pi_gclip with the rms": c.pi_gclip > 0 and _gclip_mode(c) == "rms",
        "--cot_clip with the rms": c.cot_clip > 0 and c.cot_clip_mode == "rms", "an encoder with 32 outputs": front == CODE + nets.PI_SKIP, "no action delay": c.delay_max_substeps == 0,
        "nothing else in the policy's inputs": dec[0]["w"].shape[0] == front + HIST * obs_dim + seen(), "no --pi_gate": all("g" not in x for x in dec)})  # fmt: skip


def window_usable(c, body, wm):
    """The same for the switch window."""
    return _usable("window", body, {"--wm_strapdown 1": bool(c.wm_strapdown), "--wm_norm rms": all("rms_g" in x and ffk.can_rms(x["w"].shape[1]) for x in wm[:-1]), "--wm_act silu": nets.WM_ACT is jax.nn.silu})


def _usable(switch, body, needs):
    if not fn.opt(switch):
        return False
    needs = {"--wm_body with its kernels": body is not None and body.native is not None and getattr(body, "warp", False), **needs}
    if missing := [k for k, ok in needs.items() if not ok]:
        raise ValueError(f"the switch {switch} needs " + ", ".join(missing))
    return True


def _kernel(s, name, out, *args, k=0, last=False, most=0.0, blocks=None, threads=128):
    rows = args[0].shape[0]
    shapes = tuple(jax.ShapeDtypeStruct((rows, *w), t) for *w, t in out)
    blocks = blocks or (rows * 32 + threads - 1) // threads  # one warp per row
    return jax.ffi.ffi_call("xmc", shapes)(*args, set=np.int32(s.text), kernel=name, blocks=np.int32(blocks), threads=np.int32(threads), rows=np.int32(rows), k=np.int32(k),
                                           last=np.int32(last), most=np.float32(most))  # fmt: skip


def act(s, u, ref, X, ft, xi, xi_norm, body, scale, k):
    """(action (B, 29), the world model's normalized bf16 inputs): action = last product of the policy + bias + ref[k]."""
    return _kernel(s, "xmc_act", ((ffk.STEP_J, F32), (padded(ft.shape[1] + ffk.STEP_J + xi.shape[1] + s.features), BF16)), u, ref, X, ft, xi, xi_norm, body, scale, k=k)


def act_bwd(s, X, a, xi, body, scale, dw, gX, ga, row_scale, rA, rAp, k, last):
    """(cotangent of the state for step k - 1, cotangent of the action, its squared norm, that of the state, its features and the last action)."""
    return _kernel(s, "xmc_act_bwd", ((ffk.STEP_X, F32), (ffk.STEP_J, F32), (F32,), (F32,)), X, a, xi, body, scale, dw, gX, ga, row_scale, rA, rAp, k=k, last=last)


def act_clip(s, da, n):
    """The bf16 cotangent of the policy's last product: rows with more than act_clip times the rms norm are scaled down."""
    return _kernel(s, "xmc_act_clip", ((padded(ffk.STEP_J), BF16),), da, n, most=s.act_clip)[0]


def hist_bwd(s, dz, dh, row_scale, n, last, k=0, see=()):
    """(cotangent of the history for step k - 1, squared norm of all that this step gets, with the body coordinates also the cotangent of the newest
    observation from them). see: the state before step k, the noise, dq0, the constants of the step and goal frame 1."""
    more = (((SEEN, F32),), dict(threads=160)) if s.see else ((), {})
    return _kernel(s, "xmc_hist_bwd", ((HIST * ffk.STEP_O, BF16), (F32,), *more[0]), dz, dh, row_scale, n, *see, k=k, last=last, blocks=dz.shape[0], **more[1])


def step(s, X, u, bias, a, rr, nz, dq0, C, Z, zh, k, last, *goal):
    """(next state, next bf16 inputs of the policy, normalized features of the next state) from the world model's last product u."""
    B = X.shape[0]
    return _kernel(s, "xmc_step", ((ffk.STEP_X, F32), (zh.shape[1], BF16), (ffk.STEP_F, F32)), X, u, bias, a, rr, nz, dq0, C, Z, zh, *goal, k=k, last=last,
                   blocks=5 * ((B + 63) // 64) + (B + 1) // 2 + B, threads=64)  # fmt: skip


def step_bwd(s, X, u, bias, rr, C, cX, dh, dw, n, rX, k, *do):
    """(gradient of the state, bf16 cotangent of u, gradient of the action, the rows' scale of the clip)."""
    B = X.shape[0]
    return _kernel(s, "xmc_step_bwd", ((ffk.STEP_X, F32), (u.shape[1], BF16), (ffk.STEP_J, F32), (F32,)), X, u, bias, rr, C, cX, dh, dw, n, rX, *do, k=k, most=s.clip,
                   blocks=(B + 31) // 32 + (B + 4) // 5, threads=160)  # fmt: skip


def product(x, w):
    return jnp.dot(x, w, preferred_element_type=BF16)


def room(s, x, shapes):
    """bf16 arrays with whatever is in the memory, for stacks that are written step by step (switch place): the kernel does nothing. ``x``: any array."""
    kw = dict(set=np.int32(s.text), kernel="xmc_nothing", blocks=np.int32(1), threads=np.int32(1), rows=np.int32(0), k=np.int32(0), last=np.int32(0), most=np.float32(0))
    out = jax.ffi.ffi_call("xmc", tuple(jax.ShapeDtypeStruct(shape, BF16) for shape in shapes))(x, **kw)
    # A second reader. XLA's pass for slices (xla_gpu_enable_dynamic_slice_fusion) takes a result with one reader, the update of the first step, for a slice
    # that its kernel writes, and builds a cycle.
    jax.ffi.ffi_call("xmc", (jax.ShapeDtypeStruct((1,), F32),), has_side_effect=True)(*out, **kw)
    return list(out)


def put(xs, k, x):
    return jax.lax.dynamic_update_slice(xs, x[None], (np.int32(k), np.int32(0), np.int32(0)))


def at(xs, k):
    return jax.lax.slice(xs, (k, 0, 0), (k + 1, *xs.shape[1:]))[0]


def stack(xs, size=8):
    """jnp.stack in groups: XLA's kernel for one stack of 64 copies at a third of the card's bandwidth. Not for the cotangents, XLA joins their
    flat stack with the sum over the rows (the bias gradient) in one kernel."""
    if len(xs) <= size or len(xs) % size:
        return jnp.stack(xs)
    parts = [jnp.stack(xs[i : i + size]) for i in range(0, len(xs), size)]
    return jnp.stack(parts).reshape((len(xs),) + xs[0].shape)


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def rollout(s, learned, given):
    """(last state, states, actions, actions before, inputs of the policy's layers), all steps in front. learned = (code, taps): the encoder's outputs (H, B, 32)
    and a zero array (H, B, padded width) per layer of the policy, whose cotangent is that of the layer's product (fast_nets.deferred_grads). given: dict of
    skip (H, B, ..: the goals that go to the policy as they are), X, ft, hist, a (the start), first (H, B, 184: goal frame 1, pi_body.py) and see (its body coordinates at the start) or nothing, ref, rr, noise, xi, xi_norm, dq0, dec [(w, b)], wm [(w, b, g)] with padded bf16 weights, and the constants step, body, scale."""
    return _rollout(s, learned, given)[0]


def _rollout(s, learned, g):
    Z = jnp.concatenate((learned[0], g["skip"]), -1)
    (H, B), dec, wm = Z.shape[:2], g["dec"], g["wm"]
    if s.native:
        return _native(s, Z, g)
    X, ft, before = g["X"], g["ft"], g["a"]
    see = (g["see"].astype(BF16),) if s.see else ()
    zh = pad(jnp.concatenate((Z[0].astype(BF16), g["hist"], *see), -1), B, dec[0][0].shape[0])
    states, actions, steps, layers = [], [], [], None
    if s.place:
        layers = room(s, zh, [(H, B, w.shape[0]) for w, _ in dec])
        layers[0] = put(layers[0], 0, zh)
    for k in range(H):
        x, inputs, elus, hidden = at(layers[0], k) if s.place else zh, [], [], []
        zh = x
        for i, (w, b) in enumerate(dec):
            prev = x
            inputs.append(x)
            x = product(x, w)
            if i < len(dec) - 1:
                h_elu = jax.nn.elu(x.astype(F32) + b).astype(BF16)
                if s.res:
                    elus.append(h_elu)
                    x = (h_elu + nets.fold(prev, h_elu.shape[-1]).astype(BF16)) if i else h_elu
                else:
                    x = h_elu
                if s.place:
                    layers[i + 1] = put(layers[i + 1], k, x)
                    x = at(layers[i + 1], k)
        a, x = act(s, x, g["ref"], X, ft, g["xi"], g["xi_norm"], g["body"], g["scale"], k)
        for w, b, gain in wm[:-1]:
            u = product(x, w)
            x, rs = ffk.rms_silu_fwd(u, b, gain)
            hidden.append((u, rs))
        u = product(x, wm[-1][0])
        steps.append((X, a, None if s.place else inputs, elus if s.res else None, hidden, u))
        X, zh, ft = step(s, X, u, wm[-1][1], a, g["rr"], g["noise"], g["dq0"], g["step"], Z, zh, k, k == H - 1, *((g["first"],) if s.see else ()))
        if s.place and k < H - 1:
            layers[0] = put(layers[0], k + 1, zh)
        states.append(X)
        actions.append(a)
        if s.group and (k + 1) % s.group == 0:
            X = fn.cb_barrier(X)
    out = X, stack(states), stack(actions), stack([before, *actions[:-1]]), tuple(layers or (stack([x[2][i] for x in steps]) for i in range(len(dec))))
    return out, (steps, layers, g)


def _native_call(s, name, H, out, scratch, *args, g, **attributes):
    """One of the two calls of native/rollout.cpp. ``out``: (shape behind (H, B), type) of its results. ``scratch``: bytes per row beside cuBLAS's 32 MB."""
    B = g["X"].shape[0]
    shapes = [jax.ShapeDtypeStruct((H, B, *w), t) for w, t in out] + [jax.ShapeDtypeStruct(((32 << 20) + B * scratch + 32 * 256,), jnp.uint8)]
    return jax.ffi.ffi_call(name, tuple(shapes))(*args, set=np.int32(s.text), steps=np.int32(H), policy=np.int32(len(g["dec"])), model=np.int32(len(g["wm"])), see=np.int32(s.see), **attributes)[:-1]


def _native_given(s, g):
    """What both directions read: (constants and noise, all weights)."""
    first = (g["first"],) if s.see else ()
    return (g["body"], g["scale"], g["rr"], g["noise"], g["dq0"], g["step"], *first), [x for layer in (*g["dec"], *g["wm"]) for x in layer if x is not None]


def _native(s, Z, g):
    """_rollout in one call."""
    H, dec, wm = Z.shape[0], g["dec"], g["wm"]
    see = (g["see"].astype(BF16),) if s.see else ()
    zh = pad(jnp.concatenate((Z[0].astype(BF16), g["hist"], *see), -1), Z.shape[1], dec[0][0].shape[0])
    rest, weights = _native_given(s, g)
    hidden = [x for w, *_ in wm[:-1] for x in (((w.shape[1],), BF16), ((), F32))]
    out = [((ffk.STEP_X,), F32), ((ffk.STEP_J,), F32), *(((w.shape[0],), BF16) for w, _ in dec), *hidden, ((wm[-1][0].shape[1],), BF16)]
    scratch = 2 * (dec[-1][0].shape[1] + dec[0][0].shape[0] + wm[0][0].shape[0] + wm[0][0].shape[1]) + 4 * ffk.STEP_F
    r = _native_call(s, "xmr_fwd", H, out, scratch, zh, Z, g["X"], g["ft"], g["ref"], g["xi"], g["xi_norm"], *rest, *weights, g=g)
    states, actions = r[:2]
    return (states[-1], states, actions, jnp.concatenate((g["a"][None], actions[:-1])), tuple(r[2 : 2 + len(dec)])), (r, None, g)


def _native_bwd(s, r, g, cotangent):
    """_rollout_bwd in one call."""
    cX, rX, rA, rAp, _ = cotangent
    dec, wm = g["dec"], g["wm"]
    rest, weights = _native_given(s, g)
    out = [((CODE,), F32), *(((w.shape[1],), BF16) for w, _ in dec)]
    scratch = 2 * (wm[0][0].shape[0] + 2 * wm[0][0].shape[1] + wm[-1][0].shape[1] + dec[0][0].shape[0] + 2 * HIST * ffk.STEP_O) + 4 * (SEEN + 2 * ffk.STEP_X + 2 * ffk.STEP_J + 3)
    code, *taps = _native_call(s, "xmr_bwd", rA.shape[0], out, scratch, g["X"], g["xi"], *rest, *weights, *r, cX, rX, rA, rAp, jnp.square(cX).sum(-1), g=g,
                               clip=np.float32(s.clip), act_clip=np.float32(s.act_clip))
    return (code, tuple(taps)), jax.tree.map(jnp.zeros_like, g)


def _rollout_bwd(s, res, cotangent):
    steps, layers, g = res
    if s.native:
        return _native_bwd(s, steps, g, cotangent)
    cX, rX, rA, rAp, _ = cotangent  # of the last state, the states, the actions, the actions before
    H, B = rA.shape[:2]
    dec, wm = g["dec"], g["wm"]
    n, scale = jnp.square(cX).sum(-1), jnp.ones((B,), F32)
    dh, dw = jnp.zeros((B, HIST * ffk.STEP_O), BF16), jnp.zeros((B, wm[0][0].shape[0]), BF16)  # nothing comes back from behind the last step
    do = (jnp.zeros((B, SEEN)),) if s.see else ()
    dZ, taps = [], room(s, cX, [(H, B, w.shape[1]) for w, _ in dec]) if s.place else [[] for _ in dec]
    for k in reversed(range(H)):
        X, a, inputs, elus, hidden, u = steps[k]
        if s.group and (k + 1) % s.group == 0:
            cX = ffk.barrier(cX) if ffk.barrier_ok() else cX
        gX, d, ga, scale = step_bwd(s, X, u, wm[-1][1], g["rr"], g["step"], cX, dh, dw, n, rX, k, *do)
        d = product(d, wm[-1][0].T)
        for (w, b, gain), (u, rs) in zip(wm[-2::-1], hidden[::-1]):
            d = product(ffk.rms_silu_bwd(d, u, b, gain, rs), w.T)
        dw = d
        cX, da, na, n = act_bwd(s, X, a, g["xi"], g["body"], g["scale"], dw, gX, ga, scale, rA, rAp, k, k == H - 1)
        d = act_clip(s, da, na)
        d_skip = None
        for i in reversed(range(len(dec))):
            if s.place:
                taps[i] = put(taps[i], k, d)
                d = at(taps[i], k)
            else:
                taps[i].append(d)
            d_in = product(d, dec[i][0].T)
            if s.res and 0 < i < len(dec) - 1:
                d_in = (d_in.astype(F32) + nets.fold(d_skip.astype(F32), d_in.shape[-1])).astype(BF16)
            if i:  # the derivative of elu from its output, as fast_nets.elu_bf16
                d_skip = d_in
                x = elus[i - 1] if s.res else (at(layers[i], k) if s.place else inputs[i])
                d = (d_in.astype(F32) * (jnp.minimum(x.astype(F32), 0.0) + 1.0)).astype(BF16)
            else:
                d = d_in
        dZ.append(d[:, :CODE])
        if k:
            dh, n, *do = hist_bwd(s, d, dh, scale, n, k == H - 1, k, (X, g["noise"], g["dq0"], g["step"], g["first"]) if s.see else ())
    learned = jnp.stack(dZ[::-1]).astype(F32), tuple(taps if s.place else (jnp.stack(x[::-1]) for x in taps))
    return learned, jax.tree.map(jnp.zeros_like, g)  # no gradient is asked for the rest


rollout.defvjp(_rollout, _rollout_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def window(s, learned, given):
    """The windows of a world-model fit, by the same kernels (switch window): (states (B, W, 76), inputs of the layers, steps in front). learned = (taps, gains):
    a zero array (W, B, padded width) per layer as in ``rollout``, and the gains of the hidden layers. given: dict of X, ft (the start), a (W, B, 29), xi, xi_norm
    (W, B, ..), wm [(w, b)] with padded bf16 weights, and the constants step, body, scale (with a zero bias: the actions are there already)."""
    return _window(s, learned, given)[0]


def _window(s, learned, g):
    W, B = g["a"].shape[:2]
    X, ft, wm, none = g["X"], g["ft"], g["wm"], jnp.zeros((B, padded(ffk.STEP_J)), BF16)
    steps, states, layers = [], [], []
    for k in range(W):
        x = act(s, none, g["a"], X, ft, g["xi"][k], g["xi_norm"][k], g["body"], g["scale"], k)[1]
        inputs, hidden = [x], []
        for (w, b), gain in zip(wm, learned[1]):
            u = product(x, w)
            x, rs = ffk.rms_silu_fwd(u, b, gain)
            hidden.append((u, rs))
            inputs.append(x)
        y = product(x, wm[-1][0])[:, : ffk.STEP_Y].astype(F32) + wm[-1][1]
        steps.append((X, hidden, y))
        X, ft = ffk.step_wm_fwd(X, y, g["step"], strapdown=True)
        states.append(X)
        layers.append(inputs)
    return (jnp.stack(states, 1), tuple(jnp.stack(x) for x in zip(*layers))), (steps, learned[1], g)


def _window_bwd(s, res, cotangent):
    steps, gains, g = res
    rX, wm = cotangent[0], g["wm"]
    W, B, J = g["a"].shape
    none, zero = jnp.zeros((1, B, J)), jnp.zeros((B,))
    cX, d_ft = rX[:, W - 1], jnp.zeros((B, ffk.STEP_F))
    taps, d_gains = [[] for _ in wm], [[] for _ in gains]
    for k in reversed(range(W)):
        X, hidden, y = steps[k]
        gX, d = ffk.step_wm_bwd(X, y, g["step"], cX, d_ft, strapdown=True)
        d = pad(d.astype(BF16), B, wm[-1][0].shape[1])
        taps[-1].append(d)
        d = product(d, wm[-1][0].T)
        for i in reversed(range(len(gains))):
            d, d_gain = ffk.rms_silu_bwdg(d, hidden[i][0], wm[i][1], gains[i], hidden[i][1])
            taps[i].append(d)
            d_gains[i].append(d_gain)
            if i or k:  # nothing goes back before the first step
                d = product(d, wm[i][0].T)
        if k:
            cX = act_bwd(s, X, g["a"][k], g["xi"][k], g["body"], g["scale"], d, gX, none[0], zero, none, none, 0, True)[0] + rX[:, k - 1]
            d_ft = d[:, : ffk.STEP_F].astype(F32)
    return (tuple(jnp.stack(x[::-1]) for x in taps), tuple(sum(x) for x in d_gains)), jax.tree.map(jnp.zeros_like, g)


window.defvjp(_window, _window_bwd)
