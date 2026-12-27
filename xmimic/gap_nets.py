"""Pure-JAX port of MimicNow's fitted self-collision gap networks and P_init leg separation.

Zero PyTorch runtime dependency. Load weights converted by `tools/convert_gap_nets.py`:
  nets = load_gap_nets("assets/g1/gap_nets.npz")
  cost_leg = leg_clearance_cost(nets, q, margin=0.05, weight=1.0)
  cost_body = admissibility_cost(nets, q, margin=0.01, floor=0.01, weight=0.1)  # skips ref pass when floor == margin
  q_sep, moved = separate_legs_p_init(nets, q, q_lo, q_hi, start_gap=0.01, steps=12)
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np

from .mdp import MAX_STEP_REWARD
from .put import put


def load_gap_nets(npz_path: str, dtype=jnp.float32) -> dict:
    """Load converted gap_nets.npz as a JAX pytree."""
    assert os.path.exists(npz_path), f"gap_nets.npz missing: {npz_path}"
    d = np.load(npz_path)
    leg_layers = [(put(d[f"leg_w{i}"], dtype), put(d[f"leg_b{i}"], dtype)) for i in range(4)]
    body_layers = [(put(d[f"body_w{i}"], dtype), put(d[f"body_b{i}"], dtype)) for i in range(4)]
    return {
        "leg_lo": put(d["leg_lo"], jnp.float32),
        "leg_span": put(d["leg_span"], jnp.float32),
        "leg_joints": put(d["leg_joints"], jnp.int32),
        "leg_layers": leg_layers,
        "body_lo": put(d["body_lo"], jnp.float32),
        "body_span": put(d["body_span"], jnp.float32),
        "body_keep": put(d["body_keep"], jnp.int32),
        "body_layers": body_layers,
    }


def _mlp_silu(layers, h, compute_dtype=jnp.float32):
    out_dtype = compute_dtype
    prec = jax.lax.Precision.HIGHEST if out_dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    bf16_out = (out_dtype == jnp.bfloat16) and (os.environ.get("XMIMIC_GAP_BF16_OUT", "0") == "1")
    last = len(layers) - 1
    for i, (w, b) in enumerate(layers):
        pref = jnp.bfloat16 if (bf16_out and i < last) else jnp.float32
        h = (
            jnp.dot(
                h.astype(out_dtype),
                w.astype(out_dtype),
                precision=prec,
                preferred_element_type=pref,
            ).astype(jnp.float32)
            + b.astype(jnp.float32)
        )
        if i < last:
            h = jax.nn.silu(h)
    return h


def leg_gap_from_q12(nets: dict, q12, compute_dtype=jnp.float32):
    """Smallest gap [m] between left-leg and right-leg collision bodies from the 12 leg joints."""
    q12 = q12.astype(jnp.float32)
    x = (q12 - nets["leg_lo"]) / nets["leg_span"] * jnp.float32(2.0) - jnp.float32(1.0)
    inp = jnp.concatenate((x, jnp.sin(q12), jnp.cos(q12)), axis=-1)
    return _mlp_silu(nets["leg_layers"], inp, compute_dtype=compute_dtype)[..., 0] * jnp.float32(0.05)


def leg_gap(nets: dict, q29, compute_dtype=jnp.float32):
    return leg_gap_from_q12(nets, q29[..., nets["leg_joints"]], compute_dtype=compute_dtype)


def leg_gap_and_grad(nets: dict, q12):
    """Value and exact analytical gradient of LegGapNet w.r.t. q12 (..., 12)."""
    def _val_sum(x):
        return leg_gap_from_q12(nets, x, compute_dtype=jnp.float32).sum()

    val = leg_gap_from_q12(nets, q12, compute_dtype=jnp.float32)
    grad = jax.grad(_val_sum)(q12.astype(jnp.float32))
    return val, grad


def body_gap(nets: dict, q29, compute_dtype=jnp.float32, keep_only: bool = True):
    """Predicted clearance [m] of collidable non-leg, non-structural body pairs."""
    q29 = q29.astype(jnp.float32)
    x = (q29 - nets["body_lo"]) / nets["body_span"] * jnp.float32(2.0) - jnp.float32(1.0)
    inp = jnp.concatenate((x, jnp.sin(q29), jnp.cos(q29)), axis=-1)
    out = _mlp_silu(nets["body_layers"], inp, compute_dtype=compute_dtype) * jnp.float32(0.05)
    return out[..., nets["body_keep"]] if keep_only else out


def _clearance_rows(predict, poses, divisor):
    """Differentiate the frozen network only at poses whose clearance affects the loss.

    The penalty uses closing speed with its gradient stopped. By the time
    its cotangent reaches this function, each pose is independent. A dense
    backward pass handles batches with more active rows than fit.
    """
    if os.environ.get("XMIMIC_GAP_SPARSE") != "1" or poses.ndim != 2 or poses.shape[0] < 8192:
        return predict(poses)
    rows = poses.shape[0]
    capacity = rows // divisor

    def forward(q):
        return predict(q), q

    def backward(q, cotangent):
        # One leg gap per pose, or one column per body pair.
        active = cotangent != 0
        if active.ndim == 2:
            active = jnp.any(active, axis=1)

        def dense():
            return jax.vjp(predict, q)[1](cotangent)[0]

        def compact():
            indices = jnp.nonzero(active, size=capacity, fill_value=rows)[0]
            # Pad with the last input, then discard padded output rows at scatter.
            grad = jax.vjp(predict, q[indices])[1](cotangent[indices])[0]
            return jnp.zeros_like(q).at[indices].set(grad, mode="drop")

        return (jax.lax.cond(active.sum() <= capacity, compact, dense),)

    evaluate = jax.custom_vjp(predict)
    evaluate.defvjp(forward, backward)
    return evaluate(poses)


def _closing_gap(gap, horizon, lead, limit):
    """Project only approaching surfaces. Treat their closing speed as a margin increase:
    the backward pass still pushes the current pair apart without pulling earlier poses together."""
    if not lead:
        return gap
    seq = gap.reshape((horizon, -1) + gap.shape[1:])
    closing = -jnp.diff(seq, axis=0, prepend=seq[:1])
    extra = jnp.clip(closing * lead, 0.0, limit)
    return gap - jax.lax.stop_gradient(extra.reshape(gap.shape))


def leg_clearance_cost(
    nets: dict,
    q29,
    margin: float = 0.05,
    weight: float = 1.0,
    max_step_reward: float = MAX_STEP_REWARD,
    compute_dtype=jnp.bfloat16,
    q29_ref=None,
    floor: float = 0.01,
    horizon: int = 1,
    lead: float = 0.0,
):
    """MimicNow LegClearance penalty (always >= 0; subtract from step reward).

    When ``q29_ref`` is supplied, caps the target clearance per pose at ``clip(leg_gap(q29_ref), floor, margin)``.
    """
    g = _clearance_rows(lambda q: leg_gap(nets, q, compute_dtype=compute_dtype), q29, 16)
    g = _closing_gap(g, horizon, lead, 0.03)
    m = jnp.float32(margin)
    if q29_ref is None:
        target = m
    else:
        g_ref = jax.lax.stop_gradient(leg_gap(nets, q29_ref, compute_dtype=compute_dtype))
        target = jnp.clip(g_ref, jnp.float32(floor), m)
    return jnp.float32(weight * max_step_reward) * jnp.clip((target - g) / m, jnp.float32(0.0), jnp.float32(3.0))


def admissibility_cost(
    nets: dict,
    q29,
    q29_ref=None,
    margin: float = 0.01,
    floor: float = 0.01,
    horizon: int = 1,
    lead: float = 0.0,
    weight: float = 0.1,
    max_step_reward: float = MAX_STEP_REWARD,
    compute_dtype=jnp.bfloat16,
):
    """MimicNow Admissibility penalty (always >= 0; subtract from step reward).

    Shortcut: when floor == margin (the MimicNow default 0.01 == 0.01), clamp(g_ref, floor, margin)
    is identically constant (= margin) for all finite poses, so the reference BodyGapNet pass is skipped (2x faster).
    """
    g = _clearance_rows(lambda q: body_gap(nets, q, compute_dtype=compute_dtype), q29, 4)
    g = _closing_gap(g, horizon, lead, 0.015)
    m = jnp.float32(margin)
    fl = jnp.float32(floor)
    if float(floor) == float(margin) or q29_ref is None:
        target = m
    else:
        g_ref = jax.lax.stop_gradient(body_gap(nets, q29_ref, compute_dtype=compute_dtype, keep_only=True))
        target = jnp.clip(g_ref, fl, m)
    viol = jnp.sum(jnp.maximum((target - g) / m, jnp.float32(0.0)), axis=-1)
    return jnp.float32(weight * max_step_reward) * jnp.minimum(viol, jnp.float32(3.0))


def separate_legs_p_init(nets: dict, q29, q_lo29, q_hi29, start_gap: float = 0.01, steps: int = 12):
    """Pure-JAX P_init Gauss-Newton leg separation matching MimicNow start_state.py exactly (Precision.HIGHEST).

    Rows with initial leg_gap >= start_gap remain bitwise unchanged. Use this dense version at init (all rows
    active); use `separate_legs_p_init_sparse` on runtime resets where only `mask & (frame == 0) & (~carried)` apply.
    """
    leg = nets["leg_joints"]
    x0 = q29[..., leg].astype(jnp.float32)
    lo = q_lo29[leg].astype(jnp.float32)
    hi = q_hi29[leg].astype(jnp.float32)
    g0 = leg_gap_from_q12(nets, x0, compute_dtype=jnp.float32)
    moved = g0 < jnp.float32(start_gap)
    target = jnp.float32(start_gap + 0.002)

    def _gn_step(_, y):
        g, dg = leg_gap_and_grad(nets, y)
        need = jnp.maximum(target - g, jnp.float32(0.0))
        denom = jnp.maximum(jnp.sum(dg * dg, axis=-1), jnp.float32(1e-6))
        y_new = y + (need / denom)[..., None] * dg
        return jnp.clip(y_new, lo, hi)

    y = jax.lax.fori_loop(0, int(steps), _gn_step, x0)
    y_out = jnp.where(moved[..., None], y, x0).astype(q29.dtype)
    return q29.at[..., leg].set(y_out), moved


def separate_legs_p_init_sparse(
    nets: dict,
    q29,
    q_lo29,
    q_hi29,
    active_mask,
    start_gap: float = 0.01,
    steps: int = 12,
    cap: int = 128,
):
    """Sparse-compacted P_init leg separation for runtime resets (`active_mask = mask & (frame == 0) & (~carried)`).

    1. Evaluates LegGapNet ONLY on up to `cap` active rows (falls back to dense if `active_count > cap`).
    2. Runs the 12-step Gauss-Newton loop ONLY on the small `cap`-row violating buffer (using Precision.HIGHEST).
    Rows outside `active_mask` or already satisfying `gap >= start_gap` stay bitwise unchanged.
    """
    n = q29.shape[0]
    active_mask = active_mask.astype(jnp.bool_)
    n_active = jnp.sum(active_mask).astype(jnp.int32)
    leg = nets["leg_joints"]
    lo = q_lo29[leg].astype(jnp.float32)
    hi = q_hi29[leg].astype(jnp.float32)
    target = jnp.float32(start_gap + 0.002)

    def _fast_none(_):
        return q29, jnp.zeros((n,), jnp.bool_)

    def _compact(_):
        idx = jnp.nonzero(active_mask, size=cap, fill_value=0)[0]
        valid = jnp.arange(cap, dtype=jnp.int32) < n_active
        x0 = q29[idx][:, leg].astype(jnp.float32)
        g0 = leg_gap_from_q12(nets, x0, compute_dtype=jnp.float32)
        viol = valid & (g0 < jnp.float32(start_gap))
        n_viol = jnp.sum(viol).astype(jnp.int32)

        def _no_viol(_):
            return q29, jnp.zeros((n,), jnp.bool_)

        def _solve_viol(_):
            def _gn_step(_, y):
                g, dg = leg_gap_and_grad(nets, y)
                need = jnp.maximum(target - g, jnp.float32(0.0))
                denom = jnp.maximum(jnp.sum(dg * dg, axis=-1), jnp.float32(1e-6))
                y_new = y + (need / denom)[..., None] * dg
                return jnp.clip(y_new, lo, hi)

            y = jax.lax.fori_loop(0, int(steps), _gn_step, x0)
            y_sel = jnp.where(viol[:, None], y, x0).astype(q29.dtype)
            # Scatter ONLY violating rows via out-of-bounds sentinel + mode="drop" so fill_value=0
            # padding can never overwrite a violating row 0.
            dst = jnp.where(viol, idx, n)
            row_cur = q29[idx]
            row_new = row_cur.at[:, leg].set(y_sel)
            out_q = q29.at[dst].set(row_new, mode="drop")
            out_m = jnp.zeros((n,), jnp.bool_).at[dst].set(viol, mode="drop")
            return out_q, out_m

        return jax.lax.cond(n_viol > 0, _solve_viol, _no_viol, None)

    def _dense(_):
        q_d, m_d = separate_legs_p_init(nets, q29, q_lo29, q_hi29, start_gap=start_gap, steps=steps)
        m_masked = m_d & active_mask
        return jnp.where(m_masked[:, None], q_d, q29), m_masked

    return jax.lax.cond(
        n_active == 0,
        _fast_none,
        lambda _: jax.lax.cond(n_active <= cap, _compact, _dense, None),
        None,
    )
