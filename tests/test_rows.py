"""Small analytical networks test the active row VJP, including the dense fallback."""
import os

import jax
import jax.numpy as jnp
import numpy as np

from xmimic.gap_nets import _clearance_rows, _closing_gap


def proxy(q):
    return q[:, 0] * q[:, 1] + q[:, 2] ** 2


def distances(q):
    return jnp.stack([proxy(q), q[:, 0] - q[:, 2]], axis=-1)


def test_active_rows(evaluate, divisor):
    os.environ["XMIMIC_GAP_SPARSE"] = "1"
    n = 8192
    poses = jnp.arange(n * 3, dtype=jnp.float32).reshape(n, 3) / n

    @jax.jit
    def backward(q, d):
        apply = lambda x: _clearance_rows(evaluate, x, divisor)
        pred, pullback = jax.vjp(apply, q)
        return pred, pullback(d)[0]

    @jax.jit
    def dense(q, d):
        values, pullback = jax.vjp(evaluate, q)
        return values, pullback(d)[0]

    values = evaluate(poses)
    limit = n // divisor
    for active in (0, 1, limit - 1, limit, limit + 1, n):
        # Put active rows last so a truncated list or a bad fill value is visible.
        d = jnp.zeros_like(values)
        d = d.at[n - active:].set(1.)
        if d.ndim == 2:
            d = d.at[::2, 0].set(0.)
        pred, grad = backward(poses, d)
        expected, derivative = dense(poses, d)
        np.testing.assert_array_equal(pred, expected)
        np.testing.assert_array_equal(grad, derivative)


def test_time_dependent_margin():
    os.environ["XMIMIC_GAP_SPARSE"] = "1"
    # The detached lead depends on adjacent rows even when only one receives a gradient.
    poses = jnp.full((8192, 3), 0.1)
    poses = poses.at[4096:4100, 2].set(.002)

    def cost(q, compact):
        gap = _clearance_rows(proxy, q, 16) if compact else proxy(q)
        anticipated = _closing_gap(gap, 64, 1., .015)
        return jnp.maximum(.012 - anticipated, 0).sum()

    evaluate = jax.jit(jax.value_and_grad(cost), static_argnums=1)
    value, grad = evaluate(poses, False)
    assert 0 < np.count_nonzero(grad) < 20
    test_value, test_grad = evaluate(poses, True)
    np.testing.assert_array_equal(test_value, value)
    np.testing.assert_array_equal(test_grad, grad)


def test_default_keeps_forward_mode():
    os.environ.pop("XMIMIC_GAP_SPARSE", None)
    poses = jnp.ones((8192, 3))
    fn = lambda x: _clearance_rows(proxy, x, 16)
    _, tangent = jax.jvp(fn, (poses,), (poses,))
    np.testing.assert_array_equal(tangent, jnp.full((8192,), 4.))

if __name__ == "__main__":
    for case in ((proxy, 16), (distances, 4)):
        test_active_rows(*case)
    test_time_dependent_margin()
    test_default_keeps_forward_mode()
    print("PASS test_rows")
