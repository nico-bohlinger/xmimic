"""Regression cases for one-pass variance of large, nearly constant inputs."""
import jax
import jax.numpy as jnp
import numpy as np
from xmimic import nets


def test_constant_columns_stay_finite():
    levels = jnp.array([.1, .9, 1.005, 1.3, 3.2, 6.1, 21.5, 47.5, 70.1])
    x = jnp.broadcast_to(levels, (4096, len(levels)))
    update = jax.jit(nets.rn_update_fused)
    for noise in (0., .0001):
        inputs = x + noise * jnp.where(jnp.arange(len(x))[:, None] % 2, 1., -1.)
        st = update(nets.rn_init(len(levels)), inputs)
        assert np.all(np.asarray(st["var"]) >= 0)
        assert np.isfinite(np.asarray(nets.rn_apply(st, inputs))).all()


def test_nonfinite_or_frozen_update_preserves_state():
    update = jax.jit(nets.rn_update_fused)
    x = jnp.ones((32, 4))
    st = nets.rn_init(4)
    for state, inputs in [(st, x.at[0, 0].set(jnp.nan)), ({**st, "count": jnp.float32(2e8)}, x)]:
        out = update(state, inputs)
        for key in state:
            np.testing.assert_array_equal(out[key], state[key])
