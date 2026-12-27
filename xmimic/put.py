"""Host values to the card without a compiled program. jnp.asarray(x, dtype) compiles a small conversion for every new shape, 0.01 s each on
the main thread of a launch; here NumPy converts, with the same rounding."""

import jax
import numpy as np


def put(x, dtype=None):
    return jax.device_put(np.asarray(x, None if dtype is None else np.dtype(dtype)))


def scalar(dtype, x):
    return jax.device_put(np.asarray(dtype(x)))


def key(seed):
    """jax.random.PRNGKey(seed) of the default generator."""
    if jax.config.jax_enable_x64 or jax.config.jax_default_prng_impl != "threefry2x32" or jax.config.jax_enable_custom_prng or not 0 <= seed < 2**31:
        return jax.random.PRNGKey(seed)
    return jax.device_put(np.array([0, seed], np.uint32))
