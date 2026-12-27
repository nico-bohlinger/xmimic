"""--soft_height_horizon and --soft_tilt: the softer height and tilt costs inside the fall limits.   JAX_PLATFORMS=cpu python tests/test_height.py   (from the root of the tree)"""
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0,str(Path.cwd()/"xmimic"))
from config import parse_args

def penalty():
    source = Path("xmimic/fast.py").read_text()
    start = source.index("            height_cost = jnp.square")
    end = source.index("\n",source.index("            pen_t = height_cost +",start))
    block = textwrap.indent(textwrap.dedent(source[start:end]),"    ")
    scope = dict(PENALTY_HEIGHT=.08, PENALTY_TILT=.10, jnp=jnp, jax=jax)
    exec("def cost(c,H,dz_p,dg_p):\n"+block+"\n    return pen_t", scope)
    return scope["cost"]

def test_config():
    assert parse_args([]).soft_height_horizon == 0
    assert parse_args(["--soft_height_horizon","64","--term_pen","2"]).soft_height_horizon == 64
    try:
        parse_args(["--soft_height_horizon", "-1"])
    except ValueError:
        return
    raise AssertionError("a negative horizon was accepted")

def test_slope_and_tilt(threshold,horizon):
    cost = penalty()
    cfg = SimpleNamespace(soft_height_horizon=threshold, soft_tilt=0)
    x = jnp.linspace(0, .35, 351)
    old = lambda h: jnp.square(jax.nn.relu(h-.08)/.17)
    y, dy = jax.vmap(jax.value_and_grad(lambda h: cost(cfg,horizon,h,0.)))(x)
    ref, dr = jax.vmap(jax.value_and_grad(old))(x)
    np.testing.assert_allclose(cost(cfg,horizon,x,.55)-y, ((.55-.10)/.70)**2, atol=1e-6)
    if 0 < threshold <= horizon:
        assert jnp.all(jnp.diff(y)>=0.) and y[150]<ref[150]
        np.testing.assert_allclose(y[250:],ref[250:],atol=2e-6)
        np.testing.assert_allclose(dy[250:],dr[250:],atol=2e-5)
    else:
        np.testing.assert_array_equal(y,ref)
        np.testing.assert_array_equal(dy,dr)

def test_soft_tilt():
    cost, x = penalty(), jnp.linspace(0, .95, 951)
    old = lambda g: jnp.square(jax.nn.relu(g-.10)/.70)
    ref, dr = jax.vmap(jax.value_and_grad(old))(x)
    for soft, horizon in ((1, 64), (0, 64), (1, 32)):
        cfg = SimpleNamespace(soft_height_horizon=64, soft_tilt=soft)
        y, dy = jax.vmap(jax.value_and_grad(lambda g: cost(cfg,horizon,0.,g)))(x)
        if soft and horizon == 64:
            assert jnp.all(jnp.diff(y)>=0.) and y[400]<ref[400]
            np.testing.assert_allclose(y[801:],ref[801:],atol=2e-6)
            np.testing.assert_allclose(dy[801:],dr[801:],atol=2e-5)
        else:
            np.testing.assert_allclose(y,ref,atol=1e-7)
    try:
        parse_args(["--soft_tilt", "1"])
    except ValueError:
        return
    raise AssertionError("--soft_tilt was accepted without --soft_height_horizon")

if __name__ == "__main__":
    test_config()
    test_soft_tilt()
    for case in ((0, 64), (64, 24), (64, 32), (64, 64), (64, 80)):
        test_slope_and_tilt(*case)
    print("PASS test_height")
