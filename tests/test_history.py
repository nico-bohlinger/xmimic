"""From the patched tree, run python /path/to/test_history.py."""
import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from xmimic.config import parse_args
from xmimic.fast_nets import _history_contrast, optim_step


class History(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(42)
        self.draw = lambda dims: jnp.asarray(gen.normal(size=dims), jnp.float32)

    def test_flag(self):
        self.assertEqual(parse_args([]).pi_history_muon, 0)
        for args in ('--pi_muon_in 0', '--pi_muon_in 1 --hist 1'):
            with self.assertRaises(ValueError):
                parse_args(('--pi_history_muon 1 ' + args).split())
        self.assertEqual(parse_args('--pi_history_muon 1 --pi_muon_in 1'.split()).pi_history_muon, 1)

    def test_adjoint(self):
        x, y = [self.draw((251 + 990, 8)) for _ in range(2)]
        transform = lambda v: _history_contrast(v, 10, 251)
        np.testing.assert_array_equal(x[:251], transform(x)[:251])
        np.testing.assert_allclose(jnp.vdot(x, transform(y)), jnp.vdot(transform(x), y), atol=.0002, rtol=.00002)
        a, b = [v[251:].reshape(10, -1) for v in (x, transform(x))]
        np.testing.assert_allclose(a.mean(0), b.mean(0), atol=5e-7)
        np.testing.assert_allclose(jnp.diff(b, axis=0), 2 * jnp.diff(a, axis=0), atol=1e-6)

    def test_step(self):
        # Both inputs have identical shapes. Only the decoder may be changed.
        def model():
            return {k: [{"w": self.draw((48, 16))}] for k in ("enc", "dec")}
        p, g = model(), model()
        opt = {"t": jnp.int32(0), "leaves": jax.tree.map(lambda v: {"buf": jnp.zeros_like(v)}, p)}
        mask = jax.tree.map(lambda _: True, g)
        axes = (4, 8)

        def step(g, h=None):
            return optim_step(p, g, opt, mask, .01, ns_steps=3, ns_polar=1, normuon=True, history=h)
        update, state = jax.jit(lambda g: step(g, axes))(g)
        transformed = jax.tree.map(lambda v: v, g)
        transformed["dec"][0]["w"] = _history_contrast(g["dec"][0]["w"], *axes)
        baseline, moment = jax.jit(step)(transformed)
        np.testing.assert_array_equal(update["enc"][0]["w"], baseline["enc"][0]["w"])
        w = p["dec"][0]["w"]
        expected = w - _history_contrast(w - baseline["dec"][0]["w"], *axes)
        np.testing.assert_allclose(update["dec"][0]["w"], expected, atol=2e-6)
        np.testing.assert_allclose(state["leaves"]["dec"][0]["w"]["buf"], moment["leaves"]["dec"][0]["w"]["buf"], atol=1e-6)
        mask["dec"][0]["w"] = False
        with self.assertRaises(ValueError):
            step(g, axes)


if __name__ == "__main__":
    unittest.main()
