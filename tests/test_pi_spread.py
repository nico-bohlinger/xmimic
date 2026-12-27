"""CPU checks for replay worlds and reference starts in imagination."""

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np

from xmimic.config import parse_args
from xmimic.fast import _replay_worlds
from xmimic.practice import _reference_grid


class TestSpread(unittest.TestCase):
    def test_worlds(self):
        for worlds, count in [(4096, 1536), (5120, 4608), (4096, 6144), (32, 90)]:
            run = jax.jit(lambda k: _replay_worlds(k, worlds, count))
            ids = np.asarray(run(jax.random.PRNGKey(0)))
            self.assertEqual(len(ids), count)
            self.assertTrue(np.all((ids >= 0) & (ids < worlds)))
            for i in range(0, count, worlds):
                block = ids[i:i + worlds]
                self.assertEqual(len(np.unique(block)), len(block))

    def test_reference(self):
        @jax.jit
        def draw(cdf, key):
            a, b = jax.random.split(key)
            return _reference_grid(cdf, a, b, 256)

        for mass in (0., .7, 1.):
            p = np.array([.5, 0., .25, .25], np.float32) * mass
            cdf = jnp.cumsum(p)
            hist = []
            for key in jax.random.split(jax.random.PRNGKey(1), 32):
                active, clip = map(np.asarray, draw(cdf, key))
                self.assertTrue(np.all((clip >= 0) & (clip < len(p))))
                self.assertLess(abs(active.sum() - 256 * mass), 1.)
                np.testing.assert_allclose(np.bincount(clip[active], minlength=4), 256 * p, atol=1.)
                np.testing.assert_allclose(np.bincount(clip[~active], minlength=4), 64 * (1. - mass), atol=1.)
                hist.append(np.bincount(clip, minlength=4) / 256.)
            np.testing.assert_allclose(np.mean(hist, axis=0), p + (1.-mass) / 4, atol=.002)

    def test_options(self):
        self.assertEqual(parse_args([]).pi_spread, 0)
        for i in (1, 2, 3):
            c = parse_args(["--pi_spread", str(i), "--learner", "fast"])
            self.assertEqual(c.pi_spread, i)
        with self.assertRaises(ValueError):
            parse_args(["--pi_spread", "4"])


if __name__ == "__main__":
    unittest.main()
