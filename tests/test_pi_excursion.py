"""One-card imagination between the live and averaged policies."""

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
from xmimic.fast import _excursion


class TestExcursion(unittest.TestCase):
    def test_schedule(self):
        current = {k: [{"w": jnp.array([2., -3.])}] for k in ("enc", "dec")}
        average = {k: [{"w": jnp.array([4., 1.])}] for k in current}
        for part in ("enc", "dec", "both"):
            blend = jax.jit(lambda step: _excursion(current, average, part, step, 450))
            before, even, odd = (blend(jnp.int32(i)) for i in (449, 450, 451))
            for k in current:
                at = current[k][0]["w"]
                diff = .2 * (average[k][0]["w"] - at) if part in ("both", k) else 0.
                np.testing.assert_array_equal(before[k][0]["w"], at)
                np.testing.assert_allclose(even[k][0]["w"], at + diff, atol=1e-6)
                np.testing.assert_allclose(odd[k][0]["w"], at - diff, atol=1e-6)
                np.testing.assert_allclose((even[k][0]["w"] + odd[k][0]["w"]) / 2, at, atol=1e-6)

    def test_config(self):
        self.assertFalse(parse_args([]).pi_excursion)
        self.assertEqual(parse_args(["--pi_excursion", "both"]).pi_excursion_at, 450)
        for args in (["--pi_excursion", "bad"], ["--pi_excursion", "both", "--layout", "AL"],
                     ["--pi_excursion", "enc", "--pi_excursion_at", "-1"]):
            with self.assertRaises(ValueError):
                parse_args(args)


if __name__ == "__main__":
    unittest.main()
