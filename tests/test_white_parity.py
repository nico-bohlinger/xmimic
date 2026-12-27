"""Synthetic CPU only. Run PYTHONPATH=. JAX_PLATFORMS=cpu python tests/test_white_parity.py."""
import unittest
import jax
import jax.numpy as jnp
import numpy as np
from xmimic import aot_cache, config, fast, fast_nets as fn, multi_gpu, nets, optim, sym


def mirror():
    return np.array([2, 1, 0, 3, 5, 4, 6]), np.array([-1, 1, -1, -1, 1, 1, 1], np.float32)


def finite_polar(X, ns):
    X = X / (max(np.linalg.norm(X), 1e-7) * 1.02)
    for i, (a, b, c) in enumerate(optim.POLAR_COEFFS + (optim.NS_COEFFS,) * ns + (fn.EXACT5_COEFFS,) * 2):
        if i < 4:
            a, b, c = a / 1.01, b / 1.01**3, c / 1.01**5
        R = X @ X.T
        X = a * X + (b * R + c * (R @ R)) @ X
    return X


def reference(W, g, ns):
    U = finite_polar(W @ g, ns)
    B = W.T @ U
    return B * (np.linalg.norm(U) / np.linalg.norm(B))


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b))


class WhiteChecks(unittest.TestCase):
    def test_inverse_and_polar(self):
        rng = np.random.default_rng(42)
        for mi, output in [(mirror(), 16), (sym.swap(62), 16), (sym.swap(14), 72),
                           ((np.arange(5), -np.ones(5)), 4)]:
            p, s = mi
            P = np.eye(len(p))[p] * s[:, None]
            x = rng.normal(size=(5, len(p)))
            A = x.T @ x / len(x)
            A = (A + P @ A @ P) * .5
            damp = .2
            reg = A + (damp * np.trace(A)/len(A) + 1e-8) * np.eye(len(A))
            vals, vecs = np.linalg.eigh(reg)
            W = (vecs * vals**-.5) @ vecs.T
            factors = fn.parity_inverse(jnp.asarray(A, jnp.float32), damp, mi)
            E = np.eye(len(p))
            a = np.flatnonzero(np.arange(len(p)) < p)
            parts = []
            for sign, C in zip((1, -1), np.asarray(factors)):
                b = np.flatnonzero((p == np.arange(len(p))) & (s == sign))
                basis = np.concatenate(((E[a] + sign * P[a]) / np.sqrt(2), E[b]))
                if len(basis):
                    parts.append(basis.T @ C[:len(basis), :len(basis)] @ basis)
            R = sum(parts)
            np.testing.assert_allclose(R.T @ R @ reg, np.eye(len(A)), atol=3e-5)
            np.testing.assert_allclose(P @ R, R @ P, atol=1e-7)
            g = rng.normal(size=(len(p), output // 2)).astype(np.float32)
            g = np.concatenate((g, P @ g), axis=-1)
            for ns in (1, 2):
                expected = reference(W, g, ns)
                # Independent check that the *finite* polynomial cancels the Cholesky rotation.
                exact = reference(np.linalg.inv(np.linalg.cholesky(reg)), g, ns)
                self.assertLess(rel(exact, expected), 1e-9)
                self.assertLess(rel(reference(R, g, ns), expected), 2e-5)
                out = fn.newton_schulz_in_polar(jnp.asarray(g[None], jnp.float32), extra_ns=ns,
                                                maps=(mi, sym.swap(output)), factors=factors)[0]
                print('shape', g.shape, 'ns', ns, 'fp64', rel(exact, expected), 'fp32 factor', rel(reference(R, g, ns), expected),
                      'fp16 polynomial', rel(out, expected))
                np.testing.assert_array_equal(np.asarray(out)[:, output // 2:], P @ np.asarray(out)[:, :output // 2])
                self.assertLess(rel(out, expected), .05)

    def test_awll_apply(self):
        cfg = config.Config(layout="AWLL", pi_white=.2, pi_white_every=10, pi_white_parity=1,
                            pi_in_polar=2, pi_in_blocks=1, pi_sym=1, pi_muon_in=1, pi_normuon=1,
                            ns_steps=3, ns_polar=1, horizon=3)
        xm = object.__new__(fast.FastXMimic)
        xm.cfg = cfg
        maps = {"enc": [mirror(), sym.swap(16), sym.swap(8), sym.swap(4)],
                "dec": [(np.arange(7), np.ones(7)), sym.swap(16), sym.swap(8), mirror()]}
        xm.sym = {"pi": maps}
        rng = np.random.default_rng(19)
        rand = lambda shape: jnp.asarray(rng.normal(size=shape), jnp.float32)
        params, aux = {}, {}
        for k, chain in maps.items():
            ds = [len(mi[0]) for mi in chain]
            params[k] = [{"w": rand((n, m)), "b": rand((m,))} for n, m in zip(ds, ds[1:])]
            aux[k + "_in"] = [rand((3, 12, d+3)).astype(jnp.bfloat16) for d in ds[:-1]]
        g = sym.proj_tree(jax.tree.map(lambda a: rand(a.shape), params), maps)
        pi = sym.proj_tree(params, maps)
        xm.pi_mask = {k: nets.muon_mask(v, True) for k, v in pi.items()}
        xm.pi_sym_block_mask = {k: nets.muon_mask(v, False) for k, v in pi.items()}
        cov = jax.tree.map(lambda x: jnp.eye(len(x), dtype=jnp.float32), xm.white_zero(pi))
        winv = {k:[fn.parity_identity(maps[k][0]), *c[1:]] for k,c in cov.items()}
        state = {**optim.init(pi, xm.pi_mask), "cov": cov, "winv": winv}
        carry = dict(pi=pi, avg=(pi, {}), pi_b={}, avg_n=jnp.int32(0), opt_pi=state, nonfinite=jnp.int32(0))

        @jax.jit
        def step(old, wc, grads):
            new, _ = xm.policy_apply(old, grads, 1e-3, white_now=wc, pair_even=True)
            return dict(old, **new)

        def equal(a, b):
            self.assertEqual(jax.tree.structure(a), jax.tree.structure(b))
            for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                np.testing.assert_array_equal(x, y)

        aux.update({k: rand((3, 12)) for k in ("F_all", "r", "c_t", "d", "surv")})
        xm.policy_grads = lambda carry, motion, start, hist, keys, rows: (jnp.float32(0), start, hist)
        xm.critic_features = lambda motion, a: a["r"]
        aux["f"] = jnp.zeros(12)
        unpack = multi_gpu.make_unpack3(xm.white_zero(pi))

        @jax.jit
        def packed_part(old, a, grads):
            *_, wc = xm.policy_part({"motion": None}, old, jax.random.PRNGKey(3), (a, grads), 0, 12,
                                    return_white=True, pair_even=True)
            return multi_gpu.pack3(wc)

        sample = unpack(packed_part(carry, aux, g))
        equal(unpack(packed_part(dict(carry, avg_n=jnp.int32(1)), aux, g)), xm.white_zero(pi))
        for x, y in zip(jax.tree.leaves(xm.white_moments(aux, pi)), jax.tree.leaves(sample)):
            np.testing.assert_allclose(x, y, atol=2e-6)
        hlo = step.lower(carry, sample, g).as_text()
        self.assertNotIn("syevd", hlo)
        new = step(carry, sample, g)
        self.assertEqual(int(new["opt_pi"]["t"]), 1)
        equal(new["pi"], sym.proj_tree(new["pi"], maps))
        self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(new)))
        equal(new["opt_pi"]["cov"], sample)
        changed = jax.tree.map(lambda x: x * 4, sample)
        for t in (1, 19, 21, 22):
            skipped = step(dict(new, avg_n=jnp.int32(t)), changed, g)
            for field in ("cov", "winv"):
                equal(new["opt_pi"][field], skipped["opt_pi"][field])
        for t, keep in ((2, .5), (20, cfg.pi_white_mem**10)):
            due = step(dict(new, avg_n=jnp.int32(t)), changed, g)
            for x, y in zip(jax.tree.leaves(sample), jax.tree.leaves(due["opt_pi"]["cov"])):
                np.testing.assert_allclose(y, (keep + (1-keep)*4)*x, rtol=3e-6)
        bad = step(dict(new, avg_n=jnp.int32(2)), jax.tree.map(lambda x: -1e4*jnp.eye(len(x)), sample), g)
        for field in ("cov", "winv"):
            equal(new["opt_pi"][field], bad["opt_pi"][field])
        failed = step(new, sample, jax.tree.map(lambda x: x * jnp.nan, g))
        equal(new["pi"], failed["pi"])
        self.assertEqual(int(failed["nonfinite"]), 1)

    def test_guards(self):
        args = "--pi_white_parity 1 --pi_white 0.2 --pi_sym 1 --pi_muon_in 1 --pi_in_polar 2 --pi_in_blocks 1".split()
        self.assertFalse(config.parse_args([]).pi_white_parity)
        self.assertEqual(config.parse_args(args).pi_white_parity, 1)
        self.assertEqual(aot_cache._structural_cfg(config.parse_args(args))["pi_white_parity"], 1)
        for bad in ["--pi_sym 0", "--pi_white 0", "--pi_white_every 0", "--pi_in_blocks 0",
                    "--pi_muon_in 0", "--layout AWLL --pi_white_every 9"]:
            with self.assertRaises(ValueError):
                config.parse_args(args + bad.split())


if __name__ == "__main__":
    unittest.main()
