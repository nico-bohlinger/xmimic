"""python tests/test_rollout.py: the imagined rollout as one call (native/rollout.cpp, switch native) against the same kernels called one by one (xmimic/chain.py), on
random numbers and with a number of rows that is a multiple of nothing (one GPU, seconds). First without, then with the body coordinates in the policy's inputs."""

import os
import sys

os.environ["XMIMIC_FAST_OPTS"] = "chain,native"  # read when the library is loaded
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax
import jax.numpy as jnp
from test_chain import B, BF16, H, META, NF, NH, Q0, SKIP, bf, chain, goal1, half, nets, rand, setup, step_inputs, wide
from test_chain import PolicyBody, close

POLICY, MODEL = (512, 256, 256), (512, 512)  # hidden widths


def layers(sizes, gains):
    """[(weight, bias[, gain])] of a network with these widths, every product about as large as its input."""
    sizes = [chain.padded(n) for n in sizes]
    out = []
    for i, (n, m) in enumerate(zip(sizes, sizes[1:])):
        last = i == len(sizes) - 2
        gain = () if not gains else (None,) if last else (1.0 + 0.1 * rand(m),)
        out.append((half(rand(n, m, size=n**-0.5)), rand(70 if gains and last else m, size=0.1), *gain))
    return out


def inputs(body, i, see):
    C, rr, noise, dq0, _, _ = step_inputs(i)
    more = dict(first=goal1(), see=rand(B, chain.seen())) if see else {}
    front = chain.CODE + SKIP + NH + chain.seen()
    given = dict(**more, skip=rand(H, B, SKIP), X=i["X"], ft=i["ft"], hist=half(rand(B, NH)), a=i["a"], ref=i["ref"], rr=rr, noise=noise, xi=i["xi"], xi_norm=i["xi_norm"], dq0=dq0, step=C,
                 dec=layers((front, *POLICY, 29), False), wm=layers((NF + 29 + i["xi_norm"].shape[1] + body.F, *MODEL, 70), True), body=i["body"], scale=i["scale"])  # fmt: skip
    taps = tuple(jnp.zeros((H, B, w.shape[1]), BF16) for w, _ in given["dec"])
    return (rand(H, B, chain.CODE), taps), given


def results(size, learned, given, cotangent):
    @jax.jit
    def f(learned, given, cotangent):
        out, vjp = jax.vjp(lambda x: chain.rollout(size, x, given), learned)
        return out, vjp((*cotangent, tuple(jnp.zeros_like(x) for x in out[4])))[0]

    return f(learned, given, cotangent)


if __name__ == "__main__":
    for part in (0, 3):
        body, i = setup()
        nets.PBODY = PolicyBody(META, part) if part else None
        bf.load(body)
        print(f"--pi_body {part}")
        learned, given = inputs(body, i, bool(part))
        cotangent = rand(B, 76), rand(H, B, 76), rand(H, B, 29), rand(H, B, 29)
        sizes = chain.Sizes(body.number, body.F, 2.0, 3.0, 0, False, bool(part))
        (want, dwant), (got, dgot) = (results(sizes._replace(native=native), learned, given, cotangent) for native in (False, True))
        # The two paths differ in the rounding of the ELU only (with the same ELU kernel all bits are equal). The actions are a bf16 product: one step is up to 8e-3.
        for name, a, b, limit in zip(("last state", "states", "actions", "actions before"), got, want, (1e-3, 1e-3, 1e-2, 1e-2)):
            close(f"rollout: {name}", a, b, limit)
        for k, (a, b) in enumerate(zip(got[4], want[4])):
            close(f"rollout: inputs of the policy's layer {k}", wide(a), wide(b), 1e-2)
        close("gradient: the encoder's output", dgot[0], dwant[0], 2e-2)
        for k, (a, b) in enumerate(zip(dgot[1], dwant[1])):
            close(f"gradient: product of the policy's layer {k}", wide(a), wide(b), 2e-2)
        assert all(float(jnp.abs(wide(x)).max()) > 0.0 for x in (*got[4], dgot[0], *dgot[1])), "zeros are equal to zeros"
    print("ROLLOUT_OK")
