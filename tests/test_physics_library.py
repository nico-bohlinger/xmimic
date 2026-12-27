"""The physics library holds the forward and no gradient (xmimic/nabla_fast.py): JAX_PLATFORMS=cpu python tests/test_physics_library.py    (nothing is compiled)"""

import copy
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("DK_ENGINE", "forest")
os.environ.setdefault("DK_ARCH", "sm_90")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax.numpy as jnp  # noqa: E402
from nablaengine import jax_ffi  # noqa: E402

from xmimic import nabla_fast  # noqa: E402
from xmimic.model import load_model  # noqa: E402
from xmimic.sim import LeanData, Sim  # noqa: E402


class Sources(Exception):
    pass


def sources(full_sc=True, newton=False):
    """{file: text} that would go to nvcc, {file: its -D options}."""

    def build(units, defines, *_, **__):
        raise Sources(units, defines)

    sim = Sim(*load_model(full_sc=full_sc, newton_contacts=newton), 8, None, physics="nabla", nabla_iters=30, full_sc=full_sc, lazy_engine=True)
    with patch.object(jax_ffi, "_build", build):
        try:
            sim.engine()
        except Sources as s:
            return s.args
    raise AssertionError("the library was not built")


def refused(error, f):
    try:
        f()
    except error:
        return True
    return False


def search_between_bodies():
    """--body_every: its places in the engine text are found, it is refused where it must not be used, and the exact search is the same call as before."""
    model = load_model(full_sc=True)
    build = dict(physics="nabla", full_sc=True, lazy_engine=True)
    assert refused(ValueError, lambda: Sim(*model, 8, None, eval_mode=True, body_every=2, **build)), "an evaluation must refuse the approximation"
    assert refused(ValueError, lambda: Sim(*model, 8, None, body_every=2, speed_limit=1, **build)), "single physics steps cannot leave a search out"
    assert Sim(*model, 8, None, eval_mode=True, **build).body_every == 1
    assert nabla_fast.call(30) == 30
    assert refused(RuntimeError, lambda: nabla_fast.call(30, 2)), "without the changed engine text the number would be read as Newton iterations"
    stock = dict(library_sources=jax_ffi.library_sources, _xmimic_fast=None, _newton_floor=False)
    for full, newton, between in ((True, False, 0), (True, True, 0), (False, False, 0), (False, True, 0), (True, False, 1), (True, True, 1)):
        with patch.dict(nabla_fast._CFG, hull=1, between=between), patch.multiple(jax_ffi, create=True, **stock):
            units, _ = sources(full, newton)
            found = [units["dk_kv0_n3.cu"].count(new) for _, new in nabla_fast.BETWEEN]
            assert all(found) if between else nabla_fast.KEPT not in units["dk_kv0_n3.cu"], f"only a run with the option gets another engine text: {full, newton, between}"
            assert refused(RuntimeError, lambda: nabla_fast.call(30, 2)) != bool(between)
            if between:
                numbers(nabla_fast.call)
                in_training_only(Sim(*model, 8, None, body_every=2, body_margin=5, **build))
    print("BODY_SEARCH_OK")


def in_training_only(sim):
    """A copy of the training's simulator in evaluation mode (real_pass.py) searches in every physics step."""
    seen = []

    def step(q, v, w, *_, iterations, **__):
        seen.append(iterations)
        return q, v, w

    sim.nb_step, sim.nb_iters, sim.nb_com_scale = step, 30, 1.0
    data = LeanData(*(jnp.zeros((8, n)) for n in (sim.m.nq, sim.m.nv, sim.m.nv, sim.m.nu)), jnp.zeros(8))
    check = copy.copy(sim)
    check.eval_mode = True
    for s in (sim, check):
        s.physics_nabla(data, jnp.zeros((8, sim.J)), jnp.zeros((8, sim.layout.dim)))
    assert seen == [nabla_fast.call(30, 2, 5), 30], seen


def numbers(call):
    calls = [call(30, every, margin) for every in (0, 1, 2, 4) for margin in (0, 5, 100)]
    assert len(set(calls)) == len(calls) and all(c % nabla_fast.CALL == 30 for c in calls)


def main():
    with patch.object(nabla_fast, "forward_only", lambda: None):
        stock, flags = sources()
    units, defines = sources()
    assert len(stock) == 13 and set(units) == {"dk_kv0_n3.cu", "dk_ffi.cu"}
    forward, before = units["dk_kv0_n3.cu"], stock["dk_kv0_n3.cu"]
    assert defines["dk_kv0_n3.cu"] == flags["dk_kv0_n3.cu"]
    for when, kernel in (("1", "k_adjoint"), ("DK_SPLIT", "k_substep")):
        empty = f"\n#if {when}\n  return;\n#endif"
        head, body = forward.split(empty, 1)
        assert head[head.rindex("__global__") :].startswith(f"__global__ void {kernel}(") and empty not in body
        forward = head + body
    assert forward == before, "every other kernel keeps its text"
    table = next(line for line in units["dk_ffi.cu"].splitlines() if "kAdjoint[3][4]" in line)
    assert table.count("nullptr") == 12 and "_adjoint" not in table.split("=")[1], "a gradient call must fail"
    print("PHYSICS_LIBRARY_OK, 2 files for nvcc instead of", len(stock))
    search_between_bodies()


if __name__ == "__main__":
    main()
