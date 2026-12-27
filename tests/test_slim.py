"""Stored programs without PTX text and names (xmimic/slim.py): JAX_PLATFORMS=cpu python tests/test_slim.py"""

import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xmimic import slim as s  # noqa: E402


def field(number, content):
    if isinstance(content, int):
        return s._number(number << 3) + s._number(content)
    return s._number(number << 3 | 2) + s._number(len(content)) + content


KERNELS, PTX = bytes(range(256)) * 300, b"//\n.version 8.0\n.target sm_90\n" + b"x" * 5000


def program(text=PTX, names=True, binary=KERNELS):
    """Two computations of two instructions each, as XLA's messages nest them."""
    def instruction(i):
        return (field(1, b"add.%d" % i) + field(2, b"add") + (field(7, field(2, b"jit(train)/very/long/name") + field(4, 300)) if names else b"")
                + field(8, field(7, b"\x07" * 700)) + field(35, 1 << 40 | i) + b"\x79" + b"12345678")  # field 15: eight fixed bytes
    computation = lambda c: field(1, b"c%d" % c) + field(2, instruction(2 * c)) + field(2, instruction(2 * c + 1)) + field(5, c)  # noqa: E731
    module = field(1, b"jit_chunk") + field(3, computation(0)) + field(3, computation(1)) + field(7, b"schedule")
    result = field(1, field(1, module) + field(2, b"config")) + field(2, b"buffers") + (field(3, text) if text else b"") + (field(4, binary) if binary else b"")
    return field(1, result) + field(2, b"options") + field(3, b"client")


def test_only_text_and_names_go():
    assert s.slim(program()) == program(text=b"", names=False)
    assert len(program()) - len(s.slim(program())) > len(PTX)


def test_other_formats_are_refused():
    for name, bad in dict(no_binary=program(binary=b""), other_text=program(text=b"something else"), no_text=program(text=b""),
                          cut=program()[:-3], noise=b"\x0f\x01\x02\x03").items():  # fmt: skip
        try:
            s.slim(bad)
        except (ValueError, IndexError, StopIteration):
            continue
        raise AssertionError(name)


def test_the_cache_stores_it_and_falls_back():
    import jax
    import jax.numpy as jnp
    import numpy as np

    from xmimic import aot_cache

    x = jnp.arange(4.0)
    compiled = jax.jit(lambda x: 2 * x + 1).lower(x).compile()
    jaxs = aot_cache.serialize_executable
    works = lambda stored: np.array_equal(jaxs.deserialize_and_load(*stored)(x), [1, 3, 5, 7])  # noqa: E731
    seen = []
    with patch.object(aot_cache, "slim", lambda b: seen.append(b) or b):
        assert works(aot_cache._serialize(compiled)) and not seen, "only programs for a card"
        with patch.object(aot_cache.jax, "default_backend", lambda: "gpu"):
            assert works(aot_cache._serialize(compiled)) and len(seen) == 1
            with patch.object(jaxs._JaxPjrtPickler, "persistent_id", lambda self, obj, old=jaxs._JaxPjrtPickler.persistent_id: ("exec", b"the program") if (old(self, obj) or ("",))[0] == "exec" else old(self, obj)):
                assert aot_cache._serialize(compiled) == jaxs.serialize(compiled), "everything else is stored as JAX does"
    with patch.object(aot_cache.jax, "default_backend", lambda: "gpu"), patch.object(aot_cache, "slim", side_effect=ValueError("another XLA")):
        assert works(aot_cache._serialize(compiled)), "in full"


if __name__ == "__main__":
    for test in (test_only_text_and_names_go, test_other_formats_are_refused, test_the_cache_stores_it_and_falls_back):
        test()
        print(f"PASS {test.__name__}", flush=True)
