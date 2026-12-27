"""The motion library's way to the card (xmimic/card_copy.py), with a CUDA made of host memory: JAX_PLATFORMS=cpu python tests/test_card_copy.py"""

import ctypes
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax  # noqa: E402
import numpy as np  # noqa: E402

from xmimic import card_copy  # noqa: E402


class Cuda:
    """The calls that card_copy makes. ``fail``: the name of one that reports an error."""

    def __init__(self, fail=None):
        self.fail, self.open, self.moved, self.threads = fail, {}, 0, set()

    def __getattr__(self, name):
        call = {"cuMemHostAlloc": self.alloc, "cuMemFreeHost": self.free, "cuMemcpyHtoD_v2": self.copy}.get(name, lambda *_: 0)
        return (lambda *_: 304) if name == self.fail else call

    def alloc(self, pointer, size, _):
        buffer = ctypes.create_string_buffer(size.value)
        pointer._obj.value = ctypes.addressof(buffer)
        self.open[pointer._obj.value] = buffer
        return 0

    def free(self, pointer):
        del self.open[pointer.value]
        return 0

    def copy(self, to, source, size):
        ctypes.memmove(to.value, source, size.value)
        self.moved += size.value
        self.threads.add(threading.get_ident())
        return 0


def views(folder):
    rng = np.random.default_rng(0)
    for name, a in dict(rest=rng.integers(0, 1 << 16, (3001, 73), np.uint16).view(np.float16), root=rng.normal(size=(5000, 3)).astype(np.float32),
                        clip=np.arange(4096, dtype=np.int32)).items():  # fmt: skip
        np.save(folder / f"{name}.npy", a)
        yield np.load(folder / f"{name}.npy", mmap_mode="r")


def test_the_bytes_of_the_file():
    """Every piece at its place, whatever the size of the last one; the page-locked memory is given back."""
    card = types.SimpleNamespace(platform="gpu", local_hardware_id=0)
    empty = lambda shape, dtype, device: jax.device_put(np.full(shape, 7, dtype))  # noqa: E731
    with tempfile.TemporaryDirectory() as folder:
        for view in views(Path(folder)):
            for piece in (64, 1000, 4096, 1 << 20):
                cuda = Cuda()
                with (patch.object(card_copy.jax, "local_devices", lambda: [card]), patch.object(card_copy.jnp, "empty", empty),
                      patch.object(card_copy, "_cuda", lambda: cuda), patch.object(card_copy, "LARGE", 1), patch.object(card_copy, "PIECE", piece)):  # fmt: skip
                    got = card_copy.to_card(view)
                assert np.asarray(got).tobytes() == view.tobytes() and got.dtype == view.dtype and got.shape == view.shape
                assert cuda.moved == view.nbytes and not cuda.open


def test_otherwise_through_jax():
    card = types.SimpleNamespace(platform="gpu", local_hardware_id=0)
    with tempfile.TemporaryDirectory() as folder:
        view = next(views(Path(folder)))
        with patch.object(card_copy, "_cuda", side_effect=AssertionError("not here")):
            for large in (1, 1 << 30):  # no card; a small array
                with patch.object(card_copy, "LARGE", large):
                    assert np.asarray(card_copy.to_card(view)).tobytes() == view.tobytes()
        for fail in ("cuDevicePrimaryCtxRetain", "cuMemHostAlloc", "cuMemcpyHtoD_v2"):
            cuda = Cuda(fail)
            with (patch.object(card_copy.jax, "local_devices", lambda: [card]), patch.object(card_copy.jnp, "empty", lambda s, d, device: jax.numpy.zeros(s, d)),
                  patch.object(card_copy, "_cuda", lambda: cuda), patch.object(card_copy, "LARGE", 1)):  # fmt: skip
                assert np.asarray(card_copy.to_card(view)).tobytes() == view.tobytes()
            assert not cuda.open


if __name__ == "__main__":
    for test in (test_the_bytes_of_the_file, test_otherwise_through_jax):
        test()
        print(f"PASS {test.__name__}", flush=True)
