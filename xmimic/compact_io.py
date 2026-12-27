"""Host-only reader of the packed motion store. Importing it starts neither JAX nor CUDA, so a run reads while it imports."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import threading

import numpy as np

ARRAYS = ("root_p", "rest_fp16", "clip_id", "clip_start", "clip_end", "bin_clip", "bin_start", "frame_bin")


def _open_npy_blocks(path: str, block: int = 32 << 20):
    """The array as a view of the file, and the blocks to read before it is used."""
    try:
        arr = np.load(path, mmap_mode="r")
    except ValueError as err:
        raise EOFError(f"{path} is truncated: {err}") from err
    file = open(path, "rb", buffering=0)  # noqa: SIM115  (one for all threads: a network file system lets them wait up to 1 s when they open it again and again)
    size = os.path.getsize(path)
    return arr, [(file, a, min(a + block, size)) for a in range(0, size, block)]


_own = threading.local()


def _read_npy_block(block):
    """Into the file cache of the node, through one small buffer per thread. Reading into 8 GB of new memory holds the lock of the
    address space at every page, and longest on a node with fragmented memory: the imports beside it then wait for seconds."""
    file, offset, end = block
    if not hasattr(_own, "buffer"):
        _own.buffer = memoryview(bytearray(1 << 20))
    while offset < end:
        n = os.preadv(file.fileno(), [_own.buffer[: end - offset]], offset)
        if n == 0:
            raise EOFError(f"{file.name} is truncated")
        offset += n


def _read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


class CompactRead:
    """Reads start now. ``place`` copies every array to the card as soon as it is in memory, ``take`` hands everything over."""

    def __init__(self, compact_dir, threads=32):
        directory = os.path.abspath(compact_dir)  # the model loader changes the working directory
        self.pool, self.mover = ThreadPoolExecutor(threads), ThreadPoolExecutor(1)
        raw = self.pool.submit(_read_bytes, os.path.join(directory, "meta.json"))
        self.meta = self.pool.submit(lambda: json.loads(raw.result()))
        self.meta_sha256 = self.pool.submit(lambda: hashlib.sha256(raw.result()).hexdigest())
        self.arrays, self.placed = {}, False
        for name in ARRAYS[2:] + ARRAYS[:2]:  # the small ones first
            array, blocks = _open_npy_blocks(os.path.join(directory, f"{name}.npy"))
            self.arrays[name] = array, [self.pool.submit(_read_npy_block, b) for b in blocks]

    @staticmethod
    def _move(array, reads, put):
        for r in reads:
            r.result()  # raises what the worker raised
        return put(array)

    def place(self, put):
        """Start ``put`` (host array -> device array) for every array, in one thread beside the caller. A second call changes nothing."""
        if self.placed:
            return self
        self.arrays, self.placed = {k: self.mover.submit(self._move, *v, put) for k, v in self.arrays.items()}, True
        return self

    def take(self):
        if not self.placed:
            self.place(lambda x: x)
        arrays, meta = {k: v.result() for k, v in self.arrays.items()}, self.meta.result()
        self.pool.shutdown(), self.mover.shutdown()
        return arrays, meta


def prefetch(cfg):
    """The running read of the packed store, or None when the run selects clips (load_bones_store handles those)."""
    directory = os.path.join(cfg.bones_store, "compact")
    if (os.environ.get("XMIMIC_PREFETCH", "1") == "0" or not cfg.bones_store or cfg.bones_limit or cfg.bones_clip_list
            or not os.path.isfile(os.path.join(directory, "meta.json"))):  # fmt: skip
        return None
    return CompactRead(directory)
