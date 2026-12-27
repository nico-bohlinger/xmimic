"""Large files to the card, quicker than through JAX. JAX moves one array view in one thread and holds the interpreter lock for part of
it; the 7.9 GB of the motion library kept the card's queue busy for about 1 s of a launch, and the main thread waited behind it. Here
threads read the file into small page-locked buffers and copy from those: 0.2 s. The bytes on the card are those of the file."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import queue

import jax
import jax.numpy as jnp
import numpy as np

THREADS, PIECE = 8, 4 << 20
LARGE = 64 << 20


def _cuda():
    return ctypes.CDLL("libcuda.so.1")


def _check(code, what):
    if code:
        raise RuntimeError(f"{what}: CUDA error {code}")


def _copy(cuda, ordinal, path, offset, address, size):
    """``size`` bytes of the file from ``offset`` on, to ``address`` on the card. They are there when this returns."""
    device, context, pinned = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p()
    _check(cuda.cuDeviceGet(ctypes.byref(device), ordinal), "cuDeviceGet")
    _check(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device), "cuDevicePrimaryCtxRetain")  # the context of JAX
    file = os.open(path, os.O_RDONLY)
    try:
        _check(cuda.cuCtxSetCurrent(context), "cuCtxSetCurrent")
        _check(cuda.cuMemHostAlloc(ctypes.byref(pinned), ctypes.c_size_t(THREADS * PIECE), 0), "cuMemHostAlloc")
        free = queue.SimpleQueue()
        for i in range(THREADS):
            free.put(pinned.value + i * PIECE)

        def piece(at):
            _check(cuda.cuCtxSetCurrent(context), "cuCtxSetCurrent")
            n, done, buffer = min(PIECE, size - at), 0, free.get()
            try:
                view = memoryview((ctypes.c_char * n).from_address(buffer)).cast("B")
                while done < n:
                    got = os.preadv(file, [view[done:]], offset + at + done)
                    if got == 0:
                        raise EOFError(f"{path} is truncated")
                    done += got
                _check(cuda.cuMemcpyHtoD_v2(ctypes.c_uint64(address + at), ctypes.c_void_p(buffer), ctypes.c_size_t(n)), "cuMemcpyHtoD")
            finally:
                free.put(buffer)

        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(piece, range(0, size, PIECE)))
    finally:
        os.close(file)
        if pinned:
            cuda.cuMemFreeHost(pinned)
        cuda.cuDevicePrimaryCtxRelease_v2(device)


def first_use():
    """One small array and one small program. JAX imports its plugin and about 30 modules for them: on the main thread, before to_card runs in others.
    Two threads that import parts of jaxlib at once can find half a module."""
    jnp.asarray(np.zeros(1, np.float32)), jnp.empty(1, np.float32, device=jax.local_devices()[0])


def to_card(array, device=None):
    """jnp.asarray of a file view (numpy.memmap), optionally targeting an explicit GPU device."""
    card = jax.local_devices()[0] if device is None else device
    fallback = (lambda x: jnp.asarray(x)) if device is None else (lambda x: jax.device_put(jnp.asarray(x), card))
    filename = getattr(array, "filename", None)
    if filename is None or card.platform != "gpu" or array.nbytes < LARGE or not array.flags.c_contiguous:
        return fallback(array)
    try:
        there = jnp.empty(array.shape, array.dtype, device=card).block_until_ready()  # nobody else has it yet
        _copy(_cuda(), card.local_hardware_id, filename, array.offset, there.unsafe_buffer_pointer(), array.nbytes)
        return there
    except (OSError, RuntimeError) as err:
        print(f"[start] {os.path.basename(filename)} goes to the card through JAX: {err!r}"[:200], flush=True)
        return fallback(array)
