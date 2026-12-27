"""What can start before JAX is imported. Importing this module loads neither JAX nor NumPy. XMIMIC_PREFETCH=0 switches it off.

Modules: on a network file system an import mostly waits for one small file after the other. The files that an earlier run
imported are read by many threads, while the main thread imports them (Python's own way for that: a finder in sys.meta_path); a file that is not
on that list, or not read yet, is read as always. Cards: CUDA needs about 0.3 s to start and 0.5 s for its context on a card, which JAX then finds in place."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
from importlib.machinery import SourceFileLoader
from importlib.util import cache_from_source, spec_from_file_location
import os
import sys
import threading

_LISTED, _READ = {}, {}  # module: (file, is it a package), module: its running read


def _list_path():
    """The list belongs to this Python, its search path and this copy of the code."""
    place = "\n".join([sys.version, os.path.abspath(__file__), *sys.path])
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "xmimic", "start", f"imports_{hashlib.sha256(place.encode()).hexdigest()[:24]}.txt")


def _wake(card):
    try:
        cuda, context = ctypes.CDLL("libcuda.so.1"), ctypes.c_void_p()
    except OSError:  # no NVIDIA driver here
        return
    if cuda.cuInit(0) == 0:
        cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), card)  # an error (fewer cards) does no harm


def _on():
    return os.environ.get("XMIMIC_PREFETCH", "1") != "0" and os.environ.get("XMIMIC_AOT_CACHE", "0") not in ("", "0", "off", "false")


def cards(n):
    """``n``: how many cards the run uses. The settings of CUDA must be in the environment already."""
    for card in range(n if _on() and os.environ.get("JAX_PLATFORMS") != "cpu" else 0):
        threading.Thread(target=_wake, args=(card,), daemon=True).start()


def memory():
    """malloc grows the heap of a thread by single pages, and every page takes the lock of the address space: the threads that build stored programs and
    those that read files then wait for each other thousands of times. Larger steps, and nothing given back: 2.02 instead of 2.36 s for the training program."""
    if _on():
        libc = ctypes.CDLL(None)
        for setting, size in ((-1, 1 << 30), (-2, 64 << 20), (-3, 1 << 30)):  # M_TRIM_THRESHOLD, M_TOP_PAD, M_MMAP_THRESHOLD
            libc.mallopt(setting, size)


def card_info():
    """((major, minor), memory in MB, name) of the first visible card from the driver's own library: 0.4 to 1.2 s less than asking nvidia-smi.
    None if that does not work."""
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        visible, card = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip(), ctypes.c_void_p()
        if nvml.nvmlInit_v2():
            return None
        found = nvml.nvmlDeviceGetHandleByIndex_v2(int(visible or 0), ctypes.byref(card)) if (visible or "0").isdigit() else nvml.nvmlDeviceGetHandleByUUID(visible.encode(), ctypes.byref(card))
        major, minor, memory, name = ctypes.c_int(), ctypes.c_int(), (ctypes.c_ulonglong * 3)(), ctypes.create_string_buffer(96)
        if (found or nvml.nvmlDeviceGetCudaComputeCapability(card, ctypes.byref(major), ctypes.byref(minor))
                or nvml.nvmlDeviceGetMemoryInfo(card, memory) or nvml.nvmlDeviceGetName(card, name, 96)):  # fmt: skip
            return None
        return (major.value, minor.value), memory[0] >> 20, name.value.decode()
    except (OSError, AttributeError, ValueError):
        return None


class _Loader(SourceFileLoader):
    """Python's own loader for a module whose files a thread has read already. It checks and runs the module as always."""

    def path_stats(self, path):
        return _READ[self.name].result()[0]

    def get_data(self, path):
        _, name, data = _READ[self.name].result()
        return data if path == name else super().get_data(path)


class _Finder:
    """For sys.meta_path: finds the modules on the list, and leaves all others to Python."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if name not in _READ or _READ[name].cancel() or _READ[name].result() is None:  # not on the list, not read yet, or gone
            return None
        origin, package = _LISTED[name]
        return spec_from_file_location(name, origin, loader=_Loader(name, origin), submodule_search_locations=[os.path.dirname(origin)] if package else None)


def modules(threads=32):
    """Read the modules on the list, in threads."""
    if not _on():
        return
    try:
        with open(_list_path()) as f:
            _LISTED.update((name, (origin, package == "package")) for name, origin, package in (line.split("\t") for line in f.read().splitlines()))
    except (OSError, ValueError):
        return

    def read(origin):
        try:
            s, name = os.stat(origin), cache_from_source(origin)
            with open(name, "rb", buffering=0) as f:
                return {"mtime": s.st_mtime, "size": s.st_size}, name, f.readall()
        except OSError:
            return None

    pool = ThreadPoolExecutor(threads)
    _READ.update((name, pool.submit(read, origin)) for name, (origin, _) in _LISTED.items() if name not in sys.modules)
    pool.shutdown(wait=False)
    sys.meta_path.insert(0, _Finder)


def record():
    """Add the modules of this run to the list."""
    if not _on():
        return
    specs = [s for m in list(sys.modules.values()) if isinstance(getattr(s := getattr(m, "__spec__", None), "loader", None), SourceFileLoader)]
    new = {s.name: (s.origin, s.submodule_search_locations is not None) for s in specs if s.name not in _LISTED and os.path.isfile(s.cached or "")}
    if new:
        path = _list_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(f"{path}.{os.getpid()}", "w") as f:
            f.write("\n".join(f"{name}\t{origin}\t{'package' if package else 'module'}" for name, (origin, package) in {**_LISTED, **new}.items()))
        os.replace(f.name, path)
