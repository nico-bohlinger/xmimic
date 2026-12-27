"""The programs of an earlier launch go to XLA while Python still imports JAX.

XLA needs 1 to 3 s on one core to build a stored program again, and the first iteration waits for the largest one. Building it needs a
client on the card and our kernels' names, not JAX and not the trainer. So a thread makes the client with jaxlib alone, the way JAX does it
(give_to_jax() hands it over), registers the names and hands over the programs that the last launch used.

All of this happens only if this launch matches that one. The code, the options, the settings, the packages, NablaEngine, the robot and the kind of
card are in the name of a plan (<AOT cache>/start/<name>.plan), which a run writes at its end; the programs lie beside it as XLA wrote them. No plan with
this name, or one of its files missing: no thread, and the launch goes on as without this module. startup.py then looks once more, with the clips and all
values of the configuration. If that differs, something fails or it takes longer than LIMIT seconds, Python says so and starts again without the thread.
XMIMIC_AHEAD=0 switches it off. Importing this module loads neither JAX nor NumPy."""

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import faulthandler
from functools import partial
from glob import escape, glob
import hashlib
import os
import pickle
import sys
import threading
import time

FREE = ("--seed", "--log_dir", "--iterations", "--max_minutes", "--ckpt_every")  # options that no program depends on
SETTINGS = ("XM_", "XMIMIC_", "XMK_", "XLA_", "JAX_", "DK_", "LD_PRELOAD")  # environment variables that count
LIMIT = 60  # seconds for the client and all programs, which take 2 to 5
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages")
FOLDER = os.getcwd()  # where this launch began
PATH = None  # of the plan that belongs to this launch, whether it exists or not
PLAN = None  # the plan, if this launch matches
CLIENT = Future()  # for JAX
LOADED, TIMES = {}, []
_contents, _changed, _env, _restarting = None, False, None, threading.Lock()


def on():
    env = os.environ.get
    return (env("XMIMIC_AHEAD", "1") != "0" and env("XMIMIC_QUICK_START", "1") != "0" and env("XMIMIC_AOT_CACHE", "0") in ("1", "readwrite", "readonly")
            and env("JAX_PLATFORMS", "cuda")[:3] != "cpu")  # fmt: skip


def _digest(path):
    try:
        with open(path, "rb", buffering=0) as f:
            return hashlib.sha256(f.readall()).hexdigest()
    except OSError:
        return "missing"


def look():
    """Begin to read what the stored programs depend on, by content (a node may see the old time of a file that was changed elsewhere), in threads."""
    global _contents
    if os.environ.get("XMIMIC_AOT_CACHE", "0") not in ("", "0", "off", "false"):
        _contents = _read_all()


def unchanged():
    """Is the code still the one that look() read? Python imports some modules and reads the kernel texts seconds later, so what a run builds after a
    change must not be stored for the code of the beginning, nor for the new one."""
    global _changed
    if _contents and not _changed:
        (files, _, before), (now, _, after) = _contents, _read_all()
        _changed = files != now or any(a.result() != b.result() for a, b in zip(before, after))
        if _changed:
            print("[start] the code was changed after this launch began: nothing is stored for the next one", flush=True)
    return not _changed


def _read_all():
    """(files, packages, running checksums of the files)"""
    root = escape(ROOT)
    code = [f"{ROOT}/train.py", *glob(f"{root}/xmimic/**/*.py", recursive=True), *glob(f"{root}/native/*.cuh"), *glob(f"{root}/native/bin/*.so"), os.environ.get("XMIMIC_FFI_LIB", "")]
    code += [f for f in glob(f"{root}/assets/g1/*") if f.endswith((".xml", ".json", ".npz"))]
    engine = [f for f in glob(f"{escape(SITE)}/nablaengine/**/*", recursive=True) if f.endswith((".py", ".h", ".cu", ".cuh", ".inl"))]
    files, packages, pool = sorted(code) + sorted(engine), sorted(n for n in os.listdir(SITE) if n.endswith(".dist-info")), ThreadPoolExecutor(32)
    digests = [pool.submit(_digest, f) for f in files]
    pool.shutdown(wait=False)
    return files, packages, digests


def _name(argv, card):
    files, packages, digests = _contents
    options = [a for i, a in enumerate(argv) if a.split("=")[0] not in FREE and (i == 0 or argv[i - 1] not in FREE)]
    settings = [f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith(SETTINGS) and not k.endswith("_CACHE_DIR")]  # where a cache lies doesn't matter
    settings = [" ".join(word for word in s.split() if "_cache_dir=" not in word) for s in settings]
    parts = [sys.version, ROOT, repr(card), *options, *settings, *packages, *files, *[d.result() for d in digests]]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:24]


def find(argv, card):
    """Does this launch match an earlier one? To ask once, after look(), with all settings of XLA in the environment and before JAX is imported: the code
    may change while a run trains, and the plan it writes must belong to the code it began with. ``card``: its kind."""
    global PATH, PLAN, _env
    normal, _env = os.environ.pop("_XMIMIC_NORMAL_START", None), dict(os.environ)
    if _contents is None or not on() or card == "unknown" or not os.path.isfile(f"{SITE}/nablaengine/__init__.py"):
        return False  # two kinds of card could share a plan, or an engine installed from another folder could change unseen
    cache = os.environ["XMIMIC_AOT_CACHE_DIR"]
    PATH = os.path.join(cache, "start", f"{_name(argv, card)}.plan")
    if normal or not os.path.isfile(PATH):
        return False
    try:
        with open(PATH, "rb") as f:
            plan = pickle.load(f)
        if wrong := [file for file, size in plan["files"].items() if os.path.getsize(os.path.join(cache, file)) != size]:
            raise ValueError(f"{wrong[0]} has another size")
        PLAN = plan
    except Exception as err:  # noqa: BLE001  (damaged or incomplete)
        print(f"[start] nothing loaded ahead: {err!r}"[:300], flush=True)
    return PLAN is not None


def again(env):
    """Start Python again with these settings, in the folder where it began: the main thread changes it for a moment while it reads the robot (model.py)."""
    os.execve("/bin/sh", ["sh", "-c", 'cd "$0" && exec "$@"', FOLDER, sys.executable, *sys.orig_argv[1:]], env)


def restart(why):
    """Start Python again without the thread. That run writes the plan and its files again. Any thread may call this."""
    _restarting.acquire()  # and never released: one is enough
    print(f"[start] {why}"[:300] + ". Starting again without loading ahead.", flush=True)
    again({**_env, "_XMIMIC_NORMAL_START": "1"})


def or_restart(do):
    """The function, but an error in it starts Python again."""

    def run(*args):
        try:
            return do(*args)
        except Exception as err:  # noqa: BLE001
            restart(repr(err))

    return run


def start():
    """After find() has said yes. Only the main thread imports: NumPy and parts of jaxlib can break when two threads do it at once."""
    from jaxlib import xla_client  # noqa: F401  (with NumPy; the thread uses both)

    clock, functions = threading.Timer(LIMIT, restart, [f"Loading ahead takes longer than {LIMIT} s"]), Future()
    clock.daemon = True
    clock.start()
    faulthandler.dump_traceback_later(2 * LIMIT, exit=True)  # if even that is not possible: stop, and say where each thread is
    LOADED.update({p["file"]: (Future(), Future()) for p in PLAN["programs"]})
    threading.Thread(target=or_restart(_run), args=(functions, clock), daemon=True).start()
    functions.set_result(or_restart(_jax_functions)(xla_client))  # while the thread makes the client, which takes longer


def _register(api, handlers):
    """register_handler of the plugin's FFI extension (see ffi_kernels._register_cmd_buffer). handlers: (library, symbol, name, traits)."""

    class Base(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("type", ctypes.c_int), ("next", ctypes.c_void_p)]

    class Args(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("target_name", ctypes.c_char_p), ("target_name_size", ctypes.c_size_t), ("handler", ctypes.c_void_p),
                    ("platform_name", ctypes.c_char_p), ("platform_name_size", ctypes.c_size_t), ("traits", ctypes.c_uint32)]  # fmt: skip

    ext = ctypes.cast(api + 8, ctypes.POINTER(ctypes.c_void_p))[0]
    while ext and Base.from_address(ext).type != 5:
        ext = Base.from_address(ext).next
    if not ext:
        raise RuntimeError("no FFI extension")
    call = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(Args))(ctypes.cast(ext + ctypes.sizeof(Base) + 16, ctypes.POINTER(ctypes.c_void_p))[0])
    for library, symbol, name, traits in handlers:
        at, nm, pf = ctypes.cast(getattr(ctypes.CDLL(library), symbol), ctypes.c_void_p).value, name.encode(), b"CUDA"
        if call(ctypes.byref(Args(ctypes.sizeof(Args), nm, len(nm), at, pf, len(pf), traits))):
            raise RuntimeError(f"{name} not registered")


NVIDIA = ("cuda_runtime/lib/libcudart.so.12", "cuda_nvrtc/lib/libnvrtc.so.12", "cublas/lib/libcublas.so.12", "cublas/lib/libcublasLt.so.12", "nccl/lib/libnccl.so.2",
          "cuda_cupti/lib/libcupti.so.12", "cusparse/lib/libcusparse.so.12", "cusolver/lib/libcusolver.so.11", "cufft/lib/libcufft.so.11", "nvshmem/lib/libnvshmem_host.so.3",
          "cudnn/lib/libcudnn.so.9")  # fmt: skip


def _jax_functions(xla_client):
    """What JAX tells XLA about its own functions when it is first used, with the same calls, so that nothing is new to XLA then. XLA keeps the names in a table
    without a lock: a program that a thread loads while JAX adds one may miss a kernel. jaxlib keeps them until there is a client.
    On the main thread like every import here: two threads that import parts of jaxlib at once can find half a module."""
    from jax_cuda12_plugin import cuda_plugin_extension as plugin
    from jaxlib import gpu_linalg, gpu_prng, gpu_rnn, gpu_solver, gpu_sparse, gpu_triton  # noqa: F401  (gpu_rnn and gpu_triton do it when they are imported)

    ours = [(name, function, 1) for name, function in plugin.ffi_registrations().items()]
    for name, function, api_version in ours + [f for module in (gpu_linalg, gpu_prng, gpu_solver, gpu_sparse) for f in module.registrations()["CUDA"]]:
        xla_client.register_custom_call_target(name, function, platform="CUDA", api_version=api_version)
    return plugin.register_custom_call_target


def _client(functions):
    """(client, address of the plugin's PJRT_Api), as jax_plugins.xla_cuda12.initialize and jax._src.xla_bridge make it. jaxlib knows the plugin under
    a name of ours, so that JAX can load it under its own later, as always."""
    from jaxlib import xla_client

    site = os.path.dirname(os.path.dirname(xla_client.__file__))
    path = os.path.join(site, "jax_plugins", "xla_cuda12", "xla_cuda_plugin.so")
    for name in NVIDIA:  # XLA finds them by name once they are loaded
        try:
            ctypes.CDLL(os.path.join(site, "nvidia", name))
        except OSError:
            pass
    api = xla_client.load_pjrt_plugin_dynamically("xmimic", path)
    xla_client.initialize_pjrt_plugin("xmimic")
    client = xla_client.make_c_api_client("xmimic", {**xla_client.generate_pjrt_gpu_plugin_options(), "enable_mock_nccl": False}, None)  # JAX's own options
    CLIENT.set_result(client)
    xla_client.register_custom_call_handler("CUDA", partial(functions.result(), api))
    so = ctypes.CDLL(path)
    so.GetPjrtApi.restype = ctypes.c_void_p
    return client, so.GetPjrtApi()


def give_to_jax():
    """JAX takes the thread's client as its own. To call after JAX is imported and before it is used."""
    if PLAN:
        from jax._src import xla_bridge
        from jax.extend.backend import register_backend_factory

        xla_bridge.register_plugin_callbacks(lambda c_api: register_backend_factory("cuda", CLIENT.result, priority=500, fail_quietly=False, c_api=c_api))


def _run(functions, clock):
    from jaxlib import xla_client

    TIMES.append(("jaxlib", time.time()))
    pool, folder, places = ThreadPoolExecutor(16), os.path.dirname(PATH), dict(LOADED)
    for file, (data, _) in places.items():
        pool.submit(or_restart(lambda file, data: data.set_result(_read(os.path.join(folder, file + ".xla")))), file, data)
    client, api = _client(functions)
    TIMES.append(("client", time.time()))
    lib, consts = ctypes.CDLL(PLAN["engine"]["lib"]), PLAN["engine"]["consts"]
    lib.dk_set_constants.argtypes = [ctypes.c_char_p, ctypes.c_longlong]
    if lib.dk_set_constants(consts, len(consts) // 4):
        raise RuntimeError("dk_set_constants failed")
    _register(api, PLAN["handlers"])
    TIMES.append(("names", time.time()))
    cards = client.local_devices()

    def load(p):
        data, place = places[p["file"]]
        place.set_result(client.deserialize_executable(data.result(), executable_devices=xla_client.DeviceList((cards[p["device"]],))))
        TIMES.append((p["name"], time.time()))

    # Other visible cards may be busy with independent runs; reserve only the first used card
    # (multi-card _reserve_card hits a PjRtBuffer cuda:0 vs cuda:i sharding mismatch).
    used = sorted(PLAN.get("devices") or {p["device"] for p in PLAN["programs"]})
    jobs = [pool.submit(or_restart(load), p) for p in PLAN["programs"]]
    or_restart(_reserve_card)(xla_client, client, cards[used[0]])
    TIMES.append(("memory reserved", time.time()))
    for job in jobs:
        job.result()
    clock.cancel()  # everything is there: no limit any more
    faulthandler.cancel_dump_traceback_later()


def _reserve_card(xla_client, client, card):
    """JAX reserves the card's memory for its first array, .25 s. A program that returns one number does it now. (An array from the host would not
    do: jaxlib settles at the first one which types it takes, and those of JAX are not there yet.)"""
    options = xla_client.CompileOptions()
    options.num_replicas = options.num_partitions = 1
    text = b"module @reserve { func.func public @main() -> tensor<f32> { %0 = stablehlo.constant dense<0.0> : tensor<f32>  return %0 : tensor<f32> } }"
    client.compile_and_load(text, xla_client.DeviceList((card,)), options).execute_sharded([])


def _read(path):
    with open(path, "rb", buffering=0) as f:
        return f.readall()


def take(file, program):
    """The program that was loaded ahead under this file name. It must be the one with these bytes."""
    data, place = LOADED.pop(file)
    if data.result() != program:
        if os.environ.get("XMIMIC_AOT_CACHE") in ("1", "readwrite"):
            os.unlink(os.path.join(os.path.dirname(PATH), file + ".xla"))  # the end of the next run writes it again
        restart(f"{file}.xla is damaged")
    return place.result()


def write(plan, programs):
    """For the next launch. ``programs``: {file of the plan: bytes as XLA wrote them}."""
    folder = os.path.dirname(PATH)
    for p in plan["programs"]:
        if not os.path.exists(raw := os.path.join(folder, p["file"] + ".xla")):
            _write(raw, programs[p["file"]]())
    files = [plan["engine"]["lib"], f"start/{plan['index']}", *[f"start/{p['file']}.xla" for p in plan["programs"]], *[f"exec/{p['file']}" for p in plan["programs"]]]
    _write(PATH, pickle.dumps({**plan, "files": {f: os.path.getsize(os.path.join(folder, "..", f)) for f in files}}))


def _write(path, data):
    with open(f"{path}.{os.getpid()}", "wb") as f:
        f.write(data)
    os.replace(f.name, path)
