"""A start without tracing: the finished programs of an earlier run with the same code, options, robot, clips and card.

The first run traces and compiles the programs (the initial state, the warm-up, the training chunk, the screen), stores them in the AOT
cache and writes an index of them (<AOT cache>/start). A later run finds the index before any training state exists and loads the
programs in threads, while the main thread builds the trainer and the motion library travels to the card. Its name is a hash of
everything the programs depend on, so any change means another name; then, as with a damaged file, the run traces and compiles as
before. Only compiled programs and constants of the robot are stored, nothing that a run has learned.
XMIMIC_QUICK_START=0 switches it off.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import concurrent.futures
import ctypes
from functools import partial
import hashlib
import importlib.metadata
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import ahead, compact_motion, contact_count, ffi_kernels  # noqa: F401  (compact_motion: a thread reads its classes from the index)
from .aot_cache import _REPO_ROOT, AOTCache, AOTSpec, _atomic_write_pickle, _canonical_json, program_bytes, runtime_source_files
from . import nets
from .runtime import make_unflat, test_inputs


def _source_sha256():
    """Of the bytes of the source: quicker than the syntax trees of the other tiers. A changed comment only costs a trace."""
    digest, names = hashlib.sha256(), runtime_source_files()
    with ThreadPoolExecutor(16) as pool:  # a network file system answers one file after the other in 0.6 s
        for name, code in zip(names, pool.map(lambda n: (_REPO_ROOT / n).read_bytes(), names)):
            digest.update(name.encode() + b"\0" + code + b"\0")
    return digest.hexdigest()


def _engine_stamp():
    """Version, file sizes and times of the installed NablaEngine (its source generates the physics library)."""
    dist = importlib.metadata.distribution("nablaengine")
    files = [f for f in dist.files or () if f.suffix in (".py", ".h", ".cu", ".cuh", ".inl")]
    stats = [(str(f), s.st_size, s.st_mtime_ns) for f in files for s in [os.stat(dist.locate_file(f))]]
    return dist.version, hashlib.sha256(_canonical_json(stats)).hexdigest()


def attach_engine(engine):
    """Load NablaEngine's library and register its step with XLA, as nablaengine.jax_ffi.init does after building the model."""
    lib, consts = ctypes.cdll.LoadLibrary(engine["lib"]), engine["consts"]
    lib.dk_set_constants.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
    if lib.dk_set_constants(consts.ctypes.data, len(consts)):
        raise RuntimeError("dk_set_constants failed")
    jax.ffi.register_ffi_target(engine["target"], jax.ffi.pycapsule(lib.DkStep), platform="CUDA")
    jax.ffi.register_ffi_target(engine["limits"]["counters"], jax.ffi.pycapsule(lib.DkDiag), platform="CUDA")
    contact_count.LIBRARY.update(engine["limits"])


class Loading:
    """The programs of an earlier run while threads load them. Taking one waits for this one only."""

    def __init__(self, jobs, index):
        self.jobs, self.index = jobs, index

    def __getitem__(self, name):
        program = self.jobs[name].result()[0]
        if program is None:  # a damaged file, seen after the run began: once more from the start, and compile
            print(f"[start] {name} cannot be loaded, starting again without the stored programs", flush=True)
            try:
                self.index.unlink(missing_ok=True)  # the run after this one stores new ones
            except OSError:  # a cache that is only read
                pass
            ahead.again({**os.environ, "XMIMIC_QUICK_START": "0"})
        return program


def _load_tier(name: str) -> int:
    if name in ("init", "warm", "chunk", "actor0", "actor1", "wm", "grads1", "grads2", "apply", "crit1", "crit2"):
        return 0
    if name in ("test", "test_act", "screen_book") or name.startswith("screen_short"):
        return 1
    return 2


class QuickStart:
    @staticmethod
    def possible(cfg, read):
        """The recipe whose whole initial state is one traceable function: practice starts and NablaEngine on the packed store."""
        env = os.environ.get
        return (read is not None and cfg.layout in ("1GPU", "AWLL") and cfg.physics == "nabla" and cfg.bones_curriculum in (0, 2) and cfg.eprobe_share <= 0
                and env("XMIMIC_LEAN_SIM") == "1" and env("XMIMIC_QUICK_START", "1") != "0"
                and env("XMIMIC_AOT_CACHE", "0") in ("1", "readwrite", "readonly"))  # fmt: skip

    def __init__(self, cfg, read):
        """``read``: the running read of the packed store (compact_io.CompactRead). The search starts now, in a thread."""
        self.cfg, self.read = cfg, read
        self.source_sha256 = None
        self.stored, self.pool = {}, ThreadPoolExecutor(20)
        load_w = max(1, int(os.environ.get("XMIMIC_AOT_LOAD_WORKERS", "12")))
        self._core_pool = ThreadPoolExecutor(load_w)
        self._bg_pool = ThreadPoolExecutor(4)
        self.t0 = time.perf_counter()
        self.found = self.pool.submit(self._load_or_restart)
        self.all = self.pool.submit(self._wait)

    def _load_or_restart(self):
        """If programs are loading ahead (ahead.py), then because this launch matches an earlier one in everything. If it does not after all, once more without."""
        jobs = self._load()
        if ahead.PLAN and (jobs is None or self.path.name != ahead.PLAN["index"]):
            ahead.restart("This launch doesn't match its plan")
        return jobs

    def _load(self):
        """{name: running load} for the programs in the index, or None."""
        engine = self.pool.submit(_engine_stamp)
        self.source_sha256 = _source_sha256()
        cache = AOTCache.from_env(cfg=self.cfg, source_sha256=self.source_sha256)
        devices = jax.local_devices()
        for name in ("bones_store", "bones_clip_list"):  # what is in the store counts, not where it is
            cache.struct_cfg.pop(name, None)
        same = {**cache._metadata(AOTSpec("start", None, ()), devices[: self.cfg.gpus]), "library": self.read.meta_sha256.result(),
                "engine": engine.result(), "phase": bool(self.cfg.practice_next), "real": "shared" if self.cfg.practice_real_mirrors else "all" if self.cfg.practice_real_all else (f"mode:{self.cfg.practice_real_mode}" if self.cfg.practice_real_mode else bool(self.cfg.practice_real_at)), "even": self.cfg.practice_even > 0, "moments": bool(self.cfg.practice_moments or self.cfg.practice_moment_share > 0), "postures": bool(self.cfg.practice_postures or self.cfg.practice_posture_share > 0),
                "DK": {k: v for k, v in sorted(os.environ.items()) if k.startswith("DK_")},
                "screen": self.cfg.practice_screen_enabled and [os.environ.get(f"XMIMIC_SCREEN_{k}") for k in ("WIDTH", "DEVS")],
                "test_act_aot": os.environ.get("XMIMIC_TEST_ACT_AOT", "0") == "1"}  # fmt: skip
        self.path = cache.directory / "start" / f"{hashlib.sha256(_canonical_json(same)).hexdigest()[:24]}.pkl"
        if not self.path.is_file():
            return None
        try:
            with self.path.open("rb") as f:
                index = pickle.load(f)
            if not all((cache.directory / "exec" / p["file"]).is_file() for p in index["programs"].values()):
                return None
            attach_engine(index["engine"])
            items = list(index["programs"].items())
            tier01 = [(n, p) for n, p in items if _load_tier(n) < 2]
            tier2 = [(n, p) for n, p in items if _load_tier(n) == 2]
            jobs = {n: self._core_pool.submit(cache._load_file, cache.directory / "exec" / p["file"], [devices[p["device"]]], p["arg_abi"], p["key"]) for n, p in tier01}
            core_futs = list(jobs.values())
            for n, p in tier2:
                def _load_def(p=p, core_futs=core_futs):
                    if core_futs:
                        concurrent.futures.wait(core_futs)
                    return cache._load_file(cache.directory / "exec" / p["file"], [devices[p["device"]]], p["arg_abi"], p["key"])
                jobs[n] = self._bg_pool.submit(_load_def)
            return jobs
        except Exception as err:  # noqa: BLE001  (a damaged or moved file: trace and compile)
            print(f"[start] rejected {self.path.name}: {err!r}"[:300], flush=True)
            return None

    def _wait(self):
        jobs = self.found.result()
        found = jobs and {n: job.result()[0] for n, job in jobs.items()}
        if not found or any(p is None for p in found.values()):
            if ahead.PLAN:
                ahead.restart("A stored program cannot be loaded")
            return None
        print(f"[start] {', '.join(found)} loaded in {time.perf_counter() - self.t0:.2f} s, nothing traced", flush=True)
        return found

    def programs(self):
        """{name: program} of an earlier run, or None. Waits for the loading threads."""
        return self.all.result()

    def loading(self):
        """The same without waiting: a program can be used as soon as it is there itself."""
        jobs = self.found.result()
        return jobs and Loading(jobs, self.path)

    def plan(self):
        """After the run: what the next launch can load before JAX is imported (ahead.py)."""
        if ahead.PATH is None or ahead.PLAN is not None or os.environ.get("XMIMIC_AOT_CACHE") not in ("1", "readwrite") or not self.path.is_file() or not ahead.unchanged():
            return
        with self.path.open("rb") as f:
            index = pickle.load(f)
        folder = self.path.parent.parent / "exec"
        engine = index["engine"]
        priority = ("chunk", "init", "warm", "actor1", "actor2", "actor3", "actor4", "wm", "grads1", "apply", "crit1", "crit2", "test", "test_act")
        order = tuple(n for n in priority if n in index["programs"])
        order += tuple(n for n in index["programs"] if n not in order)
        handlers = [*ffi_kernels.HANDLERS, (engine["lib"], "DkStep", engine["target"], 0), (engine["lib"], "DkDiag", engine["limits"]["counters"], 0)]
        programs, seen_files = [], set()
        for n in order:
            p = index["programs"][n]
            if p["file"] in seen_files:
                continue
            with (folder / p["file"]).open("rb") as pf:
                saved_ids = tuple(pickle.load(pf).get("execution_device_ids", ()))
            if saved_ids and saved_ids != (p["device"],):
                continue
            seen_files.add(p["file"])
            programs.append({"name": n, "file": p["file"], "device": p["device"]})
        ahead.write({"index": self.path.name, "programs": programs, "devices": sorted({p["device"] for p in index["programs"].values()}), "handlers": handlers, "engine": {"lib": engine["lib"], "consts": engine["consts"].tobytes()}},
                    {p["file"]: partial(program_bytes, folder / p["file"]) for p in programs})  # fmt: skip

    def init_spec(self, xm, key):
        """The program of the initial state. The settings of the practice rule go in as data."""
        return AOTSpec("init", jax.jit(lambda motion, key, settings: xm.fresh(motion, key, settings)[1]), (xm.motion, key, xm.sim.practice and xm.sim.practice.inputs()))

    def test_spec(self, xm):
        """The program of the inputs of the checkpoint's test vector."""
        make, args = test_inputs(xm, self.cfg)
        return AOTSpec("test", jax.jit(make), args)

    def test_act_spec(self, xm, avg_template, dev):
        """Opt-in AOT program for checkpoint test actions on ``dev`` (avoids lazy CPU JIT at iteration 50)."""
        make, args = test_inputs(xm, self.cfg)
        oh_s, g_s = jax.eval_shape(make, *args)
        unflat = make_unflat(avg_template)
        n_flat = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(avg_template))
        sh = jax.sharding.SingleDeviceSharding(dev)
        flat_sds = jax.ShapeDtypeStruct((n_flat,), jnp.float32, sharding=sh)
        oh_sds = jax.ShapeDtypeStruct(oh_s.shape, oh_s.dtype, sharding=sh)
        g_sds = jax.ShapeDtypeStruct(g_s.shape, g_s.dtype, sharding=sh)
        return AOTSpec("test_act", jax.jit(lambda flat, oh, g: nets.pi_apply(*unflat(flat), oh, g, xm.ref)), (flat_sds, oh_sds, g_sds), target_devices=[dev])

    def state(self, xm, key):
        """(consts, carry) of xm.init, from the program of an earlier run or compiled now, before all others."""
        init = self.init_spec(xm, key)
        carry = ((self.loading() if self.cfg.layout == "AWLL" else self.programs()) or self.compile(xm, [init], last=False))["init"](*init.args)
        xm.set_masks(carry["pi"], carry["wm"], carry["critic"])
        return xm.consts(xm.motion), carry

    def compile(self, xm, specs, last=True):
        """Trace and compile the programs (or take them from the other tiers of the cache). With the ``last`` ones: the self-test,
        beside the compiler, and the index for the next run."""
        from nablaengine import jax_ffi

        cache = AOTCache.from_env(xm, self.cfg)
        xm.sim.engine()  # registered before a program that calls it is loaded or compiled

        self_test = os.environ.get("XMIMIC_SYM_CHECK", "1") != "0"

        def check():  # the self-test of the mirror maps, once per set of programs, while the compiler runs
            self.stored |= cache.stored
            programs = sorted((n, p["program"]) for n, p in self.stored.items())
            passed = cache.directory / "checks" / f"programs_{hashlib.sha256(repr(programs).encode()).hexdigest()[:24]}.ok"
            if last and self_test and not passed.exists():
                xm.check()
                if cache.mode == "readwrite":
                    passed.parent.mkdir(parents=True, exist_ok=True)
                    passed.touch()

        programs = dict(zip([s.name for s in specs], cache.compile_specs(specs, beside=check)))
        if last and self_test and cache.mode == "readwrite" and all((cache.directory / "exec" / p["file"]).is_file() for p in self.stored.values()) and ahead.unchanged():
            state = jax_ffi._STATE
            engine = {"lib": state["info"]["path"], "target": state["targets"]["step"], "consts": np.ascontiguousarray(state["consts"], np.float32),
                      "limits": dict(contact_count.LIBRARY)}
            _atomic_write_pickle(self.path, {"programs": self.stored, "engine": engine})
        return programs
