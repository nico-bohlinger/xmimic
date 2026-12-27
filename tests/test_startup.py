"""The quick start (xmimic/startup.py, xmimic/compact_io.py): JAX_PLATFORMS=cpu python tests/test_startup.py"""

from concurrent.futures import Future
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def store(root):
    """Two clips of two and three frames."""
    d = root / "compact"
    d.mkdir(parents=True)
    arrays = {"root_p": np.arange(15, dtype=np.float32).reshape(5, 3), "rest_fp16": np.arange(365, dtype=np.float16).reshape(5, 73),
              "clip_id": [0, 0, 1, 1, 1], "clip_start": [0, 2], "clip_end": [1, 4], "bin_clip": [0, 1], "bin_start": [0, 2],
              "frame_bin": [0, 0, 1, 1, 1]}  # fmt: skip
    for name, a in arrays.items():
        np.save(d / name, a if isinstance(a, np.ndarray) else np.asarray(a, np.int32))
    (d / "meta.json").write_text(json.dumps(dict(names=["one", "two"], num_frames=5, num_bins=2, num_joints=29, library_sha256="x")))
    return arrays


def test_reads_before_jax(tmp_path):
    """In a fresh process: the reader starts neither JAX nor CUDA, and hands over exactly what the files hold."""
    from xmimic import compact_io
    from xmimic.config import Config

    arrays = store(tmp_path)
    code = f"from xmimic.compact_io import prefetch; from xmimic.config import Config; import sys; r = prefetch(Config(bones_store={str(tmp_path)!r})); r.take(); sys.exit('jax' in sys.modules)"
    assert os.system(f'cd "{REPO_ROOT}" && {sys.executable} -c "{code}"') == 0
    cfg = Config(bones_store=str(tmp_path))
    for changed in (dict(bones_limit=1), dict(bones_clip_list="keep.txt"), dict(bones_store="")):
        assert compact_io.prefetch(replace(cfg, **changed)) is None
    with patch.dict(os.environ, XMIMIC_PREFETCH="0"):
        assert compact_io.prefetch(cfg) is None
    from xmimic.compact_motion import finish_compact

    motion = finish_compact(compact_io.prefetch(cfg))
    for name, a in arrays.items():
        np.testing.assert_array_equal(np.asarray(getattr(motion, name)), a)
    assert motion.names == ("one", "two") and motion.num_frames == 5


def test_short_file_stops_the_run(tmp_path):
    from xmimic import compact_io
    from xmimic.config import Config

    store(tmp_path)
    path = tmp_path / "compact" / "rest_fp16.npy"
    path.write_bytes(path.read_bytes()[:-10])
    try:
        compact_io.prefetch(Config(bones_store=str(tmp_path))).take()
    except EOFError as err:
        assert "truncated" in str(err)
    else:
        raise AssertionError("a truncated store was accepted")


@dataclass
class Cfg:
    seed: int = 0
    width: int = 4
    practice_share: float = 0.4
    practice_next: str = ""
    practice_real_at: str = ""
    practice_real_mode: str = ""
    practice_moment_share: float = 0.0
    practice_posture_share: float = 0.0
    practice_real_all: int = 0
    practice_real_mirrors: int = 0
    practice_even: float = 0.0
    practice_moments: str = ""
    practice_postures: str = ""
    bones_store: str = "/store"
    layout: str = "1GPU"
    gpus: int = 1
    practice_screen_enabled: bool = False


def test_modules_are_read_ahead(tmp_path):
    code = """if 1:
        import sys, time, importlib._bootstrap_external as loader
        opened, get = [], loader.FileLoader.get_data
        sys.addaudithook(lambda event, args: opened.append(str(args[0])) if event == 'open' else None)
        from xmimic import early
        early.modules()
        time.sleep(0.2)  # the threads are done
        ahead = list(opened)
        import wave, xmimic.config
        assert not {'jax', 'numpy'} & set(sys.modules)
        assert loader.FileLoader.get_data is get, 'Python itself stays as it is'
        early.record()
        print(len(early._LISTED), 'wave' in early._LISTED, wave.__cached__ in ahead)"""
    env = {**os.environ, "XDG_CACHE_HOME": str(tmp_path), "XMIMIC_AOT_CACHE": "1"}
    run = lambda: subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True).stdout.split()  # noqa: E731
    assert run() == ["0", "False", "False"], "nothing known yet"
    n, listed, ahead = run()
    assert int(n) > 1 and (listed, ahead) == ("True", "True")
    path = next((tmp_path / "xmimic" / "start").glob("imports_*.txt"))
    path.write_text("gone\t/gone/x.py\tmodule\n" + path.read_text())
    assert run()[1:] == ["True", "True"], "a file that is gone does no harm"


def test_second_start_traces_nothing(tmp_path):
    import jax
    import jax.numpy as jnp

    from xmimic import startup
    from xmimic.aot_cache import AOTSpec

    x = jnp.arange(4.0)
    engine = types.ModuleType("nablaengine.jax_ffi")
    engine._STATE = {"info": {"path": "lib.so"}, "targets": {"step": "dk"}, "consts": np.arange(3.0)}
    package = types.ModuleType("nablaengine")
    package.jax_ffi = engine
    attached = []

    def begin(cfg, library="lib"):
        meta = Future()
        meta.set_result(library)
        start = startup.QuickStart(cfg, types.SimpleNamespace(meta_sha256=meta))
        return start, start.programs()

    with (patch.dict(os.environ, XMIMIC_AOT_CACHE="readwrite", XMIMIC_AOT_CACHE_DIR=str(tmp_path / "aot")),
          patch.dict(sys.modules, {"nablaengine": package, "nablaengine.jax_ffi": engine}),
          patch.object(startup, "attach_engine", attached.append), patch.object(startup, "_engine_stamp", lambda: "1")):
        # On a cold start the message shapes of the four GPUs need the same digest as the index.
        with patch.object(startup, "_source_sha256", return_value="cold") as digest:
            multi, found = begin(Cfg(layout="AWLL", gpus=4))
            assert found is None and multi.source_sha256 == "cold"
            digest.assert_called_once_with()
        start, found = begin(Cfg())
        assert found is None
        names = ("chunk", "warm", "init")
        specs = [AOTSpec(n, jax.jit(lambda x, k=k: x * k + 1), (x,)) for k, n in enumerate(names, 2)]
        calls = []
        xm = types.SimpleNamespace(sim=types.SimpleNamespace(engine=lambda: calls.append("engine")), check=lambda: calls.append("check"))
        first = start.compile(xm, specs)
        assert calls == ["engine", "check"]
        with patch.object(startup, "_source_sha256", lambda: "a comment was added"):  # no index: the other tiers, no second self-test
            other, found = begin(Cfg())
            assert found is None
            other.compile(xm, specs)
        assert calls == ["engine", "check", "engine"] and not attached

        _, found = begin(Cfg(seed=7, practice_share=0.9))  # inputs of the programs, not part of them
        assert len(attached) == 1 and attached[0]["lib"] == "lib.so"
        for name, program in first.items():
            np.testing.assert_array_equal(np.asarray(found[name](x)), np.asarray(program(x)))
        assert begin(Cfg(bones_store="/elsewhere"))[1] is not None
        attached.clear()
        for cfg, library in ((Cfg(width=5), "lib"), (Cfg(practice_next="1,0,1,1"), "lib"), (Cfg(practice_real_at="1"), "lib"), (Cfg(practice_real_all=1), "lib"), (Cfg(practice_even=0.03), "lib"), (Cfg(practice_moments="0:0.3"), "lib"), (Cfg(practice_postures="0:0.1"), "lib"), (Cfg(practice_screen_enabled=True), "lib"), (Cfg(), "other")):
            assert begin(cfg, library)[1] is None
        for different in (Cfg(practice_real_mode="distinct"), Cfg(practice_moment_share=0.1), Cfg(practice_posture_share=0.1)):
            assert begin(different)[1] is None
        assert begin(Cfg(practice_real_all=1))[0].path != begin(Cfg(practice_real_all=1, practice_real_mirrors=1))[0].path, "another program of the pass"
        with patch.dict(os.environ, XMIMIC_LEAN_COLLECT="1", XMIMIC_IMAG_SOA="1"):
            assert begin(Cfg())[1] is None  # other programs
        with patch.object(startup, "_source_sha256", lambda: "edited"):
            assert begin(Cfg())[1] is None
        file = next((tmp_path / "aot" / "exec").glob("warm_*"))
        data = file.read_bytes()
        file.write_bytes(data[: len(data) // 2])
        assert begin(Cfg())[1] is None  # damaged: trace and compile
        file.unlink()
        n = len(attached)
        assert begin(Cfg())[1] is None and len(attached) == n  # missing: the engine is not even loaded


def test_a_program_is_there_before_the_others(tmp_path):
    from xmimic import startup

    slow, index = Future(), tmp_path / "index.pkl"
    index.touch()
    jobs = dict(init=Future(), chunk=slow, warm=Future())
    jobs["init"].set_result(("init", None))
    jobs["warm"].set_result((None, None))  # a damaged file
    start = startup.QuickStart.__new__(startup.QuickStart)
    start.found, start.path = Future(), index
    start.found.set_result(jobs)
    programs = start.loading()
    assert programs["init"] == "init" and not slow.done()
    with patch.object(startup.os, "execve", side_effect=SystemExit) as again:
        try:
            programs["warm"]
        except SystemExit:
            pass
    (_, argv, env), _ = again.call_args
    assert argv[-len(sys.orig_argv):] == [sys.executable, *sys.orig_argv[1:]] and env["XMIMIC_QUICK_START"] == "0" and not index.exists()
    start.found = Future()
    start.found.set_result(None)
    assert start.loading() is None  # no earlier run: trace and compile


def test_options_of_the_training_program(tmp_path):
    """--learner_xla reaches the training programs of one card, however they are compiled, and no other program."""
    import jax
    import jax.numpy as jnp

    from xmimic import single_gpu
    from xmimic.aot_cache import AOTCache, AOTSpec
    from xmimic.config import Config

    class Compiled(Exception):
        """The programs of a run with their options."""

    class Lowered:
        def __init__(self, name):
            self.name = name

        def as_text(self):
            return self.name

        def compile(self, **options):
            return self.name, options

    def seen(specs):
        raise Compiled({s.name: s.compile_kwargs or {} for s in specs})

    state = {"avg": (jnp.ones(2), jnp.ones(2)), "wm": jnp.ones(2)}
    program = lambda name: types.SimpleNamespace(lower=lambda *_: Lowered(name))  # noqa: E731
    xm = types.SimpleNamespace(sim=types.SimpleNamespace(practice=None), motion=types.SimpleNamespace(num_frames=1, num_bins=1), goal_dim=1, critic_in=1, wm_in=1,
                               consts=lambda motion: {}, init=lambda key: ({}, state), make_warmup=lambda n: program("warm"), make_chunk=lambda n, late=False: program("chunk_late" if late else "chunk"))  # fmt: skip

    class Quick:
        possible = staticmethod(lambda cfg, read: True)
        __init__ = lambda self, cfg, read: None  # noqa: E731
        loading = lambda self: None  # noqa: E731
        init_spec = lambda self, xm, key: AOTSpec("init", jax.jit(lambda: state), ())  # noqa: E731
        test_spec = lambda self, xm: AOTSpec("test", None, ())  # noqa: E731
        compile = lambda self, xm, specs: seen(specs)  # noqa: E731

    def options(way, **flags):
        cfg = Config(log_dir=str(tmp_path / "run"), bones_store="/store", **{"physics": "nabla", **flags})
        cache = types.SimpleNamespace(compile_specs=seen) if way == "cache" else None
        with (patch.object(single_gpu, "trainer_class", lambda cfg: lambda *a, **k: xm), patch.object(AOTCache, "from_env", lambda *a, **k: cache),
              patch.object(jax, "eval_shape", lambda fn, *a: (state, None) if isinstance(fn, types.SimpleNamespace) else state),
              patch.object(single_gpu, "compile_all", lambda jobs, **k: (_ for _ in ()).throw(Compiled(dict(j() for j in jobs))))):  # fmt: skip
            try:
                with patch.object(single_gpu, "QuickStart", Quick) if way == "quick" else patch.dict(os.environ, XMIMIC_QUICK_START="0"):
                    single_gpu.run(cfg)
            except Compiled as stop:
                found = stop.args[0]
        others = {k: v for k, v in found.items() if not k.startswith("chunk")}
        assert others and not any(others.values()), others
        assert ("chunk_late" in found) == bool(cfg.horizon_late) and found.get("chunk_late", found["chunk"]) == found["chunk"]
        return found["chunk"]

    concurrent = {"compiler_options": {"xla_gpu_command_buffer_scheduling_mode": "CONCURRENT"}}
    for way in ("quick", "cache", "plain"):
        assert options(way) == options(way, horizon_late="50,64,1024") == concurrent, way
        assert options(way, learner_xla="") == {} == options(way, physics="mjwarp"), way
    jax.jit(jnp.sin).lower(1.0).compile(**concurrent)
    try:
        jax.jit(jnp.cos).lower(1.0).compile(compiler_options={"xla_gpu_command_buffer_scheduling_mode": "NO_SUCH_MODE"})
    except Exception:  # noqa: BLE001  (its type depends on the version)
        return
    raise AssertionError("XLA did not read the option")


def test_restart_before_the_card_is_asked(tmp_path):
    """The description of the card for XLA needs LD_PRELOAD, so the process starts again. Nothing slow may come before."""
    import train

    order = []
    with (patch.dict(os.environ, XMIMIC_XLA_DESC="bw", XMIMIC_AOT_CACHE="0"),
          patch.object(train, "xla_description", lambda: order.append("restart")),
          patch.object(train, "_gpu_info", lambda: order.append("card") or ((9, 0), 80000, "H100"))):
        train.runtime_defaults()
        os.environ["XMIMIC_XLA_DESC"] = "auto"  # the card decides: ask it first
        train.runtime_defaults()
    assert order == ["restart", "card", "card", "restart"], order


def test_failed_self_test_stops_the_run(tmp_path):
    import jax
    import jax.numpy as jnp

    from xmimic.aot_cache import AOTCache, AOTSpec

    def beside():
        raise AssertionError("mirror maps")

    try:
        AOTCache(tmp_path, cfg=Cfg()).compile_specs([AOTSpec("a", jax.jit(jnp.sin), (jnp.ones(3),))], beside=beside)
    except AssertionError as err:
        assert str(err) == "mirror maps"
    else:
        raise AssertionError("the run went on")


if __name__ == "__main__":
    for test in (test_reads_before_jax, test_short_file_stops_the_run, test_modules_are_read_ahead, test_second_start_traces_nothing,
                 test_a_program_is_there_before_the_others, test_options_of_the_training_program, test_restart_before_the_card_is_asked, test_failed_self_test_stops_the_run):
        with tempfile.TemporaryDirectory() as folder:
            test(Path(folder))
        print(f"PASS {test.__name__}", flush=True)
