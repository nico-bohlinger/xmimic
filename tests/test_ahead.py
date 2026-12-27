"""ahead.py: programs load ahead only if everything matches an earlier launch, every failure starts Python again without the thread, only the main thread
imports, and JAX has nothing to add to XLA later. Needs no card."""
import ctypes, os, pickle, shutil, subprocess, sys, tempfile, threading, time, types, unittest
from concurrent.futures import Future
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xmimic import ahead  # noqa: E402

NAMES = [f"p{i}.aot" for i in range(20)]  # more than the pool has threads


class Match(unittest.TestCase):
    """A copy of the code with a plan. Then one thing changes."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root, self.cache = Path(folder.name, "code [1]"), Path(folder.name, "cache")
        shutil.copytree(ROOT / "xmimic", self.root / "xmimic", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "train.py", self.root)
        for file in ("native/bin/libxmk.so", "native/bin/libxmf.so", "native/body.cuh", "assets/g1/scene.xml", "assets/g1/gap_nets.npz"):
            (self.root / file).parent.mkdir(parents=True, exist_ok=True)
            (self.root / file).write_bytes(b"content")
        (self.cache / "start").mkdir(parents=True)
        (self.cache / "start/p.xla").write_bytes(b"program")
        env = {"XMIMIC_AOT_CACHE": "1", "XMIMIC_AOT_CACHE_DIR": str(self.cache), "XLA_FLAGS": "--a=1", "XMIMIC_LEAN_SIM": "1", "JAX_PLATFORMS": "cuda"}
        for change in (mock.patch.dict(os.environ, env), mock.patch.multiple(ahead, ROOT=str(self.root), PATH=None, PLAN=None, _env=None, _contents=None, _changed=False)):
            change.start()
            self.addCleanup(change.stop)
        self.assertFalse(self.find())
        self.plan = Path(ahead.PATH)
        self.plan.write_bytes(pickle.dumps({"files": {"start/p.xla": 7}}))
        self.assertTrue(self.find())

    def find(self, *more, card="h100"):
        ahead.PLAN = ahead._contents = None
        ahead.look()
        return ahead.find(["--num_envs", "8192", "--seed", "1", "--log_dir", "x", *more], card)

    def test_free_options(self):
        self.assertTrue(self.find("--seed", "2", "--iterations=3"))

    def test_code(self):
        files = [*self.root.glob("xmimic/*.py"), self.root / "train.py", *self.root.glob("native/**/*.*"), *self.root.glob("assets/g1/*")]
        self.assertGreater(len(files), 40)
        for file in files:
            old, times = file.read_bytes(), (file.stat().st_atime_ns, file.stat().st_mtime_ns)
            file.write_bytes(old[:-1] + b"#")  # the same size and the same time
            os.utime(file, ns=times)
            self.assertFalse(self.find(), file)
            file.write_bytes(old)
            self.assertTrue(self.find(), file)
        (self.root / "xmimic/new.py").write_text("")
        self.assertFalse(self.find())

    def test_options_settings_card(self):
        self.assertFalse(self.find("--num_envs", "4096"))
        self.assertFalse(self.find(card="a100"))
        ahead.PATH = None
        self.assertFalse(self.find(card="unknown") or ahead.PATH)  # and no plan is written
        for name, value in (("XMIMIC_LEAN_SIM", "0"), ("XMK_NEW", "1"), ("XM_NEW", "1"), ("XLA_FLAGS", "--a=2"), ("DK_NEW", "1"), ("JAX_ENABLE_X64", "1"), ("LD_PRELOAD", ""), ("XMIMIC_FFI_LIB", "/other.so")):
            with mock.patch.dict(os.environ, {name: value}):
                self.assertFalse(self.find(), name)
        self.assertTrue(self.find())

    def test_moved_cache(self):
        moved = shutil.copytree(self.cache, self.root / "cache")
        with mock.patch.dict(os.environ, {"XMIMIC_AOT_CACHE_DIR": str(moved), "JAX_COMPILATION_CACHE_DIR": "/new", "XLA_FLAGS": "--a=1 --xla_gpu_per_fusion_autotune_cache_dir=/new"}):
            self.assertTrue(self.find())

    def test_packages_and_engine(self):
        listdir, digest = os.listdir, ahead._digest
        with mock.patch.object(os, "listdir", lambda path: [n.replace("jaxlib-", "jaxlib-9") for n in listdir(path)]):
            self.assertFalse(self.find())
        with mock.patch.object(ahead, "_digest", lambda path: digest(path) + ("+" if path.endswith("nablaengine/__init__.py") else "")):
            self.assertFalse(self.find())
        with mock.patch.object(sys, "version", "other"):
            self.assertFalse(self.find())

    def test_engine_somewhere_else(self):
        ahead.PATH = None
        with mock.patch.object(ahead, "SITE", str(self.root)):
            self.assertFalse(self.find())
        self.assertIsNone(ahead.PATH)

    def test_damaged_or_missing(self):
        for file in (self.plan, self.cache / "start/p.xla"):
            old = file.read_bytes()
            for damage in (lambda: file.write_bytes(old[:-3]), file.unlink):
                damage()
                self.assertFalse(self.find(), file)
                file.write_bytes(old)
                self.assertTrue(self.find(), file)

    def test_changed_during_the_run(self):
        path = ahead.PATH
        self.assertTrue(ahead.unchanged())
        (self.root / "xmimic/fast.py").write_text("new")
        self.assertFalse(ahead.unchanged())  # so it stores nothing
        self.assertFalse(self.find())
        self.assertNotEqual(ahead.PATH, path)

    def test_after_a_restart(self):
        with mock.patch.object(os, "execve") as execve:
            os.environ["XMIMIC_LATER"] = "1"  # set by the trainer after find()
            with mock.patch.object(ahead, "_restarting", threading.Lock()):
                ahead.restart("test")
        env, path = execve.call_args.args[2], ahead.PATH
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(self.find())  # without the thread, although there is a plan
            self.assertEqual(ahead.PATH, path)  # which this launch writes again
            self.assertNotIn("_XMIMIC_NORMAL_START", os.environ)
            self.assertTrue(self.find())


class Again(unittest.TestCase):
    def test_folder_and_options(self):
        """Python starts again where it began, although a thread asks for it while the main thread is in another folder."""
        code = """import os, sys, threading, time
from xmimic import ahead
if 'SECOND' in os.environ: print(os.getcwd(), sys.argv[1:], flush=True); sys.exit(3)
os.chdir('/')
threading.Thread(target=ahead.again, args=({**os.environ, 'SECOND': '1'},)).start()
time.sleep(10)"""
        with tempfile.TemporaryDirectory(prefix="a folder ") as folder:
            Path(folder, "launch.py").write_text(code)
            done = subprocess.run([sys.executable, "-u", "launch.py", "--log_dir", "two words", "$HOME"], cwd=folder, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stdout), (3, f"{os.path.realpath(folder)} ['--log_dir', 'two words', '$HOME']\n"), done.stderr[-1000:])


class Stored(unittest.TestCase):
    def test_nothing_after_a_change(self):
        """A program that was built after the code changed is used, but not stored."""
        code = """if 1:
            import os, pathlib, sys, jax
            from xmimic import ahead
            from xmimic.aot_cache import AOTCache, AOTSpec
            ahead.look()
            ahead._read_all = lambda same=ahead._contents: (same[0][:-1], *same[1:]) if sys.argv[2] == 'changed' else same
            assert AOTCache(pathlib.Path(sys.argv[1])).compile_specs([AOTSpec('a', jax.jit(lambda x: x + 1), (1.0,))])[0](1.0) == 2
            print('stored', len([*pathlib.Path(sys.argv[1]).glob('exec/*.aot')]))"""
        for what, number in (("same", 1), ("changed", 0)):
            with tempfile.TemporaryDirectory() as folder:
                done = subprocess.run([sys.executable, "-c", code, folder, what], cwd=ROOT, env={**os.environ, "JAX_PLATFORMS": "cpu", "XMIMIC_AOT_CACHE": "1"}, capture_output=True, text=True)
            self.assertIn(f"stored {number}", done.stdout, done.stderr[-1500:])


class OneThreadImports(unittest.TestCase):
    def test_start(self):
        """A start with a made-up client: only the main thread imports, and XLA knows all functions of JAX and the trainer before the first program loads."""
        code = """if 1:
            import ctypes, os, sys, threading, time
            from unittest import mock
            from xmimic import ahead
            imported, names = [], []
            sys.addaudithook(lambda event, args: event == 'import' and threading.current_thread() is not threading.main_thread() and imported.append(args[0]))
            from jax_cuda12_plugin import cuda_plugin_extension as plugin
            from jaxlib import xla_client
            plugin.register_custom_call_target = lambda api, name, *_: names.append(name)
            xla_client.load_pjrt_plugin_dynamically = xla_client.initialize_pjrt_plugin = lambda *_: None
            xla_client.make_c_api_client = lambda *_: time.sleep(0.5)
            known, reasons = [], []
            ahead.restart = reasons.append
            ahead._register = lambda *_: (known.extend(names), names.clear(), [][0])  # the thread ends here
            ahead.PATH, ahead.PLAN = '/x.plan', {'programs': [], 'handlers': [], 'engine': {'lib': '', 'consts': b''}}
            with mock.patch.object(ctypes, 'CDLL', mock.MagicMock()) as cdll:
                cdll.return_value.dk_set_constants.return_value = 0
                ahead.start()
                os.environ['JAX_PLATFORMS'] = 'cpu'
                assert 'jax' not in sys.modules
                import jax, jax_plugins.xla_cuda12
                time.sleep(1)
            assert len(reasons) == 1 and 'IndexError' in reasons[0], reasons
            from xmimic import single_gpu
            jax_plugins.xla_cuda12._import_extensions()
            names += plugin.ffi_registrations()
            assert len(known) > 25 and names, (len(known), len(names))
            assert set(names) <= set(known), set(names) - set(known)
            assert not imported, imported"""
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "JAX_PLATFORMS": "cuda"}, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])


class Client:
    def local_devices(self):
        return ["card"]

    def deserialize_executable(self, program, executable_devices):
        time.sleep(0.05)
        return b"loaded " + program


class Constants:  # of a library: takes everything, returns 0
    def __call__(self, *_):
        return 0


class Thread(unittest.TestCase):
    """The thread with a client and libraries that do nothing, while the launch asks for all programs from the start."""

    def launch(self, limit=60, damaged=(), cache="1", devices=(0,), **broken):
        with mock.patch.dict(os.environ, {"XMIMIC_AOT_CACHE": cache}), tempfile.TemporaryDirectory() as folder:
            for n in NAMES:
                Path(folder, f"{n}.xla").write_bytes(b"other" if n in damaged else n.encode())
            plan = {"programs": [{"file": n, "name": n, "device": devices[i % len(devices)]} for i, n in enumerate(NAMES)], "handlers": [], "engine": {"lib": "", "consts": b""}}
            xla, reasons, got = types.SimpleNamespace(DeviceList=tuple), [], {}
            parts = {"_client": lambda _: (Client(), 0), "_register": lambda *_: time.sleep(0.3), "_reserve_card": lambda *_: None, "_jax_functions": lambda _: None, **broken}
            with mock.patch.dict(sys.modules, {"jaxlib": types.SimpleNamespace(xla_client=xla), "jaxlib.xla_client": xla}), \
                    mock.patch.object(ctypes, "CDLL", lambda *_: types.SimpleNamespace(dk_set_constants=Constants())), \
                    mock.patch.object(ahead.faulthandler, "dump_traceback_later"), \
                    mock.patch.multiple(ahead, PATH=f"{folder}/x.plan", PLAN=plan, LOADED={}, LIMIT=limit, restart=reasons.append, **parts):  # fmt: skip
                ahead.start()
                takers = [threading.Thread(target=lambda n=n: got.update({n: ahead.take(n, n.encode())}), daemon=True) for n in NAMES]
                [t.start() for t in takers]
                time.sleep(1.5)
                left = {n for n in NAMES if not Path(folder, f"{n}.xla").exists()}
            return got, reasons, left

    def test_reserves_only_cards_in_plan(self):
        client, reserved = Client(), []
        client.local_devices = lambda: list(range(8))
        for devices in ((0,), (0, 2, 4, 6)):
            with self.subTest(devices=devices):
                reserved.clear()
                _, errors, _ = self.launch(
                    devices=devices, _client=lambda _: (client, 0), _reserve_card=lambda _, __, card: reserved.append(card)
                )
                self.assertEqual(errors, [])
                self.assertEqual(reserved, [devices[0]])  # first planned card only; multi-card reserve hits PjRtBuffer cuda:0 vs cuda:i

    def test_loads(self):
        self.assertEqual(self.launch(limit=1), ({n: b"loaded " + n.encode() for n in NAMES}, [], set()))  # and the limit is over

    def test_damaged_program(self):
        _, reasons, left = self.launch(damaged=NAMES[3:4])
        self.assertEqual((reasons, left), ([f"{NAMES[3]}.xla is damaged"], {NAMES[3]}))  # the next run writes it again
        self.assertEqual(self.launch(damaged=NAMES[3:4], cache="readonly")[2], set())  # a cache that is only read keeps its files

    def test_fails(self):
        def fail(*_):
            raise OSError("test")

        for part in ("_client", "_register", "_reserve_card", "_jax_functions"):
            self.assertIn("test", str(self.launch(**{part: fail})[1]), part)

    def test_takes_too_long(self):
        self.assertIn("longer than 0.5 s", str(self.launch(limit=0.5, _register=lambda *_: time.sleep(1))[1]))


if __name__ == "__main__":
    unittest.main()
