"""Small cache and checkpoint fixtures. No GPU or licensed motion data needed."""
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Workflow(unittest.TestCase):
    @unittest.skipUnless(find_spec("jax"), "Packing uses the training environment")
    def test_roundtrip(self):
        from tools.pack_bones import pack
        from xmimic.compact_motion import load_bones_store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = np.random.default_rng(42).standard_normal((73, 76), dtype=np.float32)
            source = root / "states.npy"
            np.save(source, data)
            manifest = dict(num_frames=73, states_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                            motions=[dict(name="first", start=0, end_inclusive=20, resampled_frames=21),
                                     dict(name="last", start=21, end_inclusive=72, resampled_frames=52)])
            (root / "library.json").write_text(json.dumps(manifest))
            pack(root)
            with self.assertRaises(FileExistsError):
                pack(root)
            # Load via the same block reader as the actual training program.
            if hasattr(__import__("os"), "preadv"):
                motion = load_bones_store(tmp)
                self.assertEqual(motion.names, ("first", "last"))
                self.assertEqual(motion.num_bins, 3)
                np.testing.assert_array_equal(motion.root_p, data[:, :3])
                np.testing.assert_array_equal(motion.rest_fp16, data[:, 3:].astype("float16"))
            else:
                np.testing.assert_array_equal(np.load(root / "compact/root_p.npy"), data[:, :3])
                np.testing.assert_array_equal(np.load(root / "compact/rest_fp16.npy"), data[:, 3:].astype("float16"))

    @unittest.skipUnless(find_spec("torch"), "Scoring uses the MimicNow environment")
    def test_budget(self):
        from tools.eval_bones import select

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clock.jsonl"
            rows = [dict(event="launch", command=["train.py"])]
            for i, t in enumerate([20., 900., 900.001], 1):
                rows.append(dict(event="checkpoint", file=f"ckpt_{100*i:06d}.npz", iteration=100*i,
                                 elapsed_s=t, sha256=hashlib.sha256(str(i).encode()).hexdigest()))
            rows.append(dict(event="exit", elapsed_s=906., checkpoints=3, returncode=0))
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(select(path), rows[2:3])
            self.assertEqual(select(path, every=True), rows[1:3])
            self.assertEqual(select(path, [100]), rows[1:2])
            for bad in ([100, 100], [300], [400]):
                with self.assertRaises(ValueError):
                    select(path, bad)


if __name__ == "__main__":
    unittest.main()
