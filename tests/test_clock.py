"""Exercise the clock against an independent process, with no ML dependencies."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.time_bones import measure  # noqa: E402


class ClockTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run"

    def run_child(self, statement):
        return measure([sys.executable, "-c", statement, str(self.out)], self.out, poll_s=.01)

    def test_from_process_launch(self):
        child = """
import sys, time
from pathlib import Path
p = Path(sys.argv[1])
tmp = p / 'ckpt_000010.npz.tmp.npz'
tmp.write_bytes(b'early')
time.sleep(.07)
tmp.rename(p / 'ckpt_000010.npz')
(p / 'ckpt_000020.npz').write_bytes(b'final')
"""
        self.assertEqual(self.run_child(child), 0)
        rows = [json.loads(s) for s in (self.out / 'clock.jsonl').read_text().splitlines()]
        self.assertEqual([x['event'] for x in rows], ['launch', 'checkpoint', 'checkpoint', 'exit'])
        self.assertEqual([x['iteration'] for x in rows[1:3]], [10, 20])
        self.assertEqual(rows[1]['sha256'], hashlib.sha256(b'early').hexdigest())
        self.assertGreaterEqual(rows[1]['elapsed_s'], .07)
        self.assertGreaterEqual(rows[2]['elapsed_s'], rows[1]['elapsed_s'])
        with self.assertRaises(FileExistsError):
            self.run_child(child)

    def test_exit_code(self):
        self.assertEqual(self.run_child("raise SystemExit(3)"), 3)

    def test_no_checkpoint(self):
        with self.assertRaises(RuntimeError):
            self.run_child("pass")


if __name__ == "__main__":
    unittest.main()
