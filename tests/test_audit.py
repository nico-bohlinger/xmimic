"""Small, dependency-free regression tests for the Newton evaluation audit.

    python tests/test_audit.py
"""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_bones_eval import audit, main, read_json  # noqa: E402


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fixture():
    # Queue order differs from sorting the basenames. First failure on the last
    # transition, second failure on transition 32, third on transition 33.
    cases = [
        ("z", 1, 1, True, -.01, .10, 1.),
        ("a", 19, 19, False, .90, .02, .8),
        ("y", 80, 32, True, .32, .03, 1.),
        ("b", 50, 33, True, .50, .04, 1.),
        ("x", 5, 5, False, .70, .06, .9),
        ("c", 30, 30, False, .85, .01, 1.),
    ]
    clips, rows, start = [], {}, 0
    for i, (name, horizon, steps, fail, score, rmse, margin) in enumerate(cases):
        clips.append(dict(name=name, filename=f"g1/csv/{i}/{name}.csv", resampled_frames=horizon + 1,
                          start=start, end_inclusive=start + horizon))
        start += horizon + 1
        rows[name] = dict(full_reference_steps=horizon, survived_steps=steps, failed=fail,
                          first_failure_seconds=steps * .02 if fail else None, norm_return=score,
                          body_position_rmse_m=rmse, max_termination_margin=margin)
    lib = dict(dataset="bones-studio/seed", control_fps=50, state_width=76, dtype="float32", motions=clips,
               motion_count=6, num_frames=start, states_sha256=digest("states"))
    # At width 2 and refill 10, slot A finishes at 10, 50, 60 and 90. Slot B ends at 20 and 60.
    result = dict(evaluated_clips=6, per_clip_precise=rows, failed=["z", "y", "b"], n_failed=3,
                  norm_return=3.26 / 6, mean_body_position_rmse_m=.26 / 6, n_margin_over_0p8=5,
                  n_margin_over_0p9=4, width=2, refill_every=10, vector_steps=90, evaluation_s=.8,
                  start_gap=.01, checkpoint_sha256=digest("policy"))
    return lib, result


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.lib, self.r = fixture()
        self.rows = self.r["per_clip_precise"]

    def test_complete(self):
        full = audit(self.lib, self.r)["all"]
        self.assertEqual(full["failed_in_first_32"], 2)
        self.assertEqual(full["failed"], 3)
        self.assertAlmostEqual(full["norm_return"], 3.26 / 6)
        self.assertEqual(full["worst_0.1pct_mean"], -.01)
        self.assertEqual(full["ordered_names_sha256"], digest("z\na\ny\nb\nx\nc"))

    def test_zero_failures(self):
        for row in self.rows.values():
            row.update(failed=False, first_failure_seconds=None, survived_steps=row["full_reference_steps"])
        self.r.update(n_failed=0, failed=[], vector_steps=110)
        self.assertEqual(audit(self.lib, self.r)["all"]["failed"], 0)

    def test_subset_resolves_aliases_in_original_order(self):
        summary = audit(self.lib, self.r, ["g1/csv/4/x.csv", "y"])
        part = summary["subset_of_full_eval"]
        self.assertEqual(summary["all"]["clips"], 6)
        self.assertEqual(part["clips"], 2)
        self.assertEqual(part["failed_in_first_32"], 1)
        self.assertAlmostEqual(part["norm_return"], .51)
        self.assertEqual(part["ordered_names_sha256"], digest("y\nx"))

    def test_bad_subset(self):
        for subset in ([], ["z", "z"], ["a", "g1/csv/1/a.csv"], ["unknown"], "zy"):
            with self.subTest(subset=subset), self.assertRaises(ValueError):
                audit(self.lib, self.r, subset)

    def test_no_partial_or_reordered_evaluation(self):
        rows = self.rows.copy()
        del rows["z"]
        for invalid in (rows, dict(reversed(list(self.rows.items()))), dict(self.rows, extra=self.rows["z"])):
            with self.assertRaises(ValueError):
                audit(self.lib, dict(self.r, per_clip_precise=invalid), ["a"])

    def test_manifest(self):
        for k, v in (("motion_count", 6.), ("num_frames", 9), ("dtype", "float16"),
                     ("control_fps", 120), ("state_width", 71), ("states_sha256", "z" * 64)):
            with self.subTest(key=k), self.assertRaises(ValueError):
                audit(dict(self.lib, **{k: v}), self.r)
        for k, v in (("start", 1), ("end_inclusive", 2), ("resampled_frames", 1),
                     ("filename", "g1/csv/1/a.csv"), ("name", "a")):
            clips = self.lib["motions"].copy()
            clips[0] = dict(clips[0], **{k: v})
            with self.subTest(key=k), self.assertRaises(ValueError):
                audit(dict(self.lib, motions=clips), self.r)

    def test_totals_and_types(self):
        for k, v in (("evaluated_clips", 5), ("failed", ["b", "y", "z"]), ("n_failed", 3.),
                     ("n_failed", 2), ("norm_return", .99), ("mean_body_position_rmse_m", .03),
                     ("n_margin_over_0p8", 6), ("n_margin_over_0p9", 5), ("width", 7),
                     ("refill_every", 0), ("vector_steps", 100), ("evaluation_s", 0),
                     ("start_gap", False), ("checkpoint_sha256", "")):
            with self.subTest(key=k), self.assertRaises(ValueError):
                audit(self.lib, dict(self.r, **{k: v}))

    def test_steps_and_measurements(self):
        for name, k, v in (("z", "survived_steps", True), ("a", "survived_steps", 17),
                           ("y", "survived_steps", 0), ("y", "survived_steps", 81),
                           ("z", "full_reference_steps", 2), ("a", "failed", 0),
                           ("z", "first_failure_seconds", None), ("y", "first_failure_seconds", .62),
                           ("b", "max_termination_margin", .99), ("a", "first_failure_seconds", 0.),
                           ("a", "max_termination_margin", 1.1), ("x", "max_termination_margin", -.1),
                           ("x", "body_position_rmse_m", -.1), ("a", "norm_return", float("nan")),
                           ("x", "body_position_rmse_m", float("inf")), ("a", "norm_return", "0.9")):
            rows = {**self.rows, name: {**self.rows[name], k: v}}
            with self.subTest(name=name, key=k, value=v), self.assertRaises(ValueError):
                audit(self.lib, dict(self.r, per_clip_precise=rows))
        self.rows["y"]["norm_return"] = .50  # Only 32 of 80 transitions were alive.
        self.r["norm_return"] = (3.26 - .32 + .50) / 6
        with self.assertRaisesRegex(ValueError, "maximum"):
            audit(self.lib, self.r)

    def test_missing_and_duplicate_keys(self):
        del self.rows["z"]["norm_return"]
        with self.assertRaises(ValueError):
            audit(self.lib, self.r)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "eval.json"
            for raw in ('{"per_clip_precise":{"x":{}, "x":{}}}', '{"norm_return": NaN}'):
                f.write_text(raw)
                with self.assertRaises(ValueError):
                    read_json(f)

    def test_command_line_hashes_and_pilot_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, contents in (("library.json", json.dumps(self.lib)), ("result.json", json.dumps(self.r)),
                                   ("policy.pt", "policy"), ("states.npy", "states"), ("subset", "x\ny\n")):
                (root / name).write_text(contents)
            argv = [d, str(root / "result.json"), "--checkpoint", str(root / "policy.pt"),
                    "--verify-states", "--subset", str(root / "subset")]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                main(argv + ["--expected-clips", "6"])
            self.assertEqual(json.loads(out.getvalue())["subset_sha256"], digest("x\ny\n"))
            for extra in (["--expected-clips", "129514"], ["--expected-subset-clips", "1024"], ["--expected-gap", "0"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    main(argv + extra)
            for filename in ("states.npy", "policy.pt"):
                f = root / filename
                original = f.read_bytes()
                f.write_text("changed")
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    main(argv)
                f.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
