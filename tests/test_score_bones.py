"""CPU-only tests for the clock → converted checkpoint → audited score chain."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

if __name__ != "__main__":
    from importlib.util import find_spec

    if find_spec("torch") is None:
        raise unittest.SkipTest("The checkpoint scorer runs in the MimicNow environment")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.score_bones import compare_reference, score, sha256  # noqa: E402


def digest(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


class ScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.clock = Path(tmp.name) / "clock.jsonl"
        self.events = [dict(event="launch", command=["train.py", "--ckpt_every=500", "--log_every", "50"])]
        self.pairs = []
        for i, t in enumerate((120., 300., 450., 600., 750., 900., 900.001), 1):
            it = i * 500
            self.events.append(dict(event="checkpoint", file=f"ckpt_{it:06d}.npz", iteration=it,
                                    elapsed_s=t, sha256=digest(it)))
            pt = self.clock.parent / f"{i}.pt"
            torch.save(dict(xmimic_sha256=digest(it), iteration=it, pi={"w": torch.ones(1)}), pt)
            summary = dict(checkpoint_sha256=sha256(pt), eval_sha256=digest(f"eval_{it}"), library_sha256=digest("lib"),
                           states_sha256=digest("states"), width=4096, refill_every=10, start_gap=.01,
                           all=dict(clips=129514, norm_return=.9535, failed=0, ordered_names_sha256=digest("names")),
                           subset_sha256=digest("subset"), subset_of_full_eval=dict(clips=1024, failed=0,
                           norm_return=.9546, ordered_names_sha256=digest("subset_names")))
            path = self.clock.parent / f"{i}.audit.json"
            path.write_text(json.dumps(summary))
            self.pairs.append((pt, path))
        self.events.append(dict(event="exit", elapsed_s=910., returncode=0, checkpoints=7))
        self.write_clock()

    def write_clock(self):
        self.clock.write_text("".join(json.dumps(e) + "\n" for e in self.events))

    def edit(self, i, **fields):
        _, path = self.pairs[i]
        report = json.loads(path.read_text())
        for key, value in fields.items():
            if isinstance(value, dict):
                report[key].update(value)
            else:
                report[key] = value
        path.write_text(json.dumps(report))

    def test_exact_threshold_coverage_and_deadline(self):
        self.edit(0, all=dict(norm_return=.9999, failed=1))
        self.edit(1, all=dict(norm_return=.9534999))
        self.edit(5, all=dict(norm_return=.91))
        out = score(self.clock, reversed(self.pairs))
        self.assertEqual(out["first_pass"]["elapsed_s"], 450.)
        self.assertEqual(out["held_three"]["start"]["elapsed_s"], 450.)
        self.assertEqual(out["held_three"]["confirmed"]["elapsed_s"], 750.)
        self.assertEqual(out["final"]["elapsed_s"], 900.)
        self.assertFalse(out["final"]["passed"])
        self.assertEqual(out["excluded_after_budget"], 1)
        self.assertEqual(out["missing_iterations"], [])

    def test_missing_audits_and_final(self):
        out = score(self.clock, [self.pairs[i] for i in (1, 2, 4, 6)])
        self.assertEqual(out["missing_iterations"], [500, 2000, 3000])
        self.assertIsNone(out["held_three"])
        self.assertIsNone(out["first_pass"])
        self.assertEqual(out["first_observed_pass"]["elapsed_s"], 300.)
        self.assertIsNone(out["final"]["passed"])
        self.assertEqual(out["final"]["iteration"], 3000)
        self.assertIsNotNone(score(self.clock, self.pairs[1:])["held_three"])

    def test_no_late_confirmation(self):
        out = score(self.clock, self.pairs[-3:])
        self.assertIsNone(out["held_three"])
        self.assertTrue(out["final"]["passed"])
        with self.assertRaises(ValueError):
            score(self.clock, self.pairs[-1:])

    def test_duplicate_and_mislinked_results(self):
        for pairs in (self.pairs * 2, [(self.pairs[1][0], self.pairs[0][1])]):
            with self.assertRaises(ValueError):
                score(self.clock, pairs)
        self.edit(1, eval_sha256=digest("eval_500"))
        with self.assertRaises(ValueError):
            score(self.clock, self.pairs)
        self.events[1]["sha256"] = digest("incorrect")
        self.write_clock()
        with self.assertRaisesRegex(ValueError, "timed save"):
            score(self.clock, self.pairs[:1])

    def test_subset_is_explicit_and_fixed(self):
        self.assertIsNone(score(self.clock, self.pairs, .9546)["first_pass"])
        out = score(self.clock, self.pairs, .9546, subset=True)
        self.assertEqual(out["scope"], "subset_of_full_eval")
        self.assertEqual(out["first_pass"]["elapsed_s"], 120.)
        self.edit(1, subset_of_full_eval=dict(ordered_names_sha256=digest("different")))
        with self.assertRaises(ValueError):
            score(self.clock, self.pairs, subset=True)

    def test_incompatible_audits(self):
        for i, fields in enumerate((dict(library_sha256=digest("other")), dict(states_sha256=digest("other")),
                                    dict(width=32), dict(start_gap=0), dict(all=dict(failed=False)),
                                    dict(all=dict(norm_return=.0, ordered_names_sha256=digest("other")))), 1):
            self.edit(i, **fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                score(self.clock, [self.pairs[0], self.pairs[i]])

    def test_final_partial_interval(self):
        # A forced save just before the next regular grid point counts as the
        # hand-in. It cannot replace that point in a three-checkpoint hold.
        self.events = self.events[:3] + [dict(event="checkpoint", file="ckpt_001225.npz", iteration=1225,
                                            elapsed_s=355., sha256=digest(1225)), self.events[-1]]
        self.events[-1]["checkpoints"] = 3
        self.write_clock()
        pt, _ = self.pairs[2]
        torch.save(dict(xmimic_sha256=digest(1225), iteration=1225, pi={"w": torch.ones(1)}), pt)
        self.edit(2, checkpoint_sha256=sha256(pt))
        result = score(self.clock, self.pairs[:3])
        self.assertEqual(result["final"]["iteration"], 1225)
        self.assertIsNone(result["held_three"])

    def test_reference_match_keeps_zero_fall_result(self):
        self.edit(0, all=dict(norm_return=.999, failed=2))
        self.edit(1, all=dict(norm_return=.952, failed=0))
        self.edit(2, all=dict(norm_return=.954, failed=1))
        self.edit(6, all=dict(norm_return=.953, failed=1))
        results = score(self.clock, self.pairs[:6])
        target = self.pairs[6][1]
        comparison = compare_reference(results, target)
        self.assertEqual(comparison["first_pass"]["iteration"], 1500)
        self.assertEqual(comparison["held_three"]["confirmed"]["iteration"], 2500)
        self.assertEqual(results["first_pass"]["iteration"], 2000)
        self.assertFalse(results["timeline"][2]["passed"])
        comparison = compare_reference(score(self.clock, self.pairs[2:6]), target)
        self.assertIsNone(comparison["first_pass"])
        self.assertIsNone(comparison["timeline"][0]["passed"])
        self.edit(6, states_sha256=digest("different"))
        with self.assertRaisesRegex(ValueError, "differently"):
            compare_reference(results, target)

    def test_preset(self):
        """run_best.sh names only the preset, the save interval is in args.json."""
        expected = score(self.clock, self.pairs)["stride"]
        self.events[0]["command"] = ["train.py", "--form", "bones1"]
        self.write_clock()
        with self.assertRaises(ValueError):
            score(self.clock, self.pairs)
        self.clock.with_name("args.json").write_text(json.dumps({"ckpt_every": 500, "log_every": 50}))
        self.assertEqual(score(self.clock, self.pairs)["stride"], expected)

    def test_bad_clock(self):
        for i, field, value in ((-1, "returncode", 1), (-1, "checkpoints", 8), (2, "elapsed_s", 119.),
                                (1, "iteration", 1), (2, "sha256", digest(500))):
            old = self.events[i][field]
            self.events[i][field] = value
            self.write_clock()
            with self.subTest(field=field), self.assertRaises(ValueError):
                score(self.clock, self.pairs)
            self.events[i][field] = old
        del self.events[2]
        self.events[-1]["checkpoints"] -= 1
        self.write_clock()
        with self.assertRaisesRegex(ValueError, "Missing"):
            score(self.clock, self.pairs[:1])


if __name__ == "__main__":
    unittest.main()
