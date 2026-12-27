r"""Score a single timed XMimic run from its converted policies and Newton audit summaries.

    python tools/score_bones.py run/clock.jsonl --threshold .9535 \
        --pair a.pt a.audit.json --pair b.pt b.audit.json --pair c.pt c.audit.json

Repeat --pair for each saved policy in any order. The clock fixes the order and
the last eligible save. Missing audits stay visible, interrupt holds and block
claims of a first crossing if a prior save was unscored. Pass --subset to score
the same predeclared subset of the full evaluations throughout.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
import re

if __package__:
    from .check_bones_eval import finite, integer, read_json, sha256
else:
    from check_bones_eval import finite, integer, read_json, sha256

BUDGET = 900.


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid SHA-256 digest")
    return value


def read_clock(path):
    def unique(pairs):
        row = dict(pairs)
        if len(row) != len(pairs):
            raise ValueError("Duplicate key in timing trace")
        return row

    events = [json.loads(line, object_pairs_hook=unique) for line in path.read_text().splitlines()]
    if len(events) < 3 or events[0]["event"] != "launch" or events[-1]["event"] != "exit":
        raise ValueError("Expected a complete time_bones clock with at least one checkpoint")
    launch, saves, end = events[0], events[1:-1], events[-1]
    if integer(end["returncode"], "returncode") or integer(end["checkpoints"], "checkpoints") != len(saves):
        raise ValueError("Training failed or checkpoint count is inconsistent")

    # Single policies save on log boundaries. The multi-policy loop checks
    # the save interval every step. Both can save off-grid on the last step.
    defaults = {"--ckpt_every": 100, "--log_every": 50, "--ens_members": 1}
    command = launch["command"]
    if not isinstance(command, list) or not command or not all(isinstance(s, str) for s in command):
        raise ValueError("Expected launch command in timing trace")
    for i, word in enumerate(command):
        flag, sep, value = word.partition("=")
        if flag in defaults:
            defaults[flag] = int(value if sep else command[i + 1])
    settings = path.with_name("args.json")  # a preset sets these options without naming them in the command
    if settings.is_file():
        settings = json.loads(settings.read_text())
        defaults = {flag: int(settings.get(flag[2:], value)) for flag, value in defaults.items()}
    if defaults["--ens_members"] not in (1, 2, 4):
        raise ValueError("Invalid policy count")
    stride = defaults["--ckpt_every"]
    if defaults["--ens_members"] == 1:
        stride = math.lcm(stride, defaults["--log_every"])
    if defaults["--log_every"] <= 0 or defaults["--ckpt_every"] < 0 or (not stride and len(saves) != 1):
        raise ValueError("Invalid checkpoint cadence")
    seen, previous = set(), 0.
    for i, event in enumerate(saves, 1):
        it = integer(event["iteration"], "iteration", 1)
        name = re.fullmatch(r"ckpt_(\d+)\.npz", event["file"])
        if event["event"] != "checkpoint" or not name or int(name[1]) != it:
            raise ValueError("Invalid checkpoint event or filename")
        if stride and it != i * stride and not (i == len(saves) and (i - 1) * stride < it < i * stride):
            raise ValueError("Missing or out-of-order clock checkpoint")
        t = event["elapsed_s"]
        if not finite(t) or t <= previous or digest(event["sha256"]) in seen:
            raise ValueError("Non-increasing clock time or duplicate checkpoint")
        seen.add(event["sha256"])
        previous = t
    if not finite(end["elapsed_s"]) or end["elapsed_s"] < previous:
        raise ValueError("Invalid clock exit time")
    return saves, stride


def protocol(report, subset):
    full = report["all"]
    common = dict(library_sha256=digest(report["library_sha256"]), states_sha256=digest(report["states_sha256"]),
                  ordered_names_sha256=digest(full["ordered_names_sha256"]), clips=integer(full["clips"], "clips", 1),
                  width=integer(report["width"], "width", 1), refill_every=integer(report["refill_every"], "refill_every", 1),
                  start_gap=report["start_gap"])
    if common["width"] > common["clips"] or common["start_gap"] != .01:
        raise ValueError("Invalid width or nonstandard start gap")
    rows = [full]
    if subset:
        part = report["subset_of_full_eval"]
        common.update(subset_sha256=digest(report["subset_sha256"]), subset_clips=part["clips"],
                      subset_names_sha256=digest(part["ordered_names_sha256"]))
        rows.append(part)
    for row in rows:
        n = integer(row["clips"], "clips", 1)
        failed = integer(row["failed"], "failed")
        if not finite(row["norm_return"]) or not failed <= n <= common["clips"]:
            raise ValueError("Invalid audit metrics")
    selected = rows[-1]
    if not 0 <= full["failed"] - selected["failed"] <= full["clips"] - selected["clips"]:
        raise ValueError("Subset failure count is inconsistent with complete evaluation")
    return common, selected


def score(clock, pairs, threshold=.9535, subset=False):
    import torch

    if not finite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Expected a finite threshold in [0,1]")
    saves, stride = read_clock(clock)
    by_iter = {e["iteration"]: e for e in saves}
    for e in saves:
        e["passed"] = None
    common, evaluations = None, set()
    for pt, audit in pairs:
        report = read_json(audit)
        if sha256(pt) != report["checkpoint_sha256"]:
            raise ValueError(f"{pt}: policy hash differs from evaluation")
        ck = torch.load(pt, map_location="cpu", weights_only=True)
        it = integer(ck["iteration"], "iteration", 1)
        if it not in by_iter or ck["xmimic_sha256"] != by_iter[it]["sha256"]:
            raise ValueError(f"{pt}: converted policy does not match the timed save")
        row = by_iter[it]
        evaluation = digest(report["eval_sha256"])
        if row["passed"] is not None or evaluation in evaluations:
            raise ValueError("Duplicate policy or evaluation")
        evaluations.add(evaluation)
        current, metrics = protocol(report, subset)
        if common is not None and current != common:
            raise ValueError("Evaluations differ in store, subset or simulator settings")
        common = current
        failed, value = metrics["failed"], metrics["norm_return"]
        row.update(checkpoint_sha256=report["checkpoint_sha256"], eval_sha256=evaluation, audit_sha256=sha256(audit),
                   failed=failed, norm_return=value, passed=failed == 0 and value >= threshold)

    eligible = [e for e in saves if e["elapsed_s"] <= BUDGET]
    if not eligible or not any(e["passed"] is not None for e in eligible):
        raise ValueError("No audited policy at or before 900 seconds")
    missing = [e["iteration"] for e in eligible if e["passed"] is None]
    return dict(clock_sha256=sha256(clock), threshold=threshold, budget_s=BUDGET, stride=stride,
                scope="subset_of_full_eval" if subset else "all", protocol=common,
                missing_iterations=missing, excluded_after_budget=len(saves) - len(eligible),
                **milestones(eligible, stride, missing))


def milestones(eligible, stride, missing):
    """Report the first known hit, any earlier gaps, three consecutive hits and the endpoint."""
    first = next((e for e in eligible if e["passed"]), None)
    held = None
    for i in range(2, len(eligible)):
        end = eligible[i]
        if all(e["passed"] for e in eligible[i - 2:i + 1]) and end["iteration"] % stride == 0:
            held = dict(start=eligible[i - 2], confirmed=end)
            break
    return dict(first_pass=first if first and (not missing or first["iteration"] < missing[0]) else None,
                first_observed_pass=first, held_three=held, final=eligible[-1], timeline=eligible)


def compare_reference(results, audit):
    """Keep the zero-fall criterion intact and score a second, explicitly named policy target."""
    report = read_json(audit)
    common, metrics = protocol(report, results["scope"] == "subset_of_full_eval")
    if common != results["protocol"]:
        raise ValueError("Reference and trained policy were evaluated differently")
    rows = []
    for row in results["timeline"]:
        passed = None
        if row["passed"] is not None:
            passed = row["failed"] <= metrics["failed"] and row["norm_return"] >= metrics["norm_return"]
        rows.append(dict(row, passed=passed))
    return dict(reference_checkpoint_sha256=digest(report["checkpoint_sha256"]),
                reference_eval_sha256=digest(report["eval_sha256"]), audit_sha256=sha256(audit),
                max_failed=metrics["failed"], min_return=metrics["norm_return"],
                **milestones(rows, results["stride"], results["missing_iterations"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clock", type=Path)
    parser.add_argument("--threshold", type=float, default=.9535)
    parser.add_argument("--pair", nargs=2, metavar=("POLICY_PT", "AUDIT_JSON"), type=Path, action="append", required=True)
    parser.add_argument("--subset", action="store_true", help="Use audited subset scores instead of all clips")
    parser.add_argument("--reference-audit", type=Path, help="Also match this policy on both failures and return")
    a = parser.parse_args()
    try:
        results = score(a.clock, a.pair, a.threshold, a.subset)
        if a.reference_audit:
            results["reference_match"] = compare_reference(results, a.reference_audit)
        print(json.dumps(results, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
