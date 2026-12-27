"""Audit MimicNow's full Newton evaluation (5b88138) against its prepared BONES manifest.

    python tools/check_bones_eval.py g1_50hz eval.json --checkpoint policy.pt --expected-clips 129514

Use --subset FILE for a second score on a predeclared list of clip names or
archive paths, one per line. This filters the complete evaluation in store order.
It is not a fresh run of the simulator on a smaller store.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
from pathlib import Path
import re


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"{path}: duplicate JSON key")
        return obj

    def reject(value):
        raise ValueError(f"{path}: non-finite JSON value {value}")

    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=reject)


def integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label}: expected an integer >= {minimum}")
    return value


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def summarize(rows, names):
    if not names or len(set(names)) != len(names):
        raise ValueError("Empty or duplicate clip selection")
    scores = sorted(rows[n]["norm_return"] for n in names)
    fails = [rows[n]["survived_steps"] for n in names if rows[n]["failed"]]
    n = len(scores)
    k = math.ceil(.001 * n)
    return {
        "clips": n, "failed": len(fails), "failed_in_first_32": sum(s <= 32 for s in fails),
        "norm_return": math.fsum(scores) / n, "worst_0.1pct_mean": math.fsum(scores[:k]) / k,
        "min_return": scores[0],
        "mean_body_position_rmse_m": math.fsum(rows[i]["body_position_rmse_m"] for i in names) / n,
        "margin_over_0.8": sum(rows[i]["max_termination_margin"] > .8 for i in names),
        "margin_over_0.9": sum(rows[i]["max_termination_margin"] > .9 for i in names),
        "ordered_names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
    }


def check_clip(clip, row, start):
    name = clip["name"]
    frames = integer(clip["resampled_frames"], name, 2)
    if integer(clip["start"], name) != start or integer(clip["end_inclusive"], name) != start + frames - 1:
        raise ValueError(f"{name}: invalid manifest offsets")
    horizon = integer(row["full_reference_steps"], name, 1)
    steps = integer(row["survived_steps"], name, 1)
    if horizon != frames - 1 or steps > horizon:
        raise ValueError(f"{name}: wrong evaluation horizon")
    score, rmse, margin = (row[k] for k in ("norm_return", "body_position_rmse_m", "max_termination_margin"))
    if not all(map(finite, (score, rmse, margin))) or min(rmse, margin) < 0 or type(row["failed"]) is not bool:
        raise ValueError(f"{name}: invalid metrics")
    # Each step earns at most 0.1. Allow FP32 accumulation error, and negative penalties.
    if score > (steps / horizon) * (1 + (steps + 4) * 2**-23):
        raise ValueError(f"{name}: return exceeds the maximum over survived steps")
    # The terminal transition counts, even when it coincides with the last frame.
    # Upstream records pre-step margins and raises a failed clip's margin to at least one.
    when = row["first_failure_seconds"]
    if row["failed"]:
        if margin < 1 or not finite(when) or not math.isclose(when, steps * .02, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"{name}: inconsistent failure")
    elif steps != horizon or when is not None or margin > 1:
        raise ValueError(f"{name}: inconsistent success")
    return frames, steps


def audit(library, result, subset=None):
    """Check all manifest rows, the queue schedule and the published totals before filtering."""
    try:
        return _audit(library, result, subset)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed manifest or evaluation: {exc}") from exc


def _audit(library, result, subset):
    if (library["control_fps"] != 50 or library["state_width"] != 76 or library["dtype"] != "float32"
            or library["dataset"] != "bones-studio/seed"):
        raise ValueError("Expected the BONES-SEED 50 Hz float32 G1 motion store")
    for value in (library["states_sha256"], result["checkpoint_sha256"]):
        if not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("Invalid SHA-256 digest")
    motions, rows = library["motions"], result["per_clip_precise"]
    if not isinstance(motions, list) or not isinstance(rows, dict):
        raise ValueError("Malformed motions or per-clip results")
    names = [c["name"] for c in motions]
    count = integer(library["motion_count"], "motion_count", 1)
    if names != list(rows) or len(names) != count or count != integer(result["evaluated_clips"], "evaluated_clips"):
        raise ValueError("Expected exactly one evaluation per clip, in manifest order")
    width = integer(result["width"], "width", 1)
    refill = integer(result["refill_every"], "refill_every", 1)
    if width > count or not finite(result["evaluation_s"]) or result["evaluation_s"] <= 0:
        raise ValueError("Invalid evaluation width or duration")
    if not finite(result["start_gap"]) or result["start_gap"] < 0:
        raise ValueError("Invalid evaluation start gap")

    failures, paths = [], {}
    slots = [0] * width
    total_frames = 0
    previous_path = ""
    for clip in motions:
        name, path = clip["name"], clip["filename"]
        if not isinstance(name, str) or not name or "\n" in name or "/" in name or not isinstance(path, str) or path <= previous_path:
            raise ValueError(f"{name}: invalid clip name or non-increasing archive path")
        previous_path = path
        paths[path] = name
        frames, steps = check_clip(clip, rows[name], total_frames)
        total_frames += frames
        if rows[name]["failed"]:
            failures.append(name)
        # scripts/evaluate.py assigns clips in queue order to the first free slot.
        # Completed slots wait for the next refill boundary, including the last batch.
        padded = (steps + refill - 1) // refill * refill
        heapq.heapreplace(slots, slots[0] + padded)

    if max(slots) != integer(result["vector_steps"], "vector_steps"):
        raise ValueError("Vector step count disagrees with the streaming schedule")
    if total_frames != integer(library["num_frames"], "num_frames"):
        raise ValueError("Manifest frame count differs from the sum of clip lengths")
    if failures != result["failed"] or len(failures) != integer(result["n_failed"], "n_failed"):
        raise ValueError("Failure names or count differ from per-clip results")
    full = summarize(rows, names)
    for key in ("norm_return", "mean_body_position_rmse_m"):
        if not finite(result[key]) or not math.isclose(full[key], result[key], rel_tol=1e-12, abs_tol=1e-10):
            raise ValueError(f"{key}: expected the unweighted clip mean")
    for digit in (8, 9):
        key = f"n_margin_over_0p{digit}"
        if integer(result[key], key) != full[f"margin_over_0.{digit}"]:
            raise ValueError(f"{key}: inconsistent margin count")

    out = {"all": full, "states_sha256": library["states_sha256"], "checkpoint_sha256": result["checkpoint_sha256"],
           "start_gap": result["start_gap"], "width": width, "refill_every": refill,
           "vector_steps": result["vector_steps"], "evaluation_s": result["evaluation_s"]}
    if subset is not None:
        if isinstance(subset, (str, bytes)):
            raise ValueError("Supply one subset name per line")
        selected = [paths.get(s, s) for s in subset]
        unique = set(selected)
        if not unique or len(unique) != len(selected):
            raise ValueError("Empty subset or duplicate clip after resolving archive paths")
        missing = unique - rows.keys()
        if missing:
            raise ValueError(f"{len(missing)} unknown names in subset, e.g. {min(missing)!r}")
        out["subset_of_full_eval"] = summarize(rows, [name for name in names if name in unique])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("store", type=Path)
    p.add_argument("evaluation", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--subset", type=Path)
    p.add_argument("--expected-gap", type=float, default=.01)
    p.add_argument("--expected-clips", type=int, help="Require this many clips in the evaluated store")
    p.add_argument("--expected-subset-clips", type=int, help="Require this many clips in --subset")
    p.add_argument("--verify-states", action="store_true", help="Also read and hash the entire motion array")
    a = p.parse_args(argv)
    if a.expected_subset_clips is not None and not a.subset:
        p.error("--expected-subset-clips requires --subset")
    manifest = a.store / "library.json"
    try:
        d, r = read_json(manifest), read_json(a.evaluation)
        names = [s.strip() for s in a.subset.read_text().splitlines() if s.strip()] if a.subset else None
        summary = audit(d, r, names)
        if a.expected_clips is not None and d["motion_count"] != a.expected_clips:
            p.error(f"Expected {a.expected_clips} clips, found {d['motion_count']}")
        if a.expected_subset_clips is not None and len(names) != a.expected_subset_clips:
            p.error(f"Expected {a.expected_subset_clips} subset clips, found {len(names)}")
        if r["checkpoint_sha256"] != sha256(a.checkpoint) or r["start_gap"] != a.expected_gap:
            p.error("Checkpoint hash or evaluation start gap mismatch")
        if a.verify_states and sha256(a.store / "states.npy") != d["states_sha256"]:
            p.error("Motion array hash mismatch")
        summary.update(library_sha256=sha256(manifest), eval_sha256=sha256(a.evaluation))
        if a.subset:
            summary["subset_sha256"] = sha256(a.subset)
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
