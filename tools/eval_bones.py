"""Run the original MimicNow Newton evaluator with audited inputs and scores.

Use the MimicNow Python environment. Pass the training directory and motion store,
then a new output directory. With no --iteration, evaluate the last in-budget save.
Use --all to reconstruct a complete time curve. --baseline evaluates the released
MimicNow seed 0 policy on the same store as well.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import author_mask
    from .check_bones_eval import read_json, sha256
    from .score_bones import BUDGET, compare_reference, read_clock, score
else:
    import author_mask
    from check_bones_eval import read_json, sha256
    from score_bones import BUDGET, compare_reference, read_clock, score


def select(clock, iterations=None, every=False):
    saves, _ = read_clock(clock)
    eligible = [s for s in saves if s["elapsed_s"] <= BUDGET]
    if not eligible:
        raise ValueError("No checkpoint in the first 900 seconds")
    if iterations:
        chosen = [s for s in eligible if s["iteration"] in iterations]
        if len(chosen) != len(iterations):
            raise ValueError("Duplicate, absent or out-of-budget iteration")
        return chosen
    return eligible if every else eligible[-1:]


def evaluate(root, store, policy, output, *, adapter=False):
    result, report = output.with_suffix(".json"), output.with_suffix(".audit.json")
    script, env = root / "scripts/evaluate.py", None
    if adapter:
        script = Path(__file__).resolve().with_name("mimicnow_actor.py")
        paths = [str(root), os.environ.get("PYTHONPATH", "")]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)))
    subprocess.run([sys.executable, script, "--checkpoint", policy,
                    "--motion-dir", store, "--output", result, "--width", "4096",
                    "--refill-every", "10"], cwd=root, check=True, env=env)
    check = Path(__file__).with_name("check_bones_eval.py")
    audit = subprocess.check_output([sys.executable, check, store, result, "--checkpoint", policy])
    metrics = json.loads(audit)
    report.write_bytes(audit)
    row = metrics["all"]
    print(f"{output.name}   {row['failed']} / {row['clips']} failed   return {row['norm_return']:.7f}", flush=True)
    return report


def verified_selection(store, metadata, mask):
    """Tie the raw index file, the converted inputs and the cached selection report together."""
    report = read_json(store / "selection.json")
    clips, current = author_mask.resolve(author_mask.catalog(metadata), mask.read_bytes())
    author_mask.verify(store, clips, current)
    if current != report:
        raise ValueError("Selection report differs from the verified indices and store")
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mimicnow", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--selection", type=Path, nargs=2, required=True, metavar=("METADATA", "INDICES"),
                        help="Verify the author selection, each training checkpoint and every Newton audit")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--iteration", type=int, action="append")
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    root, store, run, out = (p.resolve() for p in (args.mimicnow, args.store, args.run, args.out))
    clock = run / "clock.jsonl"
    chosen = select(clock, args.iteration, args.all)
    if out.exists():
        parser.error("Choose a new evaluation directory")
    if not (root / "scripts/evaluate.py").is_file():
        parser.error("Pass the MimicNow root directory")
    selection = verified_selection(store, *args.selection)
    sys.path.insert(0, str(root))
    if __package__:
        from .xmimic_to_mimicnow import convert
    else:
        from xmimic_to_mimicnow import convert

    out.mkdir(parents=True)
    pairs = []
    for row in chosen:
        source = run / row["file"]
        if sha256(source) != row["sha256"]:
            parser.error(f"Checkpoint differs from the timed save: {source}")
        author_mask.check_checkpoint(source, selection)
        stem = out / source.stem
        pt = stem.with_suffix(".pt")
        arch = convert(source, pt)
        adapter = any(arch.get(key, 0) for key in ("pi_skip", "pi_res", "pi_body"))
        report = evaluate(root, store, pt, stem, adapter=adapter)
        author_mask.check_audit(report, selection)
        pairs.append((pt, report))
    results = score(clock, pairs)
    if args.baseline:
        ref = evaluate(root, store, root / "checkpoints/mimicnow_seed0.pt", out / "baseline")
        author_mask.check_audit(ref, selection)
        baseline = read_json(ref)
        results["reference_match"] = compare_reference(results, ref)
        results["baseline"] = baseline["all"]
    (out / "score.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
