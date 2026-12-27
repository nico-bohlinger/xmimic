"""Measure time from launching train.py until each policy is durable on disk.

    python tools/time_bones.py runs/seed0 --form bones1 --bones_store ... --seed 0 ...

Pass standard train.py flags after a new output directory. Both single and multi-GPU
runs use the same clock. Evaluation and conversion happen after training. The clock
includes interpreter startup, imports, motion loading, compilation and training.
For a jointly trained group set XMIMIC_STACK_EXPORT=1 to publish one policy per save.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

CHECKPOINT = re.compile(r"ckpt_(\d+)\.npz$")
ROOT = Path(__file__).resolve().parents[1]


def record(path, t0):
    """XMimic publishes by atomic rename. Sync file and directory before reading the clock."""
    with path.open("rb") as policy:
        os.fsync(policy.fileno())
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        seconds = (time.monotonic_ns() - t0) * 1e-9
        digest = hashlib.sha256()
        for block in iter(lambda: policy.read(8 << 20), b""):
            digest.update(block)
    return dict(file=path.name, iteration=int(CHECKPOINT.fullmatch(path.name)[1]),
                elapsed_s=seconds, sha256=digest.hexdigest())


def measure(command, output, poll_s=.05):
    """Times are conservative. Polling, hashing earlier checkpoints and filesystem delays can only add time."""
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Expected an empty log directory: {output}")
    with (output / "clock.jsonl").open("x") as log:
        def append(**fields):
            print(json.dumps(fields, allow_nan=False), file=log, flush=True)
            os.fsync(log.fileno())

        append(event="launch", command=command, poll_s=poll_s, job_id=os.getenv("SLURM_JOB_ID"))
        seen = set()
        t0 = time.monotonic_ns()
        with subprocess.Popen(command) as proc:
            while True:
                # Poll before listing, so a last rename just before process exit cannot slip through.
                status = proc.poll()
                ready = [p for p in output.iterdir() if p.name not in seen and CHECKPOINT.fullmatch(p.name)]
                for path in sorted(ready, key=lambda p: int(CHECKPOINT.fullmatch(p.name)[1])):
                    append(event="checkpoint", **record(path, t0))
                    seen.add(path.name)
                if status is not None:
                    break
                time.sleep(poll_s)
        append(event="exit", elapsed_s=(time.monotonic_ns() - t0) * 1e-9, returncode=status, checkpoints=len(seen))
        if not status and not seen:
            raise RuntimeError("Training exited without a saved policy")
        return status


def main(args):
    if not args or args[0] in ("--help", "-h"):
        print(__doc__)
        return 0
    if any(arg.partition("=")[0] == "--log_dir" for arg in args[1:]):
        raise SystemExit("Pass the run directory as the first argument and omit --log_dir")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--ens_members", type=int, default=1)
    opts, _ = parser.parse_known_args(args[1:])
    if opts.ens_members > 1 and os.environ.get("XMIMIC_STACK_EXPORT") != "1":
        raise SystemExit("Set XMIMIC_STACK_EXPORT=1 for timed groups or run train.py directly for separate members.")
    output = Path(args[0]).resolve()
    command = [sys.executable, "-u", str(ROOT / "train.py"), *args[1:], "--log_dir", str(output)]
    return measure(command, output)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
