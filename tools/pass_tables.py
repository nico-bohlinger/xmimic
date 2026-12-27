"""Reproduce the two speed tables and the four-card moment marks from a packed BONES library.

Run after xmimic.moment_kinds. Existing files must match the reconstructed values.
"""
from pathlib import Path
import json
import os
import tempfile

import numpy as np


def marks(rows, first, last):
    """Expand moment intervals. Kind 7 marks starts inside the floor, tracked separately in AWLL."""
    out = np.zeros(last[-1]+1, np.uint8)
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.dtype.kind not in "iu":
        raise ValueError("Expected integer [kind, clip, first, last] rows")
    for kind, clip, a, b in rows:
        if not (1 <= kind <= 7 and 0 <= clip < len(first) and 0 <= a <= b <= last[clip]-first[clip]):
            raise ValueError("Invalid moment interval")
        if kind == 7:
            if a or b:
                raise ValueError("Floor penetration must refer to the first frame")
            continue
        view = out[first[clip]+a:first[clip]+b+1]
        if view.any():
            raise ValueError("Overlapping moment intervals")
        view[:] = kind
    return out


def speed_table(x, columns, first, last):
    """Peak five-frame mean of the joint-speed norm and its centre relative to each clip start."""
    table = np.zeros((len(first), 2), np.float32)
    kernel = np.full(5, .2, np.float32)
    for i, (a, b) in enumerate(zip(first, last+1)):
        if b-a < 5:
            continue
        speed = np.linalg.norm(np.asarray(x[a:b, columns], np.float32), axis=1)
        means = np.convolve(speed, kernel, "valid")
        j = int(means.argmax())
        table[i] = means[j], j+2
    if not np.isfinite(table).all():
        raise ValueError("Non-finite reference speed")
    return table


def tables(root):
    root = Path(root)
    compact = root / "compact"
    meta = json.loads((compact / "meta.json").read_bytes())
    selection = json.loads((root / "selection.json").read_bytes())
    if not meta["library_sha256"] or selection["states_sha256"] != meta["library_sha256"]:
        raise ValueError("Packed store and selection do not match")
    first = np.load(compact / "clip_start.npy").astype(np.int64)
    last = np.load(compact / "clip_end.npy").astype(np.int64)
    x = np.load(compact / "rest_fp16.npy", mmap_mode="r")
    if (len(first) != selection["clips"] or first.shape != last.shape or first[0] != 0
            or not np.array_equal(last[:-1]+1, first[1:]) or np.any(last <= first)
            or x.shape != (selection["frames"], 73) or last[-1]+1 != len(x)
            or meta["num_frames"] != len(x)):
        raise ValueError("Inconsistent clip boundaries or packed reference layout")
    yield "kinds.npy", marks(np.load(compact / "moments.npy"), first, last)
    yield "tip_speed.npy", speed_table(x, slice(12,14), first, last)
    yield "arm_speed.npy", speed_table(x, slice(-14,None), first, last)


def save(path, values):
    """Publish a complete file without replacing an earlier one."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        np.save(tmp, values)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            old = np.load(path, mmap_mode="r")
            if old.dtype != values.dtype or not np.array_equal(old, values):
                raise ValueError(f"{path} differs from the packed library")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    args = parser.parse_args()
    for name, array in tables(args.store):
        save(args.store / name, array)
