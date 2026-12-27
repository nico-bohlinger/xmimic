"""Optional precomputation for the compact store. Run python -m xmimic.arm_cache STORE once after packing."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np


NAME = "arm_speed_v1.npz"


def _index(compact):
    h = hashlib.sha256()
    for name in ("clip_start.npy", "clip_end.npy"):
        h.update((compact / name).read_bytes())
    return h.hexdigest()


def read_table(store, motion):
    """Use only the table for this exact state array and clip ordering."""
    if not store or not getattr(motion, "is_compact", False):
        return None
    states = motion.library_sha256
    if not states:
        return None
    compact = Path(store) / "compact"
    try:
        with np.load(compact / NAME, allow_pickle=False) as table:
            if str(table["states"]) != states or int(table["frames"]) != motion.num_frames:
                return None
            if str(table["index"]) != _index(compact):
                return None
            speed, step = table["speed"], table["step"]
    except (OSError, ValueError, KeyError, EOFError, BadZipFile, TypeError):
        return None
    n = len(motion.clip_start)
    if speed.shape != (n,) or step.shape != (n,) or speed.dtype != np.float32 or step.dtype != np.int32:
        return None
    if not np.isfinite(speed).all() or (speed < 0).any() or (step < 0).any() or (step >= motion.num_frames).any():
        return None
    return speed, step


def build(store):
    """Use the same calculation as training and publish the complete file atomically."""
    from .real_pass_multi import arm_speed_table

    root = Path(store)
    compact = root / "compact"
    meta = json.loads((compact / "meta.json").read_bytes())
    selection = json.loads((root / "selection.json").read_bytes())
    states = selection["states_sha256"]
    if not states or meta["library_sha256"] != states or meta["num_frames"] != selection["frames"]:
        raise ValueError("compact store does not match the selected states")
    for name in ("rest_fp16", "clip_id", "clip_start", "clip_end"):
        if not (compact / (name + ".npy")).is_file():
            raise FileNotFoundError(name)
    speed, step = arm_speed_table(None, str(root))
    if speed.shape != (selection["clips"],) or step.shape != speed.shape:
        raise ValueError("arm table does not match the number of clips")
    with tempfile.TemporaryDirectory(dir=compact) as temp:
        path = Path(temp) / NAME
        np.savez(path, states=states, frames=meta["num_frames"], index=_index(compact), speed=speed, step=step)
        os.replace(path, compact / NAME)
    return compact / NAME


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    print(build(parser.parse_args().store))
