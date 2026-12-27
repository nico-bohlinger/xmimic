"""Pack all 40 G1 recordings at 50 Hz for training. Evaluation still uses the original CSV files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


def write_store(motion, directory):
    from xmimic.compact_motion import _build_bins_np

    names = list(motion.names)
    n = motion.num_frames
    first = np.asarray(motion.clip_start, np.int32)
    last = np.asarray(motion.clip_end, np.int32)
    lengths = last - first + 1
    if len(set(names)) != 40 or len(names) != 40 or n != 441140 or first[0] != 0 or last[-1] != n - 1:
        raise ValueError("Expected the 40 complete G1 recordings. Run tools/download_data.sh.")
    if (lengths < 2).any() or not np.array_equal(last[:-1] + 1, first[1:]):
        raise ValueError("Inconsistent clip boundaries")

    fields = ("root_p", "root_R", "root_v", "root_w", "q", "qd")
    x = np.concatenate([np.asarray(getattr(motion, key), np.float32).reshape(n, -1) for key in fields], axis=1)
    if x.shape != (n, 76) or not np.isfinite(x).all():
        raise ValueError("Expected finite positions, rotations and velocities for 29 joints")
    # Hash the uncompressed states in the same format as the BONES-SEED store.
    with tempfile.TemporaryFile(dir=directory) as f:
        np.save(f, x, allow_pickle=False)
        f.seek(0)
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    ids, clips, starts, bins, _ = _build_bins_np(lengths, first)
    compact = directory / "compact"
    compact.mkdir()
    arrays = dict(root_p=x[:, :3], rest_fp16=x[:, 3:].astype(np.float16), clip_start=first, clip_end=last,
                  clip_id=ids, bin_clip=clips, bin_start=starts, frame_bin=bins)
    for name, array in arrays.items():
        np.save(compact / f"{name}.npy", array, allow_pickle=False)
    meta = dict(names=names, num_frames=n, num_bins=len(clips), num_joints=29, library_sha256=digest, is_compact=True)
    (compact / "meta.json").write_text(json.dumps(meta) + "\n")
    selection = dict(library="lafan1_g1", clips=len(names), frames=n, intervals=len(clips),
                     ordered_names_sha256=hashlib.sha256("\n".join(names).encode()).hexdigest(), states_sha256=digest)
    (directory / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")


def pack(source, store):
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from xmimic.kin import Kinematics
    from xmimic.model import load_model
    from xmimic.motion import load_motion

    _, meta = load_model()
    feet = [meta["tracked_bodies"].index(f"{side}_ankle_roll_link") for side in ("left", "right")]
    motion = load_motion(str(source), Kinematics(meta), feet)
    store.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store.parent) as tmp:
        path = Path(tmp)
        write_store(motion, path)
        if store.exists():
            for new in path.rglob("*"):
                if new.is_file():
                    old = store / new.relative_to(path)
                    with new.open("rb") as a, old.open("rb") as b:
                        if hashlib.file_digest(a, "sha256").digest() != hashlib.file_digest(b, "sha256").digest():
                            raise ValueError(f"{old} differs. Choose a new output directory.")
        else:
            path.rename(store)
    print(f"Packed {len(motion.names)} motions with {motion.num_frames:,} frames in {store}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path("data/lafan1_g1"))
    parser.add_argument("store", type=Path, nargs="?", default=Path("data/lafan1_compact"))
    args = parser.parse_args()
    pack(args.source, args.store)
