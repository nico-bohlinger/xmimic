"""Build the compact training cache atomically, once, on a CPU machine."""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


def pack(store):
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from xmimic.compact_io import ARRAYS
    from xmimic.compact_motion import load_bones_store

    cache = store / "compact"
    if cache.exists():
        raise FileExistsError(f"Refusing to overwrite {cache}")
    with (store / "states.npy").open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    library = json.loads((store / "library.json").read_text())
    if checksum != library["states_sha256"]:
        raise ValueError("Motion array hash mismatch")
    motion = load_bones_store(str(store))
    if motion.num_frames != library["num_frames"] or motion.library_sha256 != checksum:
        raise ValueError("Manifest and compact data disagree")
    with tempfile.TemporaryDirectory(dir=store) as tmp:
        tmp = Path(tmp)
        for key in ARRAYS:
            np.save(tmp / f"{key}.npy", np.asarray(getattr(motion, key)), allow_pickle=False)
        meta = {f.name: getattr(motion, f.name) for f in dataclasses.fields(motion) if f.name not in ARRAYS}
        (tmp / "meta.json").write_text(json.dumps(meta) + "\n")
        tmp.rename(cache)
    print(f"Packed {len(motion.names):,} clips, {motion.num_frames:,} frames in {cache}")
    from xmimic import moment_kinds, postures
    if not (cache / "moments.npy").exists():
        moment_kinds.main(str(store))
    if not (cache / "postures.npy").exists():
        postures.main(str(store))
    if (store / "selection.json").is_file():
        try:
            from . import pass_tables
        except ImportError:
            import pass_tables
        for name, array in pass_tables.tables(store):
            pass_tables.save(store / name, array)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    pack(parser.parse_args().store)
