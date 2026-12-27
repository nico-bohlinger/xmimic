"""Cheap checks on the already loaded data, before the first training update."""
import hashlib
import json
import re
from pathlib import Path

CLIPS, SEGMENTS = 129_514, 1_007_534
INDICES = "afd768012cddc6dfddbe5b0128e81906b166ff0e9b097aa749d502fb851eabbb"
NAMES = "40b301ba24d1343e24b06fdf1e7ae5c8dffe5462ac29ceb837988ed2b2246ced"
FRAMES = 47_333_530


def check_training_store(cfg, motion):
    if cfg.bones_clip_list or cfg.bones_limit:
        raise ValueError("BONES-SEED requires the complete paper selection")
    path = Path(cfg.bones_store) / "selection.json"
    if not path.is_file():
        raise ValueError("Run tools/author_mask.py to verify this store before training")
    report = json.loads(path.read_bytes())
    names = hashlib.sha256("\n".join(motion.names).encode()).hexdigest()
    if report.get("library") == "lafan1_g1":
        fields = ("clips", "frames", "intervals", "ordered_names_sha256", "states_sha256")
        actual = (len(motion.names), motion.num_frames, motion.num_bins, names, motion.library_sha256)
        if (not isinstance(motion.library_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", motion.library_sha256)
                or actual != tuple(report.get(k) for k in fields)):
            raise ValueError("The packed LAFAN1 store does not match its selection.json")
        return
    if (len(motion.names), motion.num_frames, motion.num_bins, names) != (CLIPS, FRAMES, SEGMENTS, NAMES):
        raise ValueError("Motion count, duration or order differs from MimicNow")
    if (report["mask_sha256"] != INDICES or report["ordered_names_sha256"] != NAMES
            or not motion.library_sha256 or motion.library_sha256 != report["states_sha256"]):
        raise ValueError("Training data does not match the verified selection")
