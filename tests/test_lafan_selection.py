"""Small synthetic fixtures for the LAFAN1 packing path, independent of MuJoCo, JAX and motion files."""
import hashlib
import json
from types import SimpleNamespace
import pytest
from xmimic.bones_benchmark import check_training_store


@pytest.fixture
def store(tmp_path):
    cfg = SimpleNamespace(bones_store=tmp_path, bones_limit=0, bones_clip_list="")
    motion = SimpleNamespace(names=("sample_p00000", "sample_p00350"), num_frames=950, num_bins=19,
                             library_sha256="b" * 64)
    marker = dict(library="lafan1_g1", clips=2, frames=950, intervals=19,
                  ordered_names_sha256=hashlib.sha256("\n".join(motion.names).encode()).hexdigest(),
                  states_sha256=motion.library_sha256)
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(marker))
    check_training_store(cfg, motion)
    return cfg, motion, path, marker


@pytest.mark.parametrize("key, value", [
    ("names", ("sample_p00350", "sample_p00000")), ("num_frames", 949),
    ("num_bins", 20), ("library_sha256", "a" * 64),
])
def test_changed_motion(store, key, value):
    cfg, motion, _, _ = store
    setattr(motion, key, value)
    with pytest.raises(ValueError):
        check_training_store(cfg, motion)


@pytest.mark.parametrize("field, value", [("bones_limit", 1), ("bones_clip_list", "some.txt")])
def test_no_filter(store, field, value):
    cfg, motion, _, _ = store
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        check_training_store(cfg, motion)


@pytest.mark.parametrize("key", ["clips", "frames", "intervals", "ordered_names_sha256", "states_sha256"])
def test_incomplete_report(store, key):
    cfg, motion, path, marker = store
    del marker[key]
    path.write_text(json.dumps(marker))
    with pytest.raises(ValueError):
        check_training_store(cfg, motion)


@pytest.mark.parametrize("bad", [None, "", "b" * 63, "g" * 64])
def test_invalid_fingerprint_in_both_files(store, bad):
    cfg, motion, path, marker = store
    motion.library_sha256 = marker["states_sha256"] = bad
    path.write_text(json.dumps(marker))
    with pytest.raises(ValueError):
        check_training_store(cfg, motion)
