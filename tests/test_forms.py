"""CPU check of the six release --form presets and compact/moments.npy fallback."""

import os
import sys
from unittest.mock import patch

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train
from xmimic.config import SIM2REAL_DEFAULTS, parse_args
from xmimic.practice_multi import load_moment_starts
from xmimic.real_pass_multi import _moment_stops_from_compact, moment_clip_stops


def _expand(name, extra=()):
    with patch.dict(os.environ, {}, clear=False):
        for k in list(os.environ):
            if k.startswith(("XMIMIC_", "XMK_")) or k in ("XLA_FLAGS", "XLA_PYTHON_CLIENT_MEM_FRACTION"):
                os.environ.pop(k, None)
        argv = train.form(["--form", name, *extra])
        cfg = parse_args(argv)
        env = {k: v for k, v in os.environ.items() if k.startswith(("XMIMIC_", "XMK_")) or k in ("XLA_FLAGS", "XLA_PYTHON_CLIENT_MEM_FRACTION")}
    return cfg, env


def test_release_presets_exact_and_no_legacy():
    expected = {"bones1", "bones4", "lafan1", "lafan4"}
    assert set(train.FORMS) == expected, f"unexpected FORMS: {sorted(train.FORMS)}"

    b1, e1 = _expand("bones1", ["--bones_store", "/tmp/store"])
    assert b1.layout == "1GPU" and b1.bones_curriculum == 2 and b1.iterations == 1150 and b1.ckpt_every == 50
    assert b1.full_sc == 1 and b1.newton_contacts == 1 and b1.joint_torque_limit == 1
    assert b1.practice_moment_path == "" and b1.wm_screen_path == "" and b1.bones_store == "/tmp/store"
    assert e1["XMIMIC_SAVE_READY"] == "1" and e1["XMIMIC_AOT_CACHE"] == "1" and e1["XMIMIC_XLA_DESC"] == "auto"

    b4, e4 = _expand("bones4", ["--bones_store", "/tmp/store"])
    assert b4.layout == "AWLL" and b4.bones_curriculum == 2 and b4.iterations == 1800 and b4.ckpt_every == 1800
    assert b4.num_envs == 15360 and b4.buffer_steps == 107 and b4.horizon == 40
    assert b4.practice_moment_path == "" and b4.wm_screen_path == "" and b4.bones_store == "/tmp/store"
    assert e4["XMIMIC_PAIR"] == "1" and e4["XMIMIC_PAIR_SERIAL"] == "0" and e4["XMIMIC_CRIT_DEV"] == "1,1"
    assert e4["XMIMIC_AOT_CACHE"] == "1" and e4["XMIMIC_XLA_DESC"] == "none"

    l1, le1 = _expand("lafan1")
    assert l1.layout == "1GPU" and l1.bones_curriculum == 0 and l1.iterations == 600 and l1.free_share == 0.1 and l1.bones_store == "data/lafan1_compact"
    assert l1.leg_gap_w == 0.0 and l1.body_gap_w == 0.0 and l1.body_gap_lead == 0.0 and l1.p_init_gap == 0.0
    assert le1["XLA_FLAGS"] == "--xla_disable_hlo_passes=triton-softmax-rewriter"

    l4, le4 = _expand("lafan4")
    assert l4.layout == "AWLL" and l4.bones_curriculum == 0 and l4.iterations == 600 and l4.horizon == 24 and l4.bones_store == "data/lafan1_compact"
    assert l4.leg_gap_w == 0.0 and l4.body_gap_w == 0.0 and l4.p_init_gap == 0.0
    assert le4["XMIMIC_TEST_ACT_AOT"] == "1" and le4["XMIMIC_XLA_DESC"] == "none"

    sc, _ = _expand("lafan1", ["--sim2real", "1"])
    for k, v in SIM2REAL_DEFAULTS.items():
        assert getattr(sc, k) == v, f"field {k}: got {getattr(sc, k)!r}, expected {v!r}"

    ov, _ = _expand("lafan1", ["--iterations", "100", "--ckpt_every", "0"])
    assert ov.iterations == 100 and ov.ckpt_every == 0


def test_compact_moments_fallback_ignores_kind7(tmp_path=None):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cs = np.array([0, 20], dtype=np.int64)
        ce = np.array([19, 39], dtype=np.int64)
        kinds = np.zeros(40, dtype=np.uint8)
        kinds[5:8] = 2
        kinds[25:28] = 6
        rows = np.array([[2, 0, 5, 7], [6, 1, 5, 7], [7, 0, 0, 0]], dtype=np.int32)
        pk, pm = os.path.join(td, "kinds.npy"), os.path.join(td, "moments.npy")
        np.save(pk, kinds)
        np.save(pm, rows)
        w = [10, 6, 18, 29, 1, 15]
        a1, s1, c1 = load_moment_starts(pk, cs, ce, w, num_frames=40, cache_mode="off")
        a2, s2, c2 = load_moment_starts(pm, cs, ce, w, num_frames=40, cache_mode="off")
        assert np.array_equal(a1, a2) and np.array_equal(s1, s2) and np.array_equal(c1, c2)
        cl1, st1 = moment_clip_stops(kinds, cs, ce, max_steps=100, tail=5)
        cl2, st2 = _moment_stops_from_compact(rows, cs, ce, max_steps=100, tail=5)
        assert np.array_equal(cl1, cl2) and np.array_equal(st1, st2)


if __name__ == "__main__":
    test_release_presets_exact_and_no_legacy()
    test_compact_moments_fallback_ignores_kind7()
    print("PASS test_forms")
