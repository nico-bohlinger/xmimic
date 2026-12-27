"""python tests/test_brief_pass.py: --practice_real_min_steps and --practice_real_floor_tail, the plan of the pass only."""

import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

from xmimic.practice import Practice
from xmimic.real_pass import RealQueue


def plan_steps(kinds, cap=1000, minimum=0, tail=120, deep=False):
    # The first two clips are a mirrored pair. The last clip has no marked moment.
    first = np.arange(7, dtype=np.int32) * 500
    motion = NS(clip_start=first, clip_end=first + [399, 399, 130, 399, 399, 399, 399],
                names=['a', 'a_M', 'b', 'c', 'd', 'e', 'f'])
    moments = np.array([[1, 0, 40, 50], [1, 3, 60, 90], [4, 1, 100, 145], [4, 2, 0, 40],
                        [4, 4, 0, 60], [5, 5, 0, 95], [6, 4, 220, 245]], np.int32)
    if deep:
        moments = np.vstack((moments, np.array([[7, 3, 0, 0]], dtype=np.int32)))
    practice = Practice(motion, np.arange(7), moments=moments)
    cfg = NS(num_envs=2, real_kinds=lambda: kinds, practice_real_steps=cap,
             practice_real_min_steps=minimum, practice_real_floor_tail=tail, practice_real_part=1.0, practice_real_second='')
    xm = NS(sim=NS(practice=practice), cfg=cfg, layout=NS(dim=1, friction=slice(0, 1)))
    queue = RealQueue(xm, motion, None, np.array([0, 0, 2, 3, 4, 5, 6]))
    assert np.array_equal(practice.last_moment, [50, 145, 40, 90, 245, 95, 0])
    table = np.asarray(queue.table)
    ids = table[0][queue.place]
    assert np.array_equal(ids, queue.clips)
    return dict(zip(ids, table[1][queue.place] - first[ids]))


def test_one_per_pair_uses_longer_tail():
    assert plan_steps(()) == {0: 265, 2: 130, 3: 120, 4: 275, 5: 215}


def test_both_clips_keep_their_own_cutoffs():
    assert plan_steps((1, 4, 5)) == {0: 80, 1: 265, 2: 130, 3: 120, 4: 275, 5: 215}


def test_filter_and_clip_limits_still_apply():
    assert plan_steps((4,), 155) == {0: 80, 1: 155, 2: 130, 4: 155}


def test_short_and_deep():
    assert plan_steps((1, 4, 5), minimum=51) == {4: 275, 5: 215}
    assert plan_steps((1, 4, 5, 7), minimum=51, deep=True) == {3: 120, 4: 275, 5: 215}


def test_inclusive_duration_sums_disjoint_intervals():
    assert plan_steps((4,), minimum=87, tail=300) == {4: 360}


def test_default_does_not_extend_rises():
    assert plan_steps((), tail=30) == {0: 175, 2: 70, 3: 120, 4: 275, 5: 125}


def test_empty_pass_reports_why():
    with np.testing.assert_raises_regex(ValueError, 'No clips left'):
        plan_steps((4,), minimum=1000)


def test_cli():
    from xmimic.config import parse_args
    cfg = parse_args('--physics nabla --bones_store full --bones_curriculum 2 --practice_moments 0:0.3 --practice_real_at 750 --log_every 50 --practice_real_all 1 --practice_real_min_steps 51 --practice_real_floor_tail 120'.split())
    assert cfg.practice_real_min_steps == 51 and cfg.practice_real_floor_tail == 120
    with np.testing.assert_raises_regex(ValueError, 'need --practice_real_all'):
        parse_args(['--practice_real_min_steps', '51'])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name)
