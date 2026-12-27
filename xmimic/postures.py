"""Lists which motions of a dataset take which postures, so that starts can be spread evenly over postures instead of over time.

    python -m xmimic.postures STORE     writes STORE/compact/postures.npy for --practice_postures (once per dataset, on the CPU)

A posture is the direction of gravity seen from the pelvis (the nearest of 32 directions) and the height of the pelvis (four ranges). Nearly all of a dataset is upright.
Lying, rolling and flipping fill most of the other postures with a handful of motions each, which a uniform draw reaches too rarely to learn them at all.
"""

import os
import sys

import numpy as np

DIRECTIONS, HEIGHTS, STEP = 32, (0.2, 0.4, 0.6), 5  # one pose every 5 frames is looked at
POSTURES = DIRECTIONS * (len(HEIGHTS) + 1)
FEWEST, MOST = 8, 0.04  # a posture counts when 8 clips or more take it, and at most this share of the library: the uniform draw covers the others


def posture(down, height):
    """1 to POSTURES for every pose. ``down`` (n, 3): the vertical axis in the frame of the pelvis; ``height`` (n,): of the pelvis above the floor."""
    k = np.arange(DIRECTIONS)  # a Fibonacci lattice: directions spread evenly over the sphere
    polar, around = np.arccos(1 - 2 * (k + 0.5) / DIRECTIONS), np.pi * (1 + 5**0.5) * k
    axes = np.stack((np.cos(around) * np.sin(polar), np.sin(around) * np.sin(polar), np.cos(polar)), 1).astype(np.float32)
    return 1 + np.argmax(down @ axes.T, 1) * (len(HEIGHTS) + 1) + np.digitize(height, HEIGHTS)


def visits(kind, clip, step, length):
    """Rows (posture, clip, first step, last step): the longest visit of every clip to every posture that counts, sorted by posture.
    ``kind``, ``clip``, ``step``: of poses STEP frames apart, clip after clip; ``length``: the last step of every clip."""
    new = np.flatnonzero(np.r_[True, (np.diff(kind) != 0) | (np.diff(clip) != 0)])
    end = np.append(new[1:], len(kind)) - 1
    rows = np.stack((kind[new], clip[new], step[new], np.minimum(step[end] + STEP - 1, length[clip[new]])), 1)
    rows = rows[np.lexsort((rows[:, 2] - rows[:, 3], rows[:, 1], rows[:, 0]))]  # the longest first
    rows = rows[np.r_[True, (np.diff(rows[:, 0]) != 0) | (np.diff(rows[:, 1]) != 0)]]
    clips = np.bincount(rows[:, 0], minlength=POSTURES + 1)
    return rows[((clips >= FEWEST) & (clips <= MOST * len(length)))[rows[:, 0]]].astype(np.int32)


def main(store, clips_at_once: int = 500):
    d = os.path.join(store, "compact")
    start, end = (np.load(os.path.join(d, f"clip_{k}.npy")).astype(np.int64) for k in ("start", "end"))
    P, X = (np.load(os.path.join(d, k), mmap_mode="r") for k in ("root_p.npy", "rest_fp16.npy"))
    count = (end - start) // STEP + 1
    clip = np.repeat(np.arange(len(start)), count)
    step = STEP * (np.arange(len(clip)) - np.repeat(np.cumsum(count) - count, count))
    frame, kind = start[clip] + step, np.empty(len(clip), np.int64)
    for i in range(0, len(start), clips_at_once):
        here = slice(*np.searchsorted(clip, (i, i + clips_at_once)))
        kind[here] = posture(X[frame[here], 6:9].astype(np.float32), P[frame[here], 2])  # the last row of the pelvis' rotation matrix
    rows = visits(kind, clip, step, end - start)
    with open(os.path.join(d, "postures.npy"), "xb") as f:  # never over an existing list
        np.save(f, rows)
    print(f"{len(rows)} visits of {len(np.unique(rows[:, 1]))} clips to {len(np.unique(rows[:, 0]))} postures")


if __name__ == "__main__":
    main(sys.argv[1])
