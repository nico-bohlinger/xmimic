"""Marks the moments of a dataset at which policies fall most, from the reference motion alone.

    python -m xmimic.moment_kinds STORE     writes STORE/compact/moments.npy for --practice_moments (once per dataset, on the CPU)
"""

import multiprocessing
import os
import sys

import numpy as np

KINDS = ("in the air", "pelvis up or down by .25 m", "on one foot for .5 s", "hands, knees or trunk on the floor", "pelvis below .5 m", "turning faster than 3 rad/s", "the clip starts inside the floor")
FALLS = (1 / 7,) * 7  # every kind of moment gets the same share of the starts before moments: nothing here is fitted to our own falls
ON_FLOOR = 3  # index of the kind whose stretches are long and whose falls come at their end
LOW = 4  # index of the kind near the floor; both kinds go on for --practice_moment_tail steps more
DEEP = 0.12  # metres: from this depth on the floor throws the robot up at 2.2 m/s (floor.py), so by 2.2^2 / 2g = .25 m, the height error that counts as a fall
NEAR = 0.1  # metres: every kind asks only whether a part is higher or lower than 3 or 5 cm, so greater heights need not be exact
STEP, WINDOW = 5, 9  # one pose every 5 frames (.1 s at 50 Hz); a kind counts for a frame when it occurs in the 9 poses (.8 s) up to it


def sides(floor, body_names):
    """For every surface point 0 on the left foot, 1 on the right foot, 2 on the rest of the robot and -1 where it is left out. floor: xmimic.floor.Floor; body_names: meta["kin_body_names"]."""
    name = [body_names[b] for b in floor.body]
    side = np.array([0 if "left_ankle" in n else 1 if "right_ankle" in n else 2 for n in name])
    side[np.array(["knee" in n for n in name]) & (floor.point[:, 2] < -0.15)] = -1  # the shin ends 3 cm above the sole, so its lower half is left out
    return side


def lowest_points(floor, side):
    """Returns the function ``lowest(p, R, q)``, which gives the height of the lowest point of every side above the ground, (poses, sides).
    Heights up to NEAR are exact. For a side that is higher, the function returns some height above NEAR or infinity."""
    kin, parts = floor.kin, [[] for _ in floor.kin.parent]
    for b, k in sorted(set(zip(floor.body.tolist(), side.tolist()))):
        own = (floor.body == b) & (side == k)
        x, radius = floor.point[own], floor.radius[own]
        centre = (x.min(0) + x.max(0)) / 2
        if k >= 0:
            parts[b].append((k, x, radius[:, None], centre, (np.linalg.norm(x - centre, axis=1) + radius).max()))  # centre and radius of a ball around all points

    def along(r, v):
        return r[0] * v[0] + r[1] * v[1] + r[2] * v[2]

    def lowest(p, R, q):
        out, row, height = np.full((side.max() + 1, len(p)), np.inf, np.float32), [], []  # row and height hold the last row of every body's rotation matrix and the height of its origin
        for b, parent in enumerate(kin.parent):
            if parent < 0:
                r, z = R[:, 2].T.astype(np.float32), p[:, 2]
            else:  # Kinematics.forward for these two
                z = height[parent] + along(row[parent], kin.off_p[b])
                x, y, w = (along(row[parent], v) for v in kin.off_R[b].T)
                a, angle = kin.axes[b], q[:, kin.joint_idx[b]].astype(np.float32)
                c, s = np.cos(angle), np.sin(angle)
                d = (1 - c) * along((x, y, w), a)
                r = c * x + s * (y * a[2] - w * a[1]) + d * a[0], c * y + s * (w * a[0] - x * a[2]) + d * a[1], c * w + s * (x * a[1] - y * a[0]) + d * a[2]
            row.append(r), height.append(z)
            for k, x, radius, centre, reach in parts[b]:
                near = np.flatnonzero(z + along(r, centre) - reach < NEAR)  # the points themselves only for these poses
                for i in np.split(near, range(512, len(near), 512)):  # small enough for the processor's cache
                    out[k, i] = np.minimum(out[k, i], z[i] + (x @ np.stack([v[i] for v in r]) - radius).min(0))
        return out.T

    return lowest


def moment_kinds(lowest, p, R, turn, q, start, end):
    """0 for none, 1 to 6 for the first of KINDS that fits, for every frame. The last kind belongs to whole clips (starts_inside).

    p (n, 3), R (n, 3, 3): pelvis; turn (n,): its turning speed about the vertical axis; q (n, joints); start, end: first and last frame of every clip.
    lowest(p, R, q): height above the floor of the lowest point of the left foot, the right foot and the rest of the robot, (m, 3)."""
    count = (end - start) // STEP + 1
    first = np.repeat(np.cumsum(count) - count, count)  # the first pose of each pose's clip
    i = np.arange(len(first))
    frame = np.repeat(start, count) + STEP * (i - first)
    left, right, rest = lowest(p[frame], R[frame], q[frame]).T
    z = p[frame, 2]

    def seen(y, poses=WINDOW):  # y holds in at least one of the last poses of the same clip
        c = np.concatenate(([0], np.cumsum(y)))
        return c[i + 1] > c[np.maximum(i + 1 - poses, first)]

    def lasts(y, poses):  # y has held for this many poses in a row, all inside the window
        c = np.concatenate(([0], np.cumsum(y)))
        return seen((i + 1 - poses >= first) & (c[i + 1] - c[np.maximum(i + 1 - poses, 0)] == poses), WINDOW - poses + 1)

    past = np.stack([z[np.maximum(i - k, first)] for k in range(WINDOW)])
    one_foot = ((left < 0.03) & (right > 0.05) | (right < 0.03) & (left > 0.05)) & (rest >= 0.03)
    found = (lasts(np.minimum(np.minimum(left, right), rest) > 0.05, 2), past.max(0) - past.min(0) > 0.25, lasts(one_foot, 6), seen(rest < 0.03), seen(z < 0.5), seen(np.abs(turn[frame]) > 3))
    kind = np.select(found, range(1, 7), 0).astype(np.uint8)
    n = np.append(np.diff(frame), 0)
    n = np.where(i == np.repeat(np.cumsum(count) - 1, count), np.repeat(end, count) - frame + 1, n)  # a pose stands for the frames up to the next one
    return np.repeat(kind, n)


def stretches(kind, start, end):
    """Rows (kind, clip, first step, last step) of the stretches of frames with the same kind inside a clip, sorted by kind. kind: per frame, as from moment_kinds."""
    clip = np.repeat(np.arange(len(start)), end - start + 1)
    new = np.flatnonzero(np.r_[True, (np.diff(kind.astype(np.int16)) != 0) | (np.diff(clip) != 0)])
    last = np.append(new[1:], len(kind)) - 1
    rows = np.stack((kind[new], clip[new], new - start[clip[new]], last - start[clip[new]]), 1).astype(np.int32)
    rows = rows[rows[:, 0] > 0]
    return rows[np.argsort(rows[:, 0], kind="stable")]


def starts_inside(depth):
    """Rows as from ``stretches`` for the clips whose first frame lies more than DEEP inside the floor. depth: of the first frame of every clip.
    The robot is thrown up at once, so the moment is step 0. No step lies before it, so these starts are exactly on the first frame."""
    clip = np.flatnonzero(depth > DEEP)
    return np.stack((np.full_like(clip, len(KINDS)), clip, 0 * clip, 0 * clip), 1).astype(np.int32)


def main(store, clips_at_once: int = 500, processes: int = 16):
    from .floor import Floor
    from .kin import Kinematics
    from .model import load_model

    d = os.path.join(store, "compact")
    start, end = (np.load(os.path.join(d, f"clip_{k}.npy")).astype(np.int64) for k in ("start", "end"))
    P, X = (np.load(os.path.join(d, k), mmap_mode="r") for k in ("root_p.npy", "rest_fp16.npy"))
    model, meta = load_model()
    floor = Floor(model, meta, Kinematics(meta))
    side = sides(floor, meta["kin_body_names"])
    lowest, lowest_of_all = lowest_points(floor, side), lowest_points(floor, 0 * side)

    global piece  # the processes find it by its name

    def piece(i):  # the rows of the next motions and the depth of their first frames
        a, b = start[i : i + clips_at_once], end[i : i + clips_at_once]
        f = slice(a[0], b[-1] + 1)
        p, x = P[f], X[f]
        a, b = a - a[0], b - a[0]
        R, q = x[:, :9].reshape(-1, 3, 3), x[:, 15:44]  # then linear and angular velocity (3 + 3) and the joint angles (29)
        own = stretches(moment_kinds(lowest, p, R, x[:, 14], q, a, b), a, b)
        own[:, 1] += i
        return own, -lowest_of_all(p[a], R[a], q[a])[:, 0]

    with multiprocessing.get_context("fork").Pool(processes) as pool:  # copies of this process, in which JAX is imported but not started
        rows, depth = zip(*pool.map(piece, range(0, len(start), clips_at_once), chunksize=1))
    rows = np.concatenate(rows + (starts_inside(np.concatenate(depth)),))
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    with open(os.path.join(d, "moments.npy"), "xb") as f:  # never over an existing list
        np.save(f, rows)
    for k, name in enumerate(KINDS, 1):
        own = rows[rows[:, 0] == k]
        print(f"{name}: {(own[:, 3] - own[:, 2] + 1).sum() / (end[-1] + 1):.2%} of the frames in {len(own)} stretches")


if __name__ == "__main__":
    main(sys.argv[1])
