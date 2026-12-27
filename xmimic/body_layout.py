"""G1 point order, local offsets in metres, radii and mirror partners for training and evaluation."""

_SIDE = [
    ("ankle_roll_link", (x, y, -0.03), 0.005)
    for x, y in ((-0.05, 0.025), (-0.05, -0.025), (0.12, 0.03), (0.12, -0.03))
] + [
    ("knee_link", (0.02, 0.0, 0.0), 0.05),
    ("knee_link", (0.02, 0.0, -0.12), 0.04),
    ("hip_roll_link", (0.03, 0.0, -0.05), 0.07),
    ("shoulder_yaw_link", (0.0, 0.0, -0.05), 0.04),
    ("elbow_link", (0.0, 0.0, -0.01), 0.04),
    ("wrist_yaw_link", (0.03, 0.0, 0.0), 0.035),
]
_MIDDLE = [
    ("pelvis", (0.0, 0.0, -0.08), 0.06),
    ("torso_link", (0.03, 0.0, 0.18), 0.09),
    ("torso_link", (0.0, 0.0, 0.43), 0.09),
]
_N = len(_SIDE)
POINTS = 2 * _N + len(_MIDDLE)
PARTNER = (*range(_N, 2 * _N), *range(_N), *range(2 * _N, POINTS))


def point_layout(names):
    """Return (body index, local offset, radius) for left, right and central points in policy order."""
    names = list(names)
    pts = [(names.index("left_" + b), offset, r) for b, offset, r in _SIDE]
    pts += [(names.index("right_" + b), (x, -y, z), r) for b, (x, y, z), r in _SIDE]
    return pts + [(names.index(b), offset, r) for b, offset, r in _MIDDLE]
