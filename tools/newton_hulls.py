"""Make the collision hulls of --newton_contacts from the G1 meshes: python tools/newton_hulls.py

MimicNow's simulator (Newton) reduces every collision mesh to a convex hull of at most 64 vertices. It calls scipy's ConvexHull with the
qhull options "Qt TA60": a first simplex of four vertices and 60 more. This script does the same with the STL files in
assets/g1/assets/meshes (tools/download_data.sh) and writes assets/g1/assets/newton_hulls.npz. It needs nothing from Newton.

Which 60 vertices qhull adds depends on the order of the points. The order here is that of the file, each point at its first appearance.
With it all 24 hulls are the ones that Newton 1.8 holds, bit for bit. The script checks this with a hash.
"""

import hashlib
import re
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

G1 = Path(__file__).resolve().parents[1] / "assets" / "g1"
OUT = G1 / "assets" / "newton_hulls.npz"
SHA256 = "0da54a23d42806e7ad4c0a0499bfd8b435d9667958d89ae829909e8b411c90b2"  # of the hulls in Newton 1.8


def points(path: Path) -> np.ndarray:
    """The different corners of a binary STL file, in the order of their first appearance."""
    raw = path.read_bytes()
    triangle = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    corners = np.frombuffer(raw, triangle, count=int.from_bytes(raw[80:84], "little"), offset=84)["corners"].reshape(-1, 3)
    return corners[np.sort(np.unique(corners, axis=0, return_index=True)[1])]


def hulls() -> dict[str, np.ndarray]:
    """{mesh: hull vertices (64, 3) float32} of the meshes that collide: all geoms of the scene but the visual ones (group 1)."""
    tags = re.findall(r"<geom\b[^>]*/>", (G1 / "scene.xml").read_text())
    names = {re.search(r'mesh="robot/([^"]+)"', t)[1] for t in tags if "mesh=" in t and 'group="1"' not in t}
    out = {}
    for name in sorted(names):
        p = points(G1 / "assets" / "meshes" / f"{name}.STL")
        out[name] = p[np.unique(ConvexHull(p.astype(np.float64), qhull_options="Qt TA60").simplices)]
    return out


def sha256(h: dict[str, np.ndarray]) -> str:
    return hashlib.sha256(b"".join(k.encode() + np.ascontiguousarray(h[k], "<f4").tobytes() for k in sorted(h))).hexdigest()


if __name__ == "__main__":
    h = hulls()
    np.savez(OUT, **h)
    print(f"{OUT}: {len(h)} hulls, at most {max(map(len, h.values()))} vertices")
    if sha256(h) != SHA256:
        raise SystemExit("WARNING: these are not the hulls of Newton 1.8 (other meshes or another version of qhull?)")
    print("the same as in Newton 1.8")
