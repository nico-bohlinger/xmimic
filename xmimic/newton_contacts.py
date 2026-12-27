"""--newton_contacts: contacts as in MimicNow's simulator (Newton 1.8 with MuJoCo Warp 3.15) in NablaEngine, which follows MuJoCo Warp 3.17.

They differ in three points:
1. Newton reduces every collision mesh to a convex hull of 64 vertices. The full hulls of the G1 have up to 5,583.
   tools/newton_hulls.py makes the same hulls from the meshes.
2. In Newton two meshes touch in one point, not in several.
3. In 3.15 a mesh touches the floor in its deepest vertex and in up to three more within 1 mm of that depth. In 3.17 it touches with
   the corners of the face that lies on the floor. The feet are spheres and the same in both.

load_model(newton_contacts=True) does the first two for every simulator. The third is a change of NablaEngine's CUDA text.
"""

import re

import mujoco
import numpy as np

from .model import ASSETS

HULLS = ASSETS / "assets" / "newton_hulls.npz"

# After plane_convex of MuJoCo Warp 3.15 (Apache-2.0).
FLOOR = """
// The contacts of a mesh with the floor as in MuJoCo Warp 3.15 (xmimic/newton_contacts.py). Four walks over the graph of the hull:
// to the deepest vertex a, to the farthest b from a, to the farthest c from the line ab and to the farthest d from ac and bc,
// all within 1 mm of the depth of a.
struct Floor315 {
  const float *vert;
  const int *edge, *id, *next;
  float o[3], n[3], a[3], b[3], ab[3], ac[3], bc[3], threshold;  // in the frame of the mesh: a point of the floor, its normal, ...
  __device__ static float dot(const float* x, const float* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }
  __device__ static void side(const float* n, const float* x, const float* y, float* r) {  // n x (x - y)
    const float d[3] = {x[0] - y[0], x[1] - y[1], x[2] - y[2]};
    r[0] = n[1] * d[2] - n[2] * d[1];
    r[1] = n[2] * d[0] - n[0] * d[2];
    r[2] = n[0] * d[1] - n[1] * d[0];
  }
  __device__ float score(int walk, int v) const {
    const float* x = vert + 3 * v;
    const float g[3] = {o[0] - x[0], o[1] - x[1], o[2] - x[2]}, depth = dot(g, n), off = depth > threshold ? 0.f : -1e6f;
    if (walk == 0) return depth;
    if (walk == 1) return depth > threshold ? depth : -1e6f;
    const float u[3] = {a[0] - x[0], a[1] - x[1], a[2] - x[2]};
    if (walk == 2) return dot(u, u) + off;
    if (walk == 3) return fabsf(dot(u, ab)) + off;
    const float w[3] = {b[0] - x[0], b[1] - x[1], b[2] - x[2]};
    return (fabsf(dot(u, ac)) + off) + (fabsf(dot(w, bc)) + off);
  }
  __device__ int climb(int walk, int at, float* top) const {
    float best = -1e6f;
    for (int prev = -1; prev != at;) {
      prev = at;
      for (int e = edge[prev]; next[e] >= 0; e++) {
        const float s = score(walk, id[next[e]]);
        if (s > best) { best = s; at = next[e]; }
      }
    }
    *top = best;
    return at;
  }
};
__device__ __noinline__ void floor315(const float* pp, const float* n, int mi, const float* p2, const float* R, float* dist, float* pos,
                                      int* vid) {
  Floor315 f;
  const int* gr = c_mgraph + c_mgadr[mi];
  const int nv = gr[0];
  f.vert = c_mvert + 3 * c_mvadr[mi]; f.edge = gr + 2; f.id = gr + 2 + nv; f.next = gr + 2 + 2 * nv; f.threshold = -1e6f;
  const float g[3] = {pp[0] - p2[0], pp[1] - p2[1], pp[2] - p2[2]};
  for (int k = 0; k < 3; k++) {
    f.n[k] = R[k] * n[0] + R[3 + k] * n[1] + R[6 + k] * n[2];
    f.o[k] = R[k] * g[0] + R[3 + k] * g[1] + R[6 + k] * g[2];
  }
  for (int k = 0; k < 4; k++) { dist[k] = 1e10f; vid[k] = -1; }
  for (int k = 0; k < 12; k++) pos[k] = 0.f;
  float top;
  int ind[4], at = f.climb(0, 0, &top);
  if (top < 0.f) return;  // the deepest vertex is above the floor
  f.threshold = top - 1e-3f > 0.f ? top - 1e-3f : 0.f;
  at = f.climb(1, at, &top); ind[0] = f.id[at];
  for (int k = 0; k < 3; k++) f.a[k] = f.vert[3 * ind[0] + k];
  at = f.climb(2, at, &top); ind[1] = f.id[at];
  for (int k = 0; k < 3; k++) f.b[k] = f.vert[3 * ind[1] + k];
  Floor315::side(f.n, f.a, f.b, f.ab);
  at = f.climb(3, at, &top); ind[2] = f.id[at];
  const float* c = f.vert + 3 * ind[2];
  Floor315::side(f.n, f.a, c, f.ac);
  Floor315::side(f.n, f.b, c, f.bc);
  at = f.climb(4, at, &top); ind[3] = f.id[at];
  for (int i = 0; i < 4; i++) {
    bool twice = false;
    for (int j = 0; j < i; j++) twice = twice || ind[j] == ind[i];
    if (twice) continue;
    const float* x = f.vert + 3 * ind[i];
    const float u[3] = {x[0] - f.o[0], x[1] - f.o[1], x[2] - f.o[2]};
    dist[i] = Floor315::dot(u, f.n);
    vid[i] = ind[i];
    for (int k = 0; k < 3; k++)
      pos[3 * i + k] = p2[k] + (R[3 * k] * x[0] + R[3 * k + 1] * x[1] + R[3 * k + 2] * x[2]) - .5f * dist[i] * n[k];
  }
}
"""
# The function goes in front of NablaEngine's own floor contacts and is called at their start instead of them.
HEAD = "// the forward's and the replay's single copy (over RF): dist[4], pos[12] as floats\n"
START = "  quat2mat(q2, R2);\n"
BODY = "  RF P[3], N[3], X[3], R[9], D[4], Q[12];\n"


def scene(xml: str) -> str:
    """The scene with Newton's hulls and one contact per pair of meshes."""
    if not HULLS.is_file():
        raise FileNotFoundError(f"{HULLS} not found: run python tools/newton_hulls.py")
    hulls = np.load(HULLS)

    def mesh(tag):
        if tag[1] not in hulls:  # a mesh that is only drawn
            return tag[0]
        return f'<mesh name="robot/{tag[1]}" maxhullvert="64" vertex="{" ".join(repr(float(x)) for x in hulls[tag[1]].ravel())}" />'

    xml = re.sub(r'<mesh name="robot/([^"]+)"[^>]*/>', mesh, xml)
    return xml.replace("</mujoco>", '  <option><flag multiccd="disable"/></option>\n</mujoco>', 1)


def used(m: mujoco.MjModel) -> bool:
    """Was the model loaded with these contacts? Its flag for one contact per pair of meshes tells."""
    return bool(m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_MULTICCD)


def install():
    """Puts the floor contacts of 3.15 into NablaEngine's CUDA text (once per process, before the library is built)."""
    from nablaengine import jax_ffi

    if getattr(jax_ffi, "_newton_floor", False):
        return
    stock = jax_ffi.library_sources

    def library_sources(*args, **kw):
        out = stock(*args, **kw)
        units = out["units"] if isinstance(out, dict) else out[0]
        found = [u for u, text in units.items() if HEAD in text and START + BODY in text]
        if not found:
            raise RuntimeError("newton_contacts: the floor contact of a mesh was not found in the generated units (NablaEngine changed)")
        for u in found:
            call = START + "  floor315(pp, n, mi, p2, R2, dist, pos, vid);\n  return;\n" + BODY
            units[u] = units[u].replace(HEAD, FLOOR + HEAD, 1).replace(START + BODY, call, 1)
        print(f"newton_contacts: floor contacts of MuJoCo Warp 3.15 in {len(found)} units", flush=True)
        return out

    jax_ffi.library_sources = library_sources
    jax_ffi._newton_floor = True
