"""Faster NablaEngine physics for the training simulator. The physics stays NablaEngine's.

``--nabla_hull 1``: start tables for the plane-versus-mesh hull walk. READ in NablaEngine 1.0.5's generated forward unit
(CV_PLANE = plane_mesh_mj -> msh_plane -> msh_plane_t<RF>, MuJoCo Warp 3.17's plane_convex): a plane pair has no bound test,
so each of the 24 mesh-versus-floor pairs of every world walks its hull graph from local vertex 0 in every substep (the
hulls have hundreds to thousands of vertices, a chain of dependent memory reads in one thread). With the tables every
collision mesh gets a cube map (32 x 32 cells per face) of start vertices: the exact deepest hull vertex for the direction
of each cell centre. The walk starts there and runs the SAME steps to the same end: on a convex hull every walk ends at a
vertex of largest support. Only where two vertices tie (or the hull graph has a second local end) the walk can end at the
other vertex. MEASURED on one L40S, 4096 worlds, 10 control steps from reset-like states: the end state is bitwise the
stock build's in 4094 of 4096 worlds, 1.83 -> 1.44 ms per control step (16 x 16 cells).

``--nabla_defer 0``: build the forward with -DCV_DEFER=0 (NablaEngine's own switch, bitwise the same results): the mesh
pairs are computed inside k_pre, two kernel launches per substep instead of four. It pays only with the start tables
(1.44 -> 1.33 ms, 1.31 ms with 32 x 32 cells, without the tables 1.83 -> 1.79 ms and slower on fallen robots).

``--nabla_defs A=1,B=2``: more -D options for the forward unit (NablaEngine's compile switches, docs/configuration.md).
MEASURED on one H200 with both switches above: SPLIT_POST_MINB=16 (k_post fitted to 16 worlds per SM) 1.82 -> 1.72 ms at 4096
worlds, bitwise the same end states. On L40S it gives nothing (1.345 against 1.334).

The module edits the generated CUDA text through nablaengine.jax_ffi.library_sources before the library is built. The
library's cache key covers the text and the options, so each switch set is its own cached library (one build of about a
minute). An anchor that is not found raises: a newer NablaEngine needs a look at this file.
"""
import os
import re

import numpy as np

_CFG = {"hull": int(os.environ.get("XMIMIC_NABLA_HULL", "0")), "defer": int(os.environ.get("XMIMIC_NABLA_DEFER", "1")),
        "defs": os.environ.get("XMIMIC_NABLA_DEFS", ""), "between": 0}

R = int(os.environ.get("XMIMIC_NABLA_HULL_R", "32"))  # cells per edge of a cube face
ANCHOR_DECL = "DKC int c_mgraph["
# the forward's own plane-versus-mesh function (model_hooks.plane_mesh_hooks: msh_plane_t over RF, MuJoCo Warp 3.17's plane_convex)
WALK2_OLD = "    int prev = -1, imax = 0;\n    msh_vert<T>(va + gr[vert_globalid], v);\n    maxs = msh_dot(ld, v);\n"
WALK2_NEW = ("    int prev = -1, imax = xs_start(mi, xs_val(ld[0]), xs_val(ld[1]), xs_val(ld[2]));  // TRACK-PHYSICS: start table\n"
             "    msh_vert<T>(va + gr[vert_globalid + imax], v);\n    maxs = msh_dot(ld, v);\n")


def cube_dirs(r):
    """Cell centres of the cube map, in the order of the device index (face, iu, iv)."""
    c = (np.arange(r) + 0.5) / r * 2.0 - 1.0
    u, v = np.meshgrid(c, c, indexing="ij")
    one = np.ones_like(u)
    faces = [np.stack([one, u, v], -1), np.stack([-one, u, v], -1), np.stack([u, one, v], -1), np.stack([u, -one, v], -1),
             np.stack([u, v, one], -1), np.stack([u, v, -one], -1)]
    return np.stack(faces, 0).reshape(-1, 3)


def tables(model):
    from nablaengine.forest_engine import step
    from nablaengine.g1_engine.mesh_tables import mesh_tables

    mt = mesh_tables(model, step.collision_geoms(model))
    if mt is None:
        return None
    t = mt["arrays"]
    graph, vert = np.asarray(t["c_mgraph"], np.int64), np.asarray(t["c_mvert"], np.float64).reshape(-1, 3)
    dirs = cube_dirs(R)
    out, stats = [], []
    for i, ga in enumerate(t["c_mgadr"]):
        if ga < 0:
            out.append(np.zeros(len(dirs), np.int64))
            stats.append((i, int(t["c_mvnum"][i]), 0))
            continue
        nv = int(graph[ga])
        gid = graph[ga + 2 + nv: ga + 2 + 2 * nv]  # the hull vertices in the order of the graph's local index
        hull = vert[int(t["c_mvadr"][i]) + gid]
        out.append(np.argmax(dirs @ hull.T, axis=1))
        stats.append((i, int(t["c_mvnum"][i]), nv))
    return np.concatenate(out), len(t["c_mgadr"]), stats


def device_text(tab, nm):
    cells = 6 * R * R
    typ = "short" if tab.max() < 32768 else "int"
    rows = ",\n".join(",".join(str(int(x)) for x in tab[k:k + 64]) for k in range(0, len(tab), 64))
    return f"""
// TRACK-PHYSICS start tables of the plane-versus-mesh hull walk (xmimic/nabla_fast.py): per mesh a cube map of {R} x {R} cells per face,
// each cell the graph-local index of the deepest hull vertex for the direction of its centre
__device__ const {typ} xs_tab[{nm * cells}] = {{
{rows}
}};
__device__ __forceinline__ float xs_val(float x) {{ return x; }}
template <class T> __device__ __forceinline__ float xs_val(const T& x) {{ return x.v; }}
__device__ __forceinline__ int xs_start(int mesh, float dx, float dy, float dz) {{  // (dx, dy, dz): the search direction
  const float ax = fabsf(dx), ay = fabsf(dy), az = fabsf(dz);
  float u, v;
  int face;
  if (ax >= ay && ax >= az) {{ face = dx > 0.f ? 0 : 1; u = dy / ax; v = dz / ax; }}
  else if (ay >= az) {{ face = dy > 0.f ? 2 : 3; u = dx / ay; v = dz / ay; }}
  else {{ face = dz > 0.f ? 4 : 5; u = dx / az; v = dy / az; }}
  int iu = (int)((0.5f * u + 0.5f) * {R}.f), iv = (int)((0.5f * v + 0.5f) * {R}.f);
  iu = iu < 0 ? 0 : (iu > {R - 1} ? {R - 1} : iu);
  iv = iv < 0 ? 0 : (iv > {R - 1} ? {R - 1} : iv);
  return (int)xs_tab[mesh * {cells} + (face * {R} + iu) * {R} + iv];
}}
"""


def patch_hull(units, model):
    """Insert the tables and the start lookup into every generated unit that holds the forward's plane-versus-mesh walk."""
    r = tables(model)
    if r is None:
        return 0
    tab, nm, _ = r
    text = device_text(tab, nm)
    n = 0
    for u in sorted(units):
        s = units[u]
        if ANCHOR_DECL not in s or WALK2_OLD not in s:
            continue
        e = s.index("\n", s.index(ANCHOR_DECL)) + 1
        s = s[:e] + text + s[e:]
        n += s.count(WALK2_OLD)
        units[u] = s.replace(WALK2_OLD, WALK2_NEW)
    if not n:
        raise RuntimeError("nabla_fast: the hull walk of msh_plane_t was not found in the generated units (NablaEngine changed)")
    return n


CALL = 1000  # the number of Newton iterations of a call carries the choices for the contacts between bodies in its higher digits


def call(iterations, every=1, margin=0):
    """``every``: search for the contacts of a mesh with another body in every n-th physics step (0: none). In the steps between, the contacts found
    move with their bodies. ``margin`` (whole mm): the search also hands over the pairs that are closer than this, which touch once they have closed."""
    from nablaengine import jax_ffi

    assert 0 < iterations < CALL and 0 <= every < 9 and 0 <= margin < 1000
    if every != 1 and not (getattr(jax_ffi, "_xmimic_fast", None) or {}).get("between"):  # the library would take the number as Newton iterations
        raise RuntimeError("body_every needs the library with its change: nabla_fast.configure before the first Sim")
    return iterations + CALL * ({1: 0, 0: 9}.get(every, every) + 10 * margin)


KEPT = """
// XMimic: a contact between two bodies, kept until the next search: its two points in the frames of their geoms, the contact frame in the first
#define KEPT_MAX 64
struct Kept { int pair, slot; float a[3], b[3], fr[9]; };
"""
KEEP = """
__device__ __forceinline__ bool cv_skip(const SimP& s) { return s.kept; }
__device__ __forceinline__ float cv_margin(const SimP& s) { return s.margin; }
// XMimic: keeps the contacts that k_ccd found for a pair
__device__ __noinline__ void keep_contacts(Hand& g, int pair, int g1, int g2, const CSink& o) {
  float R1[9], R2[9];
  quat2mat(g.gq[g1], R1);
  quat2mat(g.gq[g2], R2);
  for (int j = 0; j < o.n; j++) {
    const int at = atomicAdd(&g.nkept, 1);
    if (at >= KEPT_MAX) { atomicOr(&g.unsupported, 4); continue; }
    Kept& c = g.kept[at];
    c.pair = pair; c.slot = o.slot[j];
    for (int k = 0; k < 3; k++) {
      c.a[k] = c.b[k] = c.fr[k] = c.fr[3 + k] = c.fr[6 + k] = 0.f;
      for (int i = 0; i < 3; i++) {
        const float half = 0.5f * o.dist[j] * o.fr[j][i];
        c.a[k] += R1[3 * i + k] * (o.pos[j][i] - half - g.gx[g1][i]);
        c.b[k] += R2[3 * i + k] * (o.pos[j][i] + half - g.gx[g2][i]);
        for (int r = 0; r < 3; r++) c.fr[3 * r + k] += R1[3 * i + k] * o.fr[j][3 * r + i];
      }
    }
  }
}
// XMimic: a kept contact where the two bodies are now; its distance is the gap of the two points along the normal
__device__ __noinline__ void add_kept(SimP& s, const Kept& c) {
  const int g1 = PG1(c.pair), g2 = PG2(c.pair);
  float R1[9], R2[9], pos[3], fr[9], dist = 0.f;
  quat2mat(s.gq[g1], R1);
  quat2mat(s.gq[g2], R2);
  for (int i = 0; i < 3; i++) {
    for (int r = 0; r < 3; r++) fr[3 * r + i] = R1[3 * i] * c.fr[3 * r] + R1[3 * i + 1] * c.fr[3 * r + 1] + R1[3 * i + 2] * c.fr[3 * r + 2];
    const float a = s.gx[g1][i] + R1[3 * i] * c.a[0] + R1[3 * i + 1] * c.a[1] + R1[3 * i + 2] * c.a[2];
    const float b = s.gx[g2][i] + R2[3 * i] * c.b[0] + R2[3 * i + 1] * c.b[1] + R2[3 * i + 2] * c.b[2];
    dist += (b - a) * fr[i];
    pos[i] = 0.5f * (a + b);
  }
  if (dist < 0.f) add_contact(s, c.pair, c.slot, dist, pos, fr);
}
"""
BETWEEN = (  # the generated text and what takes its place
    ("struct Hand {\n", KEPT + "struct Hand {\n"),
    ("  float gx[NGEOMC][3], gq[NGEOMC][4];  // k_pre_a's geom poses, for k_ccd\n",
     "  float gx[NGEOMC][3], gq[NGEOMC][4];  // k_pre_a's geom poses, for k_ccd\n  Kept kept[KEPT_MAX];\n  int nkept;\n"),
    ("  int *cvn, cvcap, world;\n", "  int *cvn, cvcap, world;\n  bool kept;  // XMimic: the contacts between bodies are the kept ones\n  float margin;  // the search hands over pairs that are closer, m\n"),
    ("__device__ __forceinline__ bool cv_defer(S&, int) { return false; }\n",
     "__device__ __forceinline__ bool cv_defer(S&, int) { return false; }\ntemplate <class S>\n__device__ __forceinline__ bool cv_skip(const S&) { return false; }\n"),
    ("template <class S>\n__device__ __forceinline__ bool pair_bound(", "template <class S>\n__device__ __forceinline__ float cv_margin(const S&) { return 0.f; }\n"
                                                                       "template <class S>\n__device__ __forceinline__ bool pair_bound("),
    ("  float rb = RADD(c_grbound[g1], c_grbound[g2]);\n  return dot3(dif, dif)", "  float rb = RADD(RADD(c_grbound[g1], c_grbound[g2]), cv_margin(s));\n  return dot3(dif, dif)"),
    ("RSUB(p2[2], p1[2])}, rb = RADD(c_grbound[g1], c_grbound[g2]);\n", "RSUB(p2[2], p1[2])}, rb = RADD(RADD(c_grbound[g1], c_grbound[g2]), cv_margin(s));\n"),
    ("bool obb_separated(int g1, const float* p1, const float* q1, int g2, const float* p2, const float* q2) {\n",
     "bool obb_separated(int g1, const float* p1, const float* q1, int g2, const float* p2, const float* q2, float margin = 0.f) {\n"),
    ("  const float slack = 1e-6f;\n", "  const float slack = 1e-6f + margin;\n"),
    ("    if (obb_separated(g1, p1, q1, g2, p2, q2) || cv_defer(s, pair)) return;  // (the split forward: k_ccd)\n",
     "    if (cv_skip(s) || obb_separated(g1, p1, q1, g2, p2, q2, cv_margin(s)) || cv_defer(s, pair)) return;  // (the split forward: k_ccd)\n"),
    ("// k_pre_a: substep_pre PHASE 1 (kinematics", KEEP + "// k_pre_a: substep_pre PHASE 1 (kinematics"),
    ("                                         int* cvn, float* tape) {\n", "                                         int* cvn, float* tape, bool kept, float margin) {\n"),
    ("    s.cvq = cvq; s.cvn = cvn; s.cvcap = nw * CVQ_PER_WORLD; s.world = w;\n",
     "    s.cvq = cvq; s.cvn = cvn; s.cvcap = nw * CVQ_PER_WORLD; s.world = w;\n    s.kept = kept; s.margin = margin;\n    if (!kept || !k) g.nkept = 0;\n"),
    ("  substep_pre<1>(s, ctrl + (size_t)w * NU, lane, nullptr);  // (no tape: k_pre writes it)\n",
     "  substep_pre<1>(s, ctrl + (size_t)w * NU, lane, nullptr);  // (no tape: k_pre writes it)\n"
     "  if (kept) {\n    __syncwarp();\n    for (int i = lane; i < min(g.nkept, KEPT_MAX); i += 32) add_kept(s, g.kept[i]);\n    __syncwarp();\n  }\n"),
    ("__global__ void k_ccd(const int2* cvq, const int* cvn, int cap, Hand* work, const float* fric) {\n",
     "__global__ void k_ccd(const int2* cvq, const int* cvn, int cap, Hand* work, const float* fric, bool keep, float margin) {\n"),
    ("  CSink o;\n  o.n = 0; o.unsupported = 0;\n#if HAS_MESH\n  if (t2 == 4) {\n    if (t1 == 0) {\n",
     "  CSink o;\n  o.n = 0; o.unsupported = 0;\n  o.margin = margin;\n#if HAS_MESH\n  if (t2 == 4) {\n    if (t1 == 0) {\n"),
    ("struct CSink {\n  int n, unsupported;\n", "struct CSink {\n  int n, unsupported;\n  bool near = false;  // XMimic: the contact is a pair that does not touch yet\n"
                                              "  float margin = 0.f;  // and how close it has to be, m\n"),
    ("  cycr::Sink d;\n", "  cycr::Sink d;\n  d.margin = o.margin;\n"),
    ("                use);\n  o.n = d.n; o.unsupported = d.unsupported;\n", "                use);\n  o.n = d.n; o.unsupported = d.unsupported; o.near = d.near;\n"),
    ("  const int c0 = atomicAdd(&g.ncon, o.n);\n", "  if (keep && t1 != 0) keep_contacts(g, pair, g1, g2, o);\n  if (o.near) return;\n  const int c0 = atomicAdd(&g.ncon, o.n);\n"),
    ("  Hand* hand = reinterpret_cast<Hand*>(work);\n#if DK_SPLIT_ORDER\n  if (nsub",
     f"  Hand* hand = reinterpret_cast<Hand*>(work);\n  const int choice = iterations / {CALL};  // XMimic: nabla_fast.call\n  iterations %= {CALL};\n"
     "  const int every = choice % 10 == 9 ? 0 : max(choice % 10, 1);\n  const float margin = 1e-3f * (float)(choice / 10);\n"
     "#if DK_SPLIT_ORDER\n  if (nsub"),
    ("                                        cvn, tape);\n", "                                        cvn, tape, !every || k % every, margin);\n"),
    ("st>>>(cvq, cvn, cvcap, hand, fric);\n", "st>>>(cvq, cvn, cvcap, hand, fric, every > 1, margin);\n"),
)
NEAR = (  # in the text of the pairs' collision code over rounded floats
    ("struct Sink {\n  int n, unsupported;\n", "struct Sink {\n  int n, unsupported;\n  bool near;\n  float margin;\n"),
    ("GJKResult& r,\n                             f3* gn, CyRec* rec, bool use) {\n", "GJKResult& r,\n                             f3* gn, CyRec* rec, bool use, float margin) {\n"),
    ("g1.pos, g2.pos, fm1 + fm2, is_discrete", "g1.pos, g2.pos, fm1 + fm2 + margin, is_discrete"),
    ("  cv_gjk(tol, iters, g1, g2, g1.pos, g2.pos, 0.f, is_discrete", "  cv_gjk(tol, iters, g1, g2, g1.pos, g2.pos, margin, is_discrete"),
    ("&dist, &x1, &x2, r, &gn, rec, use);\n", "&dist, &x1, &x2, r, &gn, rec, use, o.margin);\n"),
    ("  o.n = 0; o.unsupported = 0;\n  if (rec && !use) rec->kind = 0;\n", "  o.n = 0; o.unsupported = 0; o.near = false;\n  if (rec && !use) rec->kind = 0;\n"),
    ("  if (!(dist < 0.f)) return;\n", """  if (!(dist < 0.f)) {
    if (o.margin > 0.f && dist > tol && dist < o.margin) {  // XMimic: a pair that can touch before the next search
      const f3 to = nz3(x2 - x1);
      real nrm[3] = {to.x, to.y, to.z}, fr[9];
      make_frame(nrm, fr);
      sink_put(o, 0, dist, 0.5f * (x1 + x2) + origin, nrm, fr);
      o.near = true;
    }
    return;
  }
"""),
)


def patch_between(units):
    """The engine text with the choices of ``call``: search for the contacts of a mesh with another body in every n-th physics step of a
    control step, starting with the first. In between, the contacts found move with their bodies. Without the choice every step runs as before."""
    for u in [u for u in units if "k_ccd<<<" in units[u]]:
        for old, new in BETWEEN:
            assert units[u].count(old) == 1, f"nabla_fast: a place in the forward was not found (NablaEngine changed): {old[:70]}"
            units[u] = units[u].replace(old, new)
        a, b = units[u].index("namespace cycr {"), units[u].index("}  // namespace cycr")
        text = units[u][a:b]
        for old, new in NEAR:
            assert text.count(old) == 1, f"nabla_fast: a place in the pairs' collision code was not found (NablaEngine changed): {old[:70]}"
            text = text.replace(old, new)
        units[u] = units[u][:a] + text + units[u][b:]
    old = "((int)B, substeps, iterations, info->typed_data(), tp);"
    assert units["dk_ffi.cu"].count(old) == 1, "nabla_fast: the count of iterations was not found (NablaEngine changed)"
    units["dk_ffi.cu"] = units["dk_ffi.cu"].replace(old, old.replace("iterations", f"iterations % {CALL}"))


def configure(cfg):
    """Take --nabla_hull, --nabla_defer, --nabla_defs and --body_every from the run's configuration (call before the first Sim is built)."""
    _CFG["between"] = int(cfg.body_every != 1)
    _CFG["hull"], _CFG["defer"], _CFG["defs"] = int(cfg.nabla_hull), int(cfg.nabla_defer), str(cfg.nabla_defs)


def forward_only():
    """Build the library without the gradient (once per process, before jax_ffi.init): XMimic steps the simulator and never differentiates
    through it. NablaEngine compiles the gradient in twelve variants, each longer than the forward. The variant that shares its file with the
    forward stays, but its kernel is compiled empty, and so is k_substep, which the split forward does not launch. A gradient call then
    fails with "this adjoint variant was not built"."""
    from nablaengine import jax_ffi

    if len(jax_ffi.VARIANTS) == 1:
        return
    stock, unit = jax_ffi.library_sources, jax_ffi._tag(jax_ffi.FWD_VARIANT)
    jax_ffi.VARIANTS = (jax_ffi.FWD_VARIANT,)

    def library_sources(*args, **kw):
        units, consts, defines = stock(*args, **kw)
        for kernel, when in (("k_adjoint", "1"), ("k_substep", "DK_SPLIT")):
            units[f"{unit}.cu"], n = re.subn(rf"(__global__ void {kernel}\([^;{{]*\{{)", rf"\1\n#if {when}\n  return;\n#endif", units[f"{unit}.cu"])
            assert n == 1, f"nabla_fast: {kernel} was not found in the generated units (NablaEngine changed)"
        table = f"{unit}_adjoint}}"
        assert units["dk_ffi.cu"].count(table) == 1, "nabla_fast: the table of gradient variants was not found (NablaEngine changed)"
        units["dk_ffi.cu"] = units["dk_ffi.cu"].replace(table, "nullptr}")
        return units, consts, defines

    jax_ffi.library_sources = library_sources


def install():
    """Hook nablaengine.jax_ffi.library_sources (once per process, before jax_ffi.init builds or loads the library)."""
    from nablaengine import jax_ffi

    if not _CFG["hull"] and _CFG["defer"] and not _CFG["defs"] and not _CFG["between"]:
        return False
    if getattr(jax_ffi, "_xmimic_fast", None) is not None:
        assert jax_ffi._xmimic_fast == dict(_CFG), "nabla_fast: one switch set per process (one NablaEngine library per process)"
        return True
    stock = jax_ffi.library_sources
    cfg = dict(_CFG)

    def library_sources(m, *args, **kw):
        units, consts, defines = stock(m, *args, **kw)
        extra = ([] if cfg["defer"] else ["-DCV_DEFER=0"]) + ["-D" + d for d in cfg["defs"].split(",") if d]
        for u in [u for u in units if "k_post<<<" in units[u]]:
            defines[u] = list(defines.get(u, [])) + extra
        walks = patch_hull(units, m) if cfg["hull"] else 0
        if cfg["between"]:  # else the engine text stays as it was
            patch_between(units)
        print(f"nabla_fast: start tables in {walks} hull walks, deferred mesh pairs {'on' if cfg['defer'] else 'off'}", flush=True)
        return units, consts, defines

    jax_ffi.library_sources = library_sources
    jax_ffi._xmimic_fast = cfg
    return True
