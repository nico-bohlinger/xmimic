"""Body features: inputs of the world model that it would otherwise have to work out from joint angles (--wm_body).

For 23 points of the robot (4 per foot, knees, hips, shoulders, elbows, hands, pelvis, torso, head), h = height over the floor in m:
    h       clipped to [-0.05, 1.5]                pos, vel   position and velocity from the root, in its frame
    near    exp(-h / 3 cm)                         fine       tanh(h / 1 cm)
    nvel    near x velocity over the floor         pd         PD torque of every joint / effort limit, clipped (29)
--wm_body names the sets, joined by "+".

One definition of the math on scalars (forward, backward) serves three times: on jax arrays (CPU, or without the library), on names of C variables
(the text of the CUDA kernels of native/xmf.cpp) and on numpy arrays (tests/test_body_features.py). It works in the frame of the root: positions
depend on the joints only and h = p_z + R[2] . x - r. The gradient is no reverse sweep through rotation matrices but the transposed Jacobian: with
the forces g (cotangent of a point's position) and h (of its velocity) summed over the points beyond joint j (axis a, origin o, angular velocity w
and velocity u of the origin)
    d/dqd_j = a . sum r x h                                    r = x - o
    d/dq_j  = a . sum (r x g  +  (v - u) x h  -  w x (r x h))
A lane is a warp of the kernel: a few points and the joints they hang on. The gradient of the rotation matrix is that of a rotation: skew(R^T dR)
is what automatic differentiation gives, the part that would stretch R is not."""

import ctypes
import os
import threading
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np

from .body_layout import PARTNER, point_layout

NX = 76  # width of fast_nets.pack_state

LANES = ((0, 4), (4, 7), (7, 10), (10, 14), (14, 17), (17, 20), (20, 23))  # the points of a warp: foot, rest of the leg, arm (left, right), trunk
WIDTH = {"h": 1, "pos": 3, "vel": 3, "near": 1, "fine": 1, "nvel": 3, "pd": 0}
Y = np.asarray([1.0, -1.0, 1.0], np.float32)


class V:
    """A float in the kernel text. Products with 0 and 1 and sums with 0 are folded while the text is written."""

    def __init__(self, out, name):
        self.out, self.name = out, name

    def let(self, e):
        self.out.append(f"const float t{len(self.out)} = {e};")
        return V(self.out, f"t{len(self.out) - 1}")

    def __add__(self, o):
        return self if isinstance(o, float) and o == 0.0 else self.let(f"{self.name} + {txt(o)}")

    def __sub__(self, o):
        return self if isinstance(o, float) and o == 0.0 else self.let(f"{self.name} - {txt(o)}")

    def __rsub__(self, o):
        return -self if o == 0.0 else self.let(f"{txt(o)} - {self.name}")

    def __neg__(self):
        return self.let(f"-{self.name}")

    def __mul__(self, o):
        if isinstance(o, float) and o in (0.0, 1.0, -1.0):
            return 0.0 if o == 0.0 else self if o == 1.0 else -self
        return self.let(f"{self.name} * {txt(o)}")

    __radd__, __rmul__ = __add__, __mul__


def txt(o):
    return o.name if isinstance(o, V) else f"({float(o):.9e}f)"


class CMath:
    @staticmethod
    def sincos(x):
        n = len(x.out)
        x.out.append(f"float s{n}, c{n}; sincosf({x.name}, &s{n}, &c{n});")
        return V(x.out, f"s{n}"), V(x.out, f"c{n}")

    exp = staticmethod(lambda x: x.let(f"expf({x.name})"))
    tanh = staticmethod(lambda x: x.let(f"tanhf({x.name})") if isinstance(x, V) else float(np.tanh(x)))
    clip = staticmethod(lambda x, a, b: x.let(f"fminf(fmaxf({x.name}, {txt(a)}), {txt(b)})"))
    inside = staticmethod(lambda x, a, b, y: x.let(f"({x.name} > {txt(a)} && {x.name} < {txt(b)}) ? {txt(y)} : 0.0f"))


class NMath:
    sincos = staticmethod(lambda x: (np.sin(x), np.cos(x)))
    exp, tanh, clip = staticmethod(np.exp), staticmethod(np.tanh), staticmethod(np.clip)
    inside = staticmethod(lambda x, a, b, y: np.where((x > a) & (x < b), y, 0.0))


class JMath(NMath):
    sincos = staticmethod(lambda x: (jnp.sin(x), jnp.cos(x)))
    exp, tanh = staticmethod(jnp.exp), staticmethod(jnp.tanh)
    clip = staticmethod(lambda x, a, b: jnp.clip(x, a, b))


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def scale(a, s):
    return [x * s for x in a]


class BodyFeatures:
    """The features ``sets`` (names joined by "+") of one robot."""

    def __init__(self, kin, meta, sim, layout, sets):
        body, offsets, radii = zip(*point_layout(meta["kin_body_names"]))
        self.body = list(body)
        self.off = np.asarray(offsets, np.float32).tolist()
        self.r = np.asarray(radii, np.float32).tolist()
        self.partner = np.asarray(PARTNER)
        J = len(kin.q_lo)
        self.kin, self.sets, self.J, self.P, self.native = kin, sets.split("+"), J, len(body), None
        clean = lambda x: np.where(np.abs(x) < 1e-9, 0.0, np.asarray(x, np.float64))  # noqa: E731
        self.op, self.oR, self.ax = clean(kin.off_p), clean(kin.off_R), clean(kin.axes)
        self.at, n = {}, 0  # set -> first column
        for s in self.sets:
            if s not in WIDTH:
                raise ValueError(f"--wm_body: unknown set {s!r}, known: {', '.join(WIDTH)}")
            self.at[s] = n
            n += J if s == "pd" else WIDTH[s] * self.P
        self.F = n
        s, L = sim, layout
        one = lambda x: np.broadcast_to(np.asarray(x, np.float64), (self.J,))  # noqa: E731
        jo = np.arange(L.dim)[L.joint_offset]
        self.XI, self.xi0 = L.dim, int(jo[0])
        ce, sc = np.broadcast_to(np.asarray(L.center, np.float64), (L.dim,))[jo], np.broadcast_to(np.asarray(L.scale, np.float64), (L.dim,))[jo]
        self.pd = np.stack((one(s.kp) * (one(meta["default_joint_pos"]) + ce) / one(s.effort), one(s.kp) * one(s.alpha) / one(s.effort), one(s.kp) * sc / one(s.effort),
                            one(s.kp) / one(s.effort), one(s.kd) / one(s.effort)))  # fmt: skip
        self.lanes = [list(range(*x)) for x in LANES] if set(self.at) - {"pd"} else [[]]
        self.pd_lane = np.arange(J) * len(self.lanes) // J

    def chain(self, b):
        out = []
        while self.kin.parent[b] >= 0:
            out.append(b)
            b = self.kin.parent[b]
        return out[::-1]

    # ------------------------------------------------------------ math on any scalar type
    def fk(self, M, pts, q, qd, Om):
        """{body: (R, o, w, u, a)} in the root frame: rotation, origin, angular velocity, velocity of the origin (without the root's), joint axis."""
        I = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]  # noqa: E741
        kin, out = self.kin, {}
        for b in sorted({b for p in pts for b in self.chain(self.body[p])}):
            par = kin.parent[b]
            Rp, op, wp, up, _ = out.get(par, (I, [0.0] * 3, Om, [0.0] * 3, None))
            d = [dot(Rp[r], [float(x) for x in self.op[b]]) for r in range(3)]
            Ro = [[dot(Rp[r], [float(self.oR[b][k][c]) for k in range(3)]) for c in range(3)] for r in range(3)]
            ax = [float(x) for x in self.ax[b]]
            k = int(np.argmax(np.abs(ax)))
            assert abs(abs(ax[k]) - 1) < 1e-6 and sum(x != 0 for x in ax) == 1, "joint axes must be coordinate axes"
            s, c = M.sincos(q(kin.joint_idx[b]))
            s = s * ax[k]
            i, j = (k + 1) % 3, (k + 2) % 3
            R = [[0.0] * 3 for _ in range(3)]
            for r in range(3):
                R[r][k], R[r][i], R[r][j] = Ro[r][k], Ro[r][i] * c + Ro[r][j] * s, Ro[r][j] * c - Ro[r][i] * s
            a = [Ro[r][k] * ax[k] for r in range(3)]
            out[b] = (R, add(op, d), add(wp, scale(a, qd(kin.joint_idx[b]))), add(up, cross(wp, d)), a)
        return out

    def point(self, p, T, Om):
        b, off = self.body[p], self.off[p]
        R, o, w, u, _ = T.get(b, ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0] * 3, Om, [0.0] * 3, None))
        d = [dot(R[r], off) for r in range(3)]
        return add(o, d), add(u, cross(w, d))

    def root(self, X):
        """(p_z, R[2], root angular and linear velocity in the root frame)"""
        rot = lambda k: [X(3 + i) * X(k) + X(6 + i) * X(k + 1) + X(9 + i) * X(k + 2) for i in range(3)]  # noqa: E731
        return X(2), [X(9), X(10), X(11)], rot(15), rot(12)

    def forward_lane(self, M, pts, joints, X, A, XI):
        """{column: feature}"""
        pz, R2, Om, V0 = self.root(X)
        q, qd = lambda j: X(18 + j), lambda j: X(18 + self.J + j)
        T, out = self.fk(M, pts, q, qd, Om), {}
        for p in pts:
            x, v = self.point(p, T, Om)
            h = pz + dot(R2, x) - self.r[p]
            near = M.exp(M.clip(h, -0.02, 1e9) * (-1 / 0.03))
            for k, at in self.at.items():
                if k == "pd":
                    continue
                y = {"h": lambda: [M.clip(h, -0.05, 1.5)], "pos": lambda: x, "vel": lambda: v, "near": lambda: [near], "fine": lambda: [M.tanh(h * 100.0)],
                     "nvel": lambda: scale(add(V0, v), near)}[k]()  # fmt: skip
                for c, e in enumerate(y):
                    out[at + p * WIDTH[k] + c] = e
        for j in joints:
            c0, ca, cx, cq, cd = (float(z) for z in self.pd[:, j])
            out[self.at["pd"] + j] = M.clip(A(j) * ca + XI(self.xi0 + j) * cx + c0 - q(j) * cq - qd(j) * cd, -1.0, 1.0)
        return out

    def backward_lane(self, M, pts, joints, X, A, XI, G):
        """{key: partial gradient}, keys ("x", k) for p_z, q, qd, ("a", j) and ("R2" | "Om" | "V0", i), which ``backward_root`` turns into the root's."""
        pz, R2, Om, V0 = self.root(X)
        q, qd = lambda j: X(18 + j), lambda j: X(18 + self.J + j)
        kin, T, out = self.kin, self.fk(M, pts, q, qd, Om), {}

        def put(key, e):
            out[key] = out[key] + e if key in out else e

        W = {}  # body -> (sum g, x x g, h, x x h, v x h) of the points on it and beyond
        for p in pts:
            x, v = self.point(p, T, Om)
            h = pz + dot(R2, x) - self.r[p]
            near = M.exp(M.clip(h, -0.02, 1e9) * (-1 / 0.03))
            gh, gn, gx, gv = 0.0, 0.0, [0.0] * 3, [0.0] * 3
            for k, at in self.at.items():
                if k == "pd":
                    continue
                g = [G(at + p * WIDTH[k] + c) for c in range(WIDTH[k])]
                if k == "h":
                    gh = gh + M.inside(h, -0.05, 1.5, g[0])
                elif k == "near":
                    gn = gn + g[0]
                elif k == "fine":
                    t = M.tanh(h * 100.0)
                    gh = gh + g[0] * (1.0 - t * t) * 100.0
                elif k == "pos":
                    gx = add(gx, g)
                elif k == "vel":
                    gv = add(gv, g)
                else:  # nvel
                    gn, g = gn + dot(g, add(V0, v)), scale(g, near)
                    gv = add(gv, g)
                    for i in range(3):
                        put(("V0", i), g[i])
            gh = gh + M.inside(h, -0.02, 1e9, gn * near * (-1 / 0.03))
            put(("x", 2), gh)
            for i in range(3):
                put(("R2", i), x[i] * gh)
            gx = add(gx, scale(R2, gh))
            w = (gx, cross(x, gx), gv, cross(x, gv), cross(v, gv))
            for i in range(3):
                put(("Om", i), w[3][i])
            b = self.body[p]
            W[b] = tuple(add(s, t) for s, t in zip(W[b], w)) if b in W else w
        for b in sorted(T, reverse=True):  # children have higher numbers than their parents
            _, o, om, u, a = T[b]
            f, m, f2, m2, n = W[b]
            rh = sub(m2, cross(o, f2))
            j = kin.joint_idx[b]
            put(("x", 18 + self.J + j), dot(a, rh))
            put(("x", 18 + j), dot(a, sub(sub(add(sub(m, cross(o, f)), n), cross(u, f2)), cross(om, rh))))
            par = kin.parent[b]
            if kin.parent[par] >= 0:
                W[par] = tuple(add(s, t) for s, t in zip(W[par], W[b])) if par in W else W[b]
        for j in joints:
            c0, ca, cx, cq, cd = (float(z) for z in self.pd[:, j])
            y = A(j) * ca + XI(self.xi0 + j) * cx + c0 - q(j) * cq - qd(j) * cd
            g = M.inside(y, -1.0, 1.0, G(self.at["pd"] + j))
            put(("a", j), g * ca)
            put(("x", 18 + j), g * (-cq))
            put(("x", 18 + self.J + j), g * (-cd))
        return out

    @staticmethod
    def backward_root(X, S):
        """{k: gradient of X[k]} of the root's rotation and velocities from the summed parts S(name, i)."""
        out = {}
        for r in range(3):
            for i in range(3):
                e = X(15 + r) * S("Om", i) + X(12 + r) * S("V0", i)
                out[3 + 3 * r + i] = e + S("R2", i) if r == 2 else e
            out[15 + r] = dot([X(3 + 3 * r + i) for i in range(3)], [S("Om", i) for i in range(3)])
            out[12 + r] = dot([X(3 + 3 * r + i) for i in range(3)], [S("V0", i) for i in range(3)])
        return out

    def joints_of(self, lane):
        return [j for j in range(self.J) if self.pd_lane[j] == lane] if "pd" in self.at else []

    def mirror(self, joints):
        """(perm, sign) of the features under the left-right reflection (sym.py)."""
        perm, sign = [], []
        for k, at in self.at.items():
            m = WIDTH[k]
            p, s = joints if k == "pd" else ((m * self.partner[:, None] + np.arange(m)).ravel(), np.tile(Y if m == 3 else np.ones(1, np.float32), self.P))
            perm.append(np.asarray(p) + at)
            sign.append(np.asarray(s, np.float32))
        return np.concatenate(perm), np.concatenate(sign)

    def __call__(self, X, a, xi_n, mean=None, std=None):
        """(features - mean) / std of the packed states X (..., 76), actions a and normalized contexts xi_n: by the kernels if ``load`` found them."""
        m, s = (jnp.zeros((self.F,)), jnp.ones((self.F,))) if mean is None else (mean, std)
        if self.native and X.ndim == 2:
            return self.native(X, a, xi_n, m, s)
        out = {}
        for l, pts in enumerate(self.lanes):
            out |= self.forward_lane(JMath, pts, self.joints_of(l), lambda k: X[..., k], lambda j: a[..., j], lambda k: xi_n[..., k])
        return (jnp.stack([jnp.broadcast_to(out[k], X.shape[:-1]) for k in range(self.F)], -1) - m) / s

    # ------------------------------------------------------------ numpy version (test)
    def np_forward(self, X, A, XI):
        out = np.zeros((len(X), self.F))
        for l, pts in enumerate(self.lanes):
            for k, e in self.forward_lane(NMath, pts, self.joints_of(l), lambda k: X[:, k], lambda j: A[:, j], lambda k: XI[:, k]).items():
                out[:, k] = e
        return out

    def np_backward(self, X, A, XI, G):
        gX, gA, S = np.zeros((len(X), NX)), np.zeros((len(X), self.J)), {}
        for l, pts in enumerate(self.lanes):
            for (n, k), e in self.backward_lane(NMath, pts, self.joints_of(l), lambda k: X[:, k], lambda j: A[:, j], lambda k: XI[:, k], lambda k: G[:, k]).items():
                if n == "x":
                    gX[:, k] += e
                elif n == "a":
                    gA[:, k] += e
                else:
                    S[n, k] = S.get((n, k), 0.0) + e
        for k, e in self.backward_root(lambda k: X[:, k], lambda n, i: S.get((n, i), 0.0)).items():
            gX[:, k] = e
        return gX, gA

    # ------------------------------------------------------------ kernel text
    def tables(self):
        """The sizes and the tables of the skeleton for native/body.cuh, 32 columns = the threads of a warp. Thread t is joint t and point t, thread 31 the
        root. Every body's frame is turned so that its joint axis is z: then one text serves all joints."""
        kin, J, root = self.kin, self.J, 31
        assert J <= 30 and self.P <= 30 and all(kin.parent[b] < 0 or kin.joint_idx[b] >= 0 for b in range(kin.num_bodies)), "one warp holds the joints and the points"
        turn, sign, level, thread = {}, {}, {}, {}
        for b in range(kin.num_bodies):  # parents have lower numbers than their children
            if kin.parent[b] < 0:
                turn[b], level[b], thread[b] = np.eye(3), 0, root
                continue
            k = int(np.argmax(np.abs(self.ax[b])))
            assert abs(abs(self.ax[b][k]) - 1) < 1e-6 and np.count_nonzero(self.ax[b]) == 1, "joint axes must be coordinate axes"
            turn[b], sign[b], level[b], thread[b] = np.eye(3)[:, [(k + 1) % 3, (k + 2) % 3, k]], self.ax[b][k], level[kin.parent[b]] + 1, int(kin.joint_idx[b])
        t = {"LEVEL": np.zeros(32, int), "PARENT": np.full(32, root), "BODY": np.full(32, root), "SIGN": np.zeros(32), "OFF": np.zeros((3, 32)), "TURN": np.zeros((9, 32)),
             "POINT": np.zeros((3, 32)), "RADIUS": np.zeros(32), "PD": np.zeros((5, 32)), "CHILD": np.full((2, 32), root)}  # fmt: skip
        for b, i in thread.items():
            par = kin.parent[b]
            if par < 0:
                continue
            t["LEVEL"][i], t["PARENT"][i], t["SIGN"][i] = level[b], thread[par], sign[b]
            t["OFF"][:, i], t["TURN"][:, i] = turn[par].T @ self.op[b], (turn[par].T @ self.oR[b] @ turn[b]).ravel()
            if kin.parent[par] >= 0:
                t["CHILD"][list(t["CHILD"][:, thread[par]]).index(root), thread[par]] = i
        on = {}
        for p, b in enumerate(self.body):
            t["BODY"][p], t["POINT"][:, p], t["RADIUS"][p] = thread[b], turn[b].T @ np.asarray(self.off[p]), self.r[p]
            on.setdefault(thread[b], []).append(p)
        on.pop(root, None)  # no joint moves the root's points
        t["HAS"] = np.full((max(map(len, on.values())), 32), root)
        for i, points in on.items():
            t["HAS"][: len(points), i] = points
        t["PD"][:, :J] = self.pd
        slots, first = [], dict.fromkeys(WIDTH, -1)  # thread t's features: (the first one, the distance from thread to thread, the number of threads)
        for k, at in self.at.items():
            first[k] = len(slots)
            slots += [(at, 1, J)] if k == "pd" else [(at + i, WIDTH[k], self.P) for i in range(WIDTH[k])]
        sizes = dict(J=J, F=self.F, NXI=self.XI, XI0=self.xi0, POINTS=self.P, LEVELS=max(level.values()), MOST=len(t["HAS"]), SLOTS=len(slots), POINT_SETS=int(set(self.at) != {"pd"}),
                     **{f"IN_{k.upper()}": n for k, n in first.items()})  # fmt: skip
        number = lambda x: f"{x:.9e}f" if np.asarray(x).dtype.kind == "f" else str(x)  # noqa: E731
        write = lambda x: "{" + ", ".join(write(y) if np.ndim(y) else number(y) for y in x) + "}"  # noqa: E731
        return "\n".join([f"#define {k} ({v})" for k, v in sizes.items()] + [
            f"#define {k} {write(v)}" for k, v in zip(("AT", "STRIDE", "THREADS"), zip(*slots))] + [
            f"static __device__ const {'float' if v.dtype.kind == 'f' else 'int'} {k}{''.join(f'[{n}]' for n in v.shape)} = {write(v)};" for k, v in t.items()]) + "\n"

    def warp_text(self):
        """CUDA text of xmf_fwd and xmf_bwd with one warp per row (native/body.cuh)."""
        native = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native")
        return self.tables() + open(os.path.join(native, "body.cuh")).read()

    def text(self):
        """CUDA text of xmf_fwd and xmf_bwd. fwd: one block of 32 rows per lane. bwd: 32 rows x lanes per block, partial sums in shared memory."""
        nl, src = len(self.lanes), []
        rows = f"const float *x = X + (size_t)row * {NX}, *a = A + (size_t)row * {self.J}, *xi = XI + (size_t)row * {self.XI};"
        get = lambda o, n: lambda k: V(o, f"{n}[{k}]")  # noqa: E731
        src.append('extern "C" __global__ void xmf_fwd(const float* __restrict__ X, const float* __restrict__ A, const float* __restrict__ XI, const float* __restrict__ C, float* __restrict__ O, int B) {')
        src.append(f"  const int lane = blockIdx.x % {nl}, row = (blockIdx.x / {nl}) * 32 + threadIdx.x;\n  if (row >= B) return;\n  {rows}\n  float* o = O + (size_t)row * {self.F};\n  switch (lane) {{")
        self.size = []
        for l, pts in enumerate(self.lanes):
            o = []
            res = self.forward_lane(CMath, pts, self.joints_of(l), get(o, "x"), get(o, "a"), get(o, "xi"))
            src += [f"  case {l}: {{"] + ["    " + s for s in o] + [f"    o[{k}] = ({txt(e)} - C[{k}]) * C[{self.F + k}];" for k, e in sorted(res.items())] + ["  } break;"]
            self.size.append(len(o))
        src.append("  }\n}")
        back = []
        for l, pts in enumerate(self.lanes):
            o = []
            g = lambda k, o=o: V(o, f"g[{k}]") * V(o, f"C[{self.F + k}]")  # noqa: E731
            back.append((o, self.backward_lane(CMath, pts, self.joints_of(l), get(o, "x"), get(o, "a"), get(o, "xi"), g)))
            self.size.append(len(o))
        slot = {(l, k): i for i, (l, k) in enumerate((l, k) for l, (_, res) in enumerate(back) for k in sorted(res))}
        src.append('extern "C" __global__ void xmf_bwd(const float* __restrict__ X, const float* __restrict__ A, const float* __restrict__ XI, const float* __restrict__ C, const float* __restrict__ GO, float* __restrict__ GX, float* __restrict__ GA, int B) {')
        src.append(f"  __shared__ float sh[{len(slot)} * 32];\n  const int lane = threadIdx.x >> 5, s = threadIdx.x & 31, row = blockIdx.x * 32 + s;\n  const bool ok = row < B;\n  {rows}")
        src.append(f"  const float* g = GO + (size_t)row * {self.F};\n  float *gx = GX + (size_t)row * {NX}, *ga = GA + (size_t)row * {self.J};\n  if (ok) switch (lane) {{")
        for l, (o, res) in enumerate(back):
            src += [f"  case {l}: {{"] + ["    " + s for s in o] + [f"    sh[{slot[l, k]} * 32 + s] = {txt(e)};" for k, e in sorted(res.items())] + ["  } break;"]
        src.append("  }\n  __syncthreads();\n  if (!ok) return;\n  switch (lane) {")

        def total(key):
            t = [f"sh[{slot[l, key]} * 32 + s]" for l in range(nl) if (l, key) in slot]
            return " + ".join(t) if t else "0.0f"

        jobs = [(f"ga[{j}]", total(("a", j))) for j in range(self.J)] + [(f"gx[{k}]", total(("x", k))) for k in [0, 1, 2, *range(18, NX)]]
        o = []
        S = {(n, i): o.append(f"const float {n}{i} = {total((n, i))};") or V(o, f"{n}{i}") for n in ("R2", "Om", "V0") for i in range(3)}
        res = self.backward_root(get(o, "x"), lambda n, i: S[n, i])
        root = o + [f"gx[{k}] = {txt(e)};" for k, e in sorted(res.items())]
        for l in range(nl):  # lane 0 does the root, the others share the rest
            mine = root if l == 0 and nl > 1 else [f"{a} = {b};" for i, (a, b) in enumerate(jobs) if nl == 1 or i % (nl - 1) == l - 1] + (root if nl == 1 else [])
            src += [f"  case {l}: {{"] + ["    " + s for s in mine] + ["  } break;"]
        src.append("  }\n}")
        return "\n".join(src)


def load(bf, alone=False):
    """Give ``bf`` its kernels (native/bin/libxmf.so). Without a GPU or the library it keeps the jax form. Call it before the programs run:
    a program from the executable cache is never traced, but it needs the registered text. alone: without the kernels of the imagined rollouts."""
    from . import fast_nets as fn
    from . import ffi_kernels as ffk

    if not ffk.available() or ffk.BODY is None:
        print("[xmimic.body_features] no kernels (bash native/build_xmk.sh): the slow jax form is used", flush=True)
        return
    t0 = time.perf_counter()
    warp = fn.opt("bodywarp", "chain", "window")  # one warp per row instead of one per group of points
    text = bf.warp_text() if warp else bf.text()
    if fn.opt("chain", "window") and not alone:  # the kernels of the imagined rollouts build on them
        from . import chain

        text += chain.text()
    text, fast = text.encode(), int(os.environ.get("XMK_FASTMATH", "0") == "1")
    k = np.int32(zlib.crc32(text + b"%d" % fast) & 0x7FFFFFFF)
    ffk.BODY.xmf_source.argtypes, ffk.BODY.xmf_source.restype = [ctypes.c_int, ctypes.c_char_p] + [ctypes.c_int] * 5, None
    ffk.BODY.xmf_source(k, text, 0 if warp else len(bf.lanes), bf.F, bf.J, bf.XI, fast)
    f32, sg = jnp.float32, jax.lax.stop_gradient

    @jax.custom_vjp
    def f(X, a, xi, C):
        return jax.ffi.ffi_call("xmf_fwd", jax.ShapeDtypeStruct((X.shape[0], bf.F), f32))(X, a, xi, C, set=k)

    def bwd(res, g):
        X, a, xi, C = res
        out = (jax.ShapeDtypeStruct(X.shape, f32), jax.ShapeDtypeStruct(a.shape, f32))
        return *jax.ffi.ffi_call("xmf_bwd", out)(X, a, xi, C, g, set=k), jnp.zeros_like(xi), jnp.zeros_like(C)  # no gradient is asked for these

    f.defvjp(lambda *x: (f(*x), x), bwd)

    def ready():
        use_old = os.environ.get("XMIMIC_XMF_OLD_WARM", "0") == "1"
        if not use_old and hasattr(ffk.BODY, "xmf_prewarm"):
            try:
                ffk.BODY.xmf_prewarm.argtypes, ffk.BODY.xmf_prewarm.restype = [ctypes.c_int], ctypes.c_int
                rc = ffk.BODY.xmf_prewarm(k)
                if rc >= 0:
                    tag = "cache hit" if rc == 1 else "compiled"
                    print(f"[xmimic.body_features] {bf.F} further inputs of the {'policy' if alone else 'world model'}, kernels ready in {time.perf_counter() - t0:.3f} s ({tag})", flush=True)
                    return
            except Exception:
                pass
        for d in jax.local_devices():
            x = [jax.device_put(np.zeros(s, np.float32), d) for s in ((8, NX), (8, bf.J), (8, bf.XI), (2 * bf.F,))]
            jax.block_until_ready(jax.jit(f)(*x))
        print(f"[xmimic.body_features] {bf.F} further inputs of the {'policy' if alone else 'world model'}, kernels ready in {time.perf_counter() - t0:.2f} s", flush=True)

    # the text compiles for 1.5 s: beside the rest of the set-up. A program that comes earlier waits for it (the lock in xmf.cpp)
    threading.Thread(target=ready, daemon=True).start()
    bf.number, bf.warp = int(k), warp
    bf.native = lambda X, a, xi, mean, std: f(X.astype(f32), a.astype(f32), sg(xi).astype(f32), sg(jnp.concatenate((mean, 1.0 / std))).astype(f32))
