"""Which clips to practise: more of those that make the policy fall.

Nearly all of BONES-SEED is solved within a minute; the remaining falls sit in a few small families of motions (flips, crawling)
and in single clips of large ones (jogging backwards). The run counts for every clip its falls and the distance it was tracked,
in whole clips. Their ratio is a fall rate, shrunk towards the rate of the clip's family, and that one towards the rate of the
library, so clips that were hardly seen are judged by their relatives. A share of the resets goes to clips in proportion to
P(fall)^b, all others are uniform. At first all clips fall alike and the rule equals the uniform one, so it needs no schedule.

A pass of the world-model screen counts as one more run through every clip and is booked into the same numbers.
"""

import hashlib
import json
import os
from pathlib import Path
import uuid

import jax
import jax.numpy as jnp
import numpy as np


def careful_add(x, indices, values):
    """Accumulate simultaneous updates in double precision before rounding to state precision."""
    with jax.experimental.enable_x64():
        return x.astype(jnp.float64).at[indices].add(values.astype(jnp.float64)).astype(x.dtype)


def twins(names):
    """For every clip the index that holds its evidence: a mirrored clip ``X_M`` shares that of ``X`` (the policy is mirror tied)."""
    index = {n: i for i, n in enumerate(names)}
    return np.asarray([index.get(n[:-2], i) if n.endswith("_M") else i for i, n in enumerate(names)], np.int32)


def ascent_clips(height, ends):
    """One draw per upward crossing, ignoring clip boundaries and the last half second."""
    above = np.asarray(height) >= 0.45
    frames = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    ends = np.asarray(ends)
    clips = np.searchsorted(ends, frames)
    starts = np.concatenate(([0], ends[:-1] + 1))
    valid = (frames > starts[clips]) & (frames + 25 <= ends[clips])
    if not valid.any():
        raise ValueError("No motion rises above 45 cm with at least 25 steps remaining")
    return clips[valid].astype(np.int32)


def low_end_clips(height, starts, ends, tail: int = 32, z_max: float = 0.45):
    """Clips whose last ``tail`` frames (inclusive of ``ends``) all stay below ``z_max`` m."""
    h = np.asarray(height)
    starts, ends = np.asarray(starts, np.int32), np.asarray(ends, np.int32)
    idx = np.maximum(ends[:, None] - np.arange(tail, dtype=np.int32), starts[:, None])
    ok = (ends >= starts) & (h[idx] < z_max).all(axis=1)
    clips = np.flatnonzero(ok).astype(np.int32)
    if len(clips) == 0:
        raise ValueError("No motion ends with sustained low pelvis height")
    return clips


REAL = 1024  # room for the clips that fell, or nearly fell, in the real simulator and get starts of their own (--practice_real_at)


def moment_starts(kinds, clip_start, clip_end, weights, long_split: int = 150):
    """Build anchor frames, clip start frames, and normalized CDF from per-frame uint8 moment marks (1..len(weights))."""
    k = np.asarray(kinds, np.uint8)
    cs = np.asarray(clip_start, np.int64)
    ce = np.asarray(clip_end, np.int64)
    w_kind = np.asarray(weights, np.float64)
    if k.ndim != 1 or len(k) == 0 or len(cs) != len(ce) or w_kind.ndim != 1 or w_kind.sum() <= 0:
        raise ValueError("moment_starts expects nonempty 1D kinds, matching clip bounds, and positive kind weights")
    n = len(k)
    boundary = np.zeros(n, bool)
    boundary[0] = True
    valid_cs = cs[(cs > 0) & (cs < n)]
    boundary[valid_cs] = True
    change = boundary.copy()
    change[1:] |= k[1:] != k[:-1]
    run_start = np.flatnonzero(change)
    run_end = np.empty_like(run_start)
    run_end[:-1] = run_start[1:] - 1
    run_end[-1] = n - 1
    run_k = k[run_start]
    keep = (run_k >= 1) & (run_k <= len(w_kind))
    run_start, run_end, run_k = run_start[keep], run_end[keep], run_k[keep]
    order = np.argsort(cs, kind="stable")
    cs_s, ce_s = cs[order], ce[order]
    cid = np.clip(np.searchsorted(cs_s, run_start, side="right") - 1, 0, len(cs_s) - 1)
    c_start, c_end = cs_s[cid], ce_s[cid]
    run_end = np.minimum(run_end, c_end)
    is_long = (run_end - run_start + 1) > int(long_split)
    anchors, starts, kinds_out, raw_w = [run_end], [c_start], [run_k], [np.where(is_long, 2.0 / 3.0, 1.0)]
    if is_long.any():
        anchors.append(np.minimum(run_start[is_long] + 40, run_end[is_long]))
        starts.append(c_start[is_long])
        kinds_out.append(run_k[is_long])
        raw_w.append(np.full(int(is_long.sum()), 1.0 / 3.0, np.float64))
    a = np.concatenate(anchors).astype(np.int32)
    s = np.concatenate(starts).astype(np.int32)
    kk = np.concatenate(kinds_out).astype(np.int32)
    rw = np.concatenate(raw_w).astype(np.float64)
    probs = np.zeros(len(rw), np.float64)
    for kind_id in range(1, len(w_kind) + 1):
        if w_kind[kind_id - 1] <= 0:
            continue
        mask = kk == kind_id
        if mask.any():
            probs[mask] = w_kind[kind_id - 1] * (rw[mask] / rw[mask].sum())
    total = probs.sum()
    if total <= 0:
        raise ValueError("moment_starts found no anchors with positive weight")
    keep_p = probs > 0
    a, s, probs = a[keep_p], s[keep_p], probs[keep_p] / total
    cdf = np.cumsum(probs, dtype=np.float64).astype(np.float32)
    cdf[-1] = 1.0
    return a, s, cdf


def load_moment_starts(
    path,
    clip_start,
    clip_end,
    weights,
    *,
    num_frames: int | None = None,
    long_split: int = 150,
    cache_dir: str | Path | None = None,
    cache_mode: str = "readwrite",
    library_sha256: str = "",
):
    """Cached wrapper around ``moment_starts`` keyed by file stat, clip count, library hash, and weights."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"--practice_moment_path not found: {p}")
    st = p.stat()
    key = hashlib.sha256(
        json.dumps(
            {
                "v": 1,
                "path": str(p),
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "num_frames": int(num_frames) if num_frames is not None else -1,
                "library_sha256": str(library_sha256 or ""),
                "n_clips": len(clip_start),
                "weights": [float(w) for w in weights],
                "long_split": int(long_split),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    mode = (cache_mode or "off").strip().lower()
    if mode in ("1", "true", "yes"):
        mode = "readwrite"
    elif mode in ("0", "", "false", "no"):
        mode = "off"
    cache_path = (Path(cache_dir).expanduser() / f"moments_{key[:24]}.npz") if (cache_dir and mode != "off") else None
    if cache_path is not None and mode in ("readwrite", "readonly") and cache_path.is_file():
        try:
            with np.load(cache_path) as z:
                a, s, cdf = z["anchors"], z["starts"], z["cdf"]
                cached_n = int(z["num_frames"])
            if (
                a.ndim == 1
                and a.shape == s.shape == cdf.shape
                and len(a) > 0
                and float(cdf[-1]) == 1.0
                and (num_frames is None or cached_n == int(num_frames))
            ):
                return a.astype(np.int32, copy=False), s.astype(np.int32, copy=False), cdf.astype(np.float32, copy=False)
        except Exception:
            pass
    raw = np.load(p, mmap_mode="r")
    if raw.ndim == 2 and raw.shape[1] == 4:
        if num_frames is None:
            raise ValueError("2D compact moments.npy requires num_frames")
        kinds = np.zeros(int(num_frames), dtype=np.uint8)
        rows = np.asarray(raw, dtype=np.int64)
        cs = np.asarray(clip_start, dtype=np.int64)
        for kd, cid, s0, s1 in rows[(rows[:, 0] > 0) & (rows[:, 0] <= 6)]:
            if 0 <= cid < len(cs):
                kinds[cs[cid] + s0 : cs[cid] + s1 + 1] = kd
    else:
        kinds = raw
    if num_frames is not None and len(kinds) != int(num_frames):
        raise ValueError(f"--practice_moment_path length {len(kinds)} != motion.num_frames {num_frames}")
    a, s, cdf = moment_starts(kinds, clip_start, clip_end, weights, long_split=long_split)
    if cache_path is not None and mode in ("readwrite", "refresh"):
        tmp = cache_path.parent / f".{cache_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("wb") as f:
                np.savez(f, anchors=a, starts=s, cdf=cdf, num_frames=np.int64(len(kinds)))
            os.replace(tmp, cache_path)
        except OSError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    return a, s, cdf


def posture_starts(path, clip_start, clip_end):
    """Load int32 (K, 4) rows (posture, clip, first_step, last_step) into equal-per-posture start spans and CDF."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"--practice_posture_path not found: {p}")
    rows = np.asarray(np.load(p), np.int64)
    if rows.ndim != 2 or rows.shape[1] != 4 or len(rows) == 0:
        raise ValueError(f"--practice_posture_path expects nonempty (K, 4) array, got {rows.shape}")
    cs = np.asarray(clip_start, np.int64)
    ce = np.asarray(clip_end, np.int64)
    post, cid, first_s, last_s = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    ok = (cid >= 0) & (cid < len(cs))
    post, cid, first_s, last_s = post[ok], cid[ok], first_s[ok], last_s[ok]
    lo = np.clip(cs[cid] + first_s, cs[cid], ce[cid])
    hi = np.clip(cs[cid] + last_s, lo, ce[cid])
    _, inv, counts = np.unique(post, return_inverse=True, return_counts=True)
    probs = (1.0 / len(counts)) * (1.0 / counts[inv])
    cdf = np.cumsum(probs, dtype=np.float64).astype(np.float32)
    cdf[-1] = 1.0
    return cs[cid].astype(np.int32), lo.astype(np.int32), hi.astype(np.int32), cdf


class Practice:
    """``family``: the family of every clip. The settings live in the state, so runs that differ in them share a program."""

    def __init__(self, motion, family, share=0.4, size_power=1.0, risk_power=1.0, decay=0.9995, clip_prior=1.0, repeat=0.0, fail_lead: int = 0,
                 ascent_share: float = 0.0, margin_power: int = 0, low_end_share: float = 0.0,
                 deep_share: float = 0.0, deep=None, real: bool = False, even: bool = False,
                 moments=None, moment_share: float = 0.0, moment_lead: tuple[int, int] = (75, 145),
                 moment_imag_lead: tuple[int, int] | None = None,
                 real_imag_lead: tuple[int, int] | None = None, deep_first: bool = False,
                 postures=None, posture_share: float = 0.0):
        family = np.unique(np.asarray(family), return_inverse=True)[1].astype(np.int32)
        assert len(family) == len(motion.clip_start), "one family per clip"
        self.family, self.twin = jnp.asarray(family), jnp.asarray(twins(list(motion.names)))
        self.size = jnp.asarray(np.bincount(family), jnp.float32)
        self.fail_lead = int(fail_lead)
        self.margin_power = margin_power
        self.ascent_share = ascent_share
        self.low_end_share = low_end_share
        self.deep_share = deep_share
        self.deep_first = deep_first
        self.even = even  # room in the state for the list of the clips that share the practice starts equally (``evenly``)
        self.real = real  # room in the state for the falls of a pass in the real simulator (real_pass.RealPass)
        self.real_imag_lead = None if real_imag_lead is None else (int(real_imag_lead[0]), int(real_imag_lead[1]))
        if deep_share:  # ``deep``: True for the clips whose first frame lies deep in the floor (floor.Floor)
            self.deep = jnp.asarray(np.flatnonzero(deep), jnp.int32)
        if ascent_share:
            self.ascents = jnp.asarray(ascent_clips(motion.root_p[:, 2], motion.clip_end))
        if low_end_share:
            self.low_ends = jnp.asarray(low_end_clips(motion.root_p[:, 2], motion.clip_start, motion.clip_end))
        self.settings = {"share": share, "size_power": size_power, "risk_power": risk_power, "decay": decay, "clip_prior": clip_prior, "repeat": repeat}
        self.moment = moments is not None
        if self.moment:
            ma, ms, mc = moments
            self.moment_anchor = jnp.asarray(ma, jnp.int32)
            self.moment_start = jnp.asarray(ms, jnp.int32)
            self.moment_cdf = jnp.asarray(mc, jnp.float32)
            self.moment_lead = (int(moment_lead[0]), int(moment_lead[1]))
            self.moment_imag_lead = (0, int(moment_lead[1])) if moment_imag_lead is None else (int(moment_imag_lead[0]), int(moment_imag_lead[1]))
            self.settings["moment_share"] = float(moment_share)
        self.posture = postures is not None
        if self.posture:
            pcs, pa, pb, pc = postures
            self.posture_cstart = jnp.asarray(pcs, jnp.int32)
            self.posture_start = jnp.asarray(pa, jnp.int32)
            self.posture_end = jnp.asarray(pb, jnp.int32)
            self.posture_cdf = jnp.asarray(pc, jnp.float32)
            self.settings["posture_share"] = float(posture_share)

    @staticmethod
    def phase(spec):
        """One optional change of the sampling distribution, passed as data to the actor."""
        if not spec:
            return jnp.int32(-1), {}
        parts = spec.split(",")
        try:
            if len(parts) == 4:
                when, share, risk, size = parts
                values = dict(share=float(share), risk_power=float(risk), size_power=float(size))
            elif len(parts) == 5:
                when, share, risk, size, moment_share = parts
                values = dict(share=float(share), risk_power=float(risk), size_power=float(size), moment_share=float(moment_share))
                if not 0 <= values["moment_share"] <= 1:
                    raise ValueError("moment_share must be in [0, 1]")
            else:
                raise ValueError("bad arity")
            start = int(when)
        except ValueError as exc:
            raise ValueError("practice_next expects iteration,share,risk,size[,moment_share]") from exc
        if not 0 < start <= np.iinfo(np.int32).max or not 0 <= values["share"] <= 1:
            raise ValueError("practice_next needs a positive iteration and share in [0, 1]")
        if any(not np.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("practice_next needs finite nonnegative exponents")
        return jnp.int32(start), {k: jnp.float32(v) for k, v in values.items()}

    @staticmethod
    def schedule(s, iteration, phase):
        """Change only sampling weights. Keep evidence for every clip and its mirror."""
        start, new = phase
        return {**s, **{k: jnp.where(iteration >= start, v, s[k]) for k, v in new.items() if k in s}}

    def inputs(self):
        return {k: jnp.float32(v) for k, v in self.settings.items()}

    def init(self, settings=None):
        zero = jnp.zeros(len(self.family))
        st = {"falls": zero, "distance": zero, **{k: jnp.float32(v) for k, v in (settings or self.settings).items()}}
        if self.fail_lead > 0:
            st["fail_off"] = jnp.full(len(self.family), -1, jnp.int32)
        if self.even:
            st |= self.evenly(())
        return {**st, **self.fell_for_real((), (), 0.0)} if self.real else st

    def evenly(self, clips):
        """The part of the state that spreads the practice starts evenly over ``clips``. Without clips the risk rule goes on."""
        listed = np.zeros(len(self.family), np.float32)
        listed[np.asarray(clips, np.int64)] = 1.0 / max(len(clips), 1)
        return {"even": jnp.asarray(listed), "even_on": jnp.bool_(len(clips) > 0)}

    @staticmethod
    def fell_for_real(clips, weight, share, fall=None, lead=(0, 0)):
        """The part of the state that gives ``share`` of all starts to ``clips``, in proportion to their ``weight`` (the REAL heaviest).
        Without clips nothing changes. ``fall``: the control step of every clip's fall, ``lead``: how many steps before it the starts lie."""
        clips, weight = np.asarray(clips, np.int32), np.asarray(weight, np.float64)
        top = np.argsort(-weight, kind="stable")[:REAL]
        top = top[weight[top] > 0]
        fall = np.zeros(len(clips), np.int32) if fall is None else np.asarray(fall, np.int32)
        cdf = np.cumsum(weight[top]) / max(weight[top].sum(), 1e-12)
        cdf[-1:] = 1.0  # against rounding
        return {"real_share": jnp.float32(share if len(top) else 0.0), "real_clips": jnp.asarray(np.pad(clips[top], (0, REAL - len(top))), jnp.int32),
                "real_fall": jnp.asarray(np.pad(fall[top], (0, REAL - len(top))), jnp.int32), "real_lead": jnp.asarray(lead, jnp.int32),
                "real_cdf": jnp.asarray(np.pad(cdf, (0, REAL - len(top)), constant_values=1.0), jnp.float32)}  # fmt: skip

    def risk(self, s):
        """P(fall) of every clip. ``clip_prior``: how many clips of tracking the family's rate is worth against the clip's own."""
        total = lambda x: careful_add(jnp.zeros(len(self.size), x.dtype), self.family, x)  # noqa: E731
        library = (s["falls"].sum() + 1) / (s["distance"].sum() + 1)
        family = ((total(s["falls"]) + library) / (total(s["distance"]) + 1))[self.family]
        own = (s["falls"][self.twin] + s["clip_prior"] * family) / (s["distance"][self.twin] + s["clip_prior"])
        return 1 - jnp.exp(-own)

    def chance(self, s):
        """Per-clip practice probability. When ``repeat > 0``, caps each clip at ``repeat / N`` (overflow returns to uniform)."""
        w = self.size[self.family] ** (s["size_power"] - 1) * self.risk(s) ** s["risk_power"]
        p = s["share"] * w / jnp.maximum(w.sum(), 1e-12)
        if self.even:
            p = jnp.where(s["even_on"], s["share"] * s["even"], p)
        return jnp.where(s["repeat"] > 0.0, jnp.minimum(p, s["repeat"] / len(w)), p)

    def sample(self, motion, s, key, n, spread=False, imagined: bool = False):
        """``n`` start frames. Without fail_lead, half of the practice starts at frame 0; with fail_lead > 0, clips with a
        recorded fail_off draw 40% frame 0, 45% [lead/2 .. lead+25] frames before fail_off, and 15% uniform inside the clip.
        ``imagined``: starts of imagined rollouts. They are too short to reach a fall from its cause, so together they cover the whole way."""
        if self.fail_lead > 0:
            k_share, k_clip, k_frame, k_head, k_lead = jax.random.split(key, 5)
        else:
            k_share, k_clip, k_frame, k_head = jax.random.split(key, 4)
        cdf = jnp.cumsum(self.chance(s))
        if spread:
            practise, clip = _reference_grid(cdf, k_clip, k_share, n)
        else:
            u = jax.random.uniform(k_clip, (n,))
            practise = jax.random.uniform(k_share, (n,)) < cdf[-1]
            clip = jnp.where(practise, _pick(cdf, u), _below(u, len(cdf)))
        start = motion.clip_start[clip]
        inside = start + _below(jax.random.uniform(k_frame, (n,)), motion.clip_end[clip] - start)
        if self.fail_lead > 0:
            u_loc = jax.random.uniform(k_head, (n,))
            off = s["fail_off"][self.twin[clip]]
            lo_lead = self.fail_lead // 2
            span_lead = max(self.fail_lead + 25 - lo_lead + 1, 1)
            lead_draw = lo_lead + jax.random.randint(k_lead, (n,), 0, span_lead)
            max_off = jnp.maximum(motion.clip_end[clip] - start - 1, 0)
            lead_f = start + jnp.clip(off - lead_draw, 0, max_off)
            loc_off = jnp.where(u_loc < 0.40, start, jnp.where(u_loc < 0.85, lead_f, inside))
            loc_no_off = jnp.where(u_loc < 0.5, start, inside)
            chosen = jnp.where(practise, jnp.where(off >= 0, loc_off, loc_no_off), inside)
        else:
            chosen = jnp.where(practise & (jax.random.uniform(k_head, (n,)) < 0.5), start, inside)
        if self.ascent_share and not self.low_end_share:
            k_draw, k_start, k_blend = jax.random.split(jax.random.fold_in(key, 731), 3)
            clip = self.ascents[_below(jax.random.uniform(k_draw, (n,)), len(self.ascents))]
            start = motion.clip_start[clip]
            frame = start + _below(jax.random.uniform(k_start, (n,)), motion.clip_end[clip] - start)
            chosen = jnp.where(jax.random.uniform(k_blend, (n,)) < self.ascent_share, frame, chosen)
        elif self.low_end_share:
            k_draw, k_start, k_blend = jax.random.split(jax.random.fold_in(key, 731), 3)
            u_blend = jax.random.uniform(k_blend, (n,))
            if self.ascent_share:
                clip_a = self.ascents[_below(jax.random.uniform(k_draw, (n,)), len(self.ascents))]
                start_a = motion.clip_start[clip_a]
                frame_a = start_a + _below(jax.random.uniform(k_start, (n,)), motion.clip_end[clip_a] - start_a)
                chosen = jnp.where(u_blend < self.ascent_share, frame_a, chosen)
            k_ldraw, k_lstart = jax.random.split(jax.random.fold_in(key, 739), 2)
            clip_l = self.low_ends[_below(jax.random.uniform(k_ldraw, (n,)), len(self.low_ends))]
            start_l = motion.clip_start[clip_l]
            frame_l = start_l + _below(jax.random.uniform(k_lstart, (n,)), motion.clip_end[clip_l] - start_l)
            chosen = jnp.where((u_blend >= self.ascent_share) & (u_blend < self.ascent_share + self.low_end_share), frame_l, chosen)
        if self.deep_share:
            # Every such clip is equally likely whatever its falls, so one that is never learned cannot push the others out.
            k_use, k_which, k_head, k_frame = jax.random.split(jax.random.fold_in(key, 1511), 4)
            clip = self.deep[_below(jax.random.uniform(k_which, (n,)), len(self.deep))]
            start = motion.clip_start[clip]
            inside = start + _below(jax.random.uniform(k_frame, (n,)), motion.clip_end[clip] - start)
            frame = jnp.where(jax.random.uniform(k_head, (n,)) < 0.5, start, inside)
            # For these clips the first contact can launch the robot into the air.
            # Collect that transition and still imagine from later in the clip.
            if self.deep_first and not imagined:
                frame = start
            chosen = jnp.where(jax.random.uniform(k_use, (n,)) < self.deep_share, frame, chosen)
        if self.moment and self.posture:
            k_mix, k_mw, k_ml = jax.random.split(jax.random.fold_in(key, 3167), 3)
            k_pw, k_pos, k_pl = jax.random.split(jax.random.fold_in(key, 4219), 3)
            u_mix = jax.random.uniform(k_mix, (n,))
            mrow = _pick(self.moment_cdf, jax.random.uniform(k_mw, (n,)))
            low, high = self.moment_imag_lead if imagined else self.moment_lead
            u_lead = jax.random.uniform(k_ml, (n,))
            mframe = jnp.maximum(self.moment_start[mrow], self.moment_anchor[mrow] - low - _below(u_lead, high - low + 1))
            prow = _pick(self.posture_cdf, jax.random.uniform(k_pw, (n,)))
            lo, hi = self.posture_start[prow], self.posture_end[prow]
            pose = lo + _below(jax.random.uniform(k_pos, (n,)), hi - lo + 1)
            pframe = jnp.maximum(self.posture_cstart[prow], pose - _below(jax.random.uniform(k_pl, (n,)), 146))
            m_sh, p_sh = s["moment_share"], s["posture_share"]
            chosen = jnp.where(u_mix < m_sh, mframe, jnp.where(u_mix < m_sh + p_sh, pframe, chosen))
        elif self.moment:
            k_use, k_which, k_lead = jax.random.split(jax.random.fold_in(key, 3167), 3)
            row = _pick(self.moment_cdf, jax.random.uniform(k_which, (n,)))
            low, high = self.moment_imag_lead if imagined else self.moment_lead
            u_lead = jax.random.uniform(k_lead, (n,))
            frame = jnp.maximum(self.moment_start[row], self.moment_anchor[row] - low - _below(u_lead, high - low + 1))
            chosen = jnp.where(jax.random.uniform(k_use, (n,)) < s["moment_share"], frame, chosen)
        elif self.posture:
            k_use, k_which, k_pos, k_pl = jax.random.split(jax.random.fold_in(key, 4219), 4)
            row = _pick(self.posture_cdf, jax.random.uniform(k_which, (n,)))
            lo, hi = self.posture_start[row], self.posture_end[row]
            pose = lo + _below(jax.random.uniform(k_pos, (n,)), hi - lo + 1)
            frame = jnp.maximum(self.posture_cstart[row], pose - _below(jax.random.uniform(k_pl, (n,)), 146))
            chosen = jnp.where(jax.random.uniform(k_use, (n,)) < s["posture_share"], frame, chosen)
        if self.real:  # the clips that fell in the real simulator by their weights, half of their starts at frame 0
            k_use, k_which, k_head, k_frame = jax.random.split(jax.random.fold_in(key, 2153), 4)
            row, u = _pick(s["real_cdf"], jax.random.uniform(k_which, (n,))), jax.random.uniform(k_frame, (n,))
            clip = s["real_clips"][row]
            start = motion.clip_start[clip]
            inside = start + _below(u, motion.clip_end[clip] - start)
            frame = jnp.where(jax.random.uniform(k_head, (n,)) < 0.5, start, inside)
            if imagined and self.real_imag_lead is not None:
                low, high = self.real_imag_lead
                use_before = s["real_lead"][1] > 0
            else:
                low, high = s["real_lead"][0] * (not imagined), s["real_lead"][1]
                use_before = high > 0
            before = start + jnp.maximum(s["real_fall"][row] - low - _below(u, high - low + 1), 0)
            frame = jnp.where(use_before, before, frame)
            chosen = jnp.where(jax.random.uniform(k_use, (n,)) < s["real_share"], frame, chosen)
        return chosen

    def update(self, motion, s, frame, steps, fell, done, peak=None):
        """Books the episodes that ended in this control step (``frame``: where, ``steps``: after how many)."""
        clip = motion.clip_id[jnp.minimum(frame, motion.num_frames - 1)]
        part = steps / jnp.maximum(motion.clip_end[clip] - motion.clip_start[clip], 1)
        if self.fail_lead > 0:
            n_clips = len(self.family)
            hit = jnp.asarray(done, jnp.bool_) & (jnp.asarray(fell) > 0)
            dst = jnp.where(hit, self.twin[clip], n_clips)
            off = jnp.maximum(frame - motion.clip_start[clip], 0).astype(jnp.int32)
            s = {**s, "fail_off": s["fail_off"].at[dst].set(off, mode="drop")}
        # A near miss may change sampling odds but must never overwrite a real fall location.
        if self.margin_power:
            partial = 0.5 * jnp.clip(peak, 0., 1.) ** self.margin_power
            fell = jnp.where(fell, 1., partial)
        return self.book(s, self.twin[clip], jnp.where(done, fell, 0.0), jnp.where(done, part, 0.0), s["decay"])

    def screened(self, s, score, worst_off=None):
        """Books a pass of the world-model screen. ``score``: its verdict per clip, nan for clips it did not play (screen.Screen).
        Against the simulator, 0.2 % of the clips scored 0.6-0.9 fall, 0.9 % of 0.9-1.2, 7 % of 1.2-2 and 80 % above 2: the curve below."""
        if self.fail_lead > 0 and worst_off is not None:
            n_clips = len(self.family)
            dst = jnp.where(score > 0.8, self.twin, n_clips)
            s = {**s, "fail_off": s["fail_off"].at[dst].set(jnp.asarray(worst_off, jnp.int32), mode="drop")}
        p, played = jnp.clip(jax.nn.sigmoid(4 * (score - 2.15)), 0, 0.95), ~jnp.isnan(score)
        return self.book(s, self.twin, jnp.where(played, -jnp.log1p(-p), 0.0), played.astype(jnp.float32), 1.0)

    @staticmethod
    def book(s, clip, falls, distance, decay):
        add = lambda x, v: careful_add(x * decay, clip, v)  # noqa: E731
        return {**s, "falls": add(s["falls"], falls), "distance": add(s["distance"], distance)}


def _reference_grid(cdf, shift_key, order_key, n):
    """Systematic sampling from the mixture of practice and uniform reference starts.

    Each batch covers the unit interval at spacing 1/n. A shared random offset
    and a random order keep the marginal law of each start unchanged.
    """
    rank = jax.random.permutation(order_key, n)
    u = (rank + jax.random.uniform(shift_key)) / n
    u = jnp.minimum(u, jnp.float32(1. - 2**-24))
    mass = cdf[-1]
    practice = u < mass
    chosen = jnp.searchsorted(cdf, u, side="right", method="scan_unrolled").clip(0, len(cdf) - 1)
    ordinary = (u - mass).clip(0., 1.) / jnp.maximum(1. - mass, 2**-24)
    return practice, jnp.where(practice, chosen, _below(ordinary, len(cdf)))


def _pick(cdf, u):
    """The clip whose piece of the running sum ``cdf`` holds the share ``u`` of the total. Unrolled, the search is one kernel; by
    default it is a loop on the card, with four launches in each of its 17 rounds."""
    return jnp.searchsorted(cdf, u * cdf[-1], side="right", method="scan_unrolled").clip(0, len(cdf) - 1)


def _below(u, n):
    """Uniform integers in [0, n) from uniform numbers in [0, 1)."""
    return jnp.minimum((u * n).astype(jnp.int32), jnp.maximum(n - 1, 0))
