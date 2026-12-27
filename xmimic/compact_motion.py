"""Compact BONES-SEED motion library (`166 B/frame`) with mmap loading, safe clipping, and barrier-fused lookahead.

Memory layout per frame (no goaltab, no precomputed tracked-body FK):
  root_p    : float32 (F, 3)   = 12 B
  rest_fp16 : float16 (F, 73)  = 146 B  [root_R(9), root_v(3), root_w(3), q(29), qd(29)]
  clip_id   : int32   (F,)     = 4 B
  frame_bin : int32   (F,)     = 4 B
Total: 166 B/frame (~8.62 GB for 51.9M BONES-SEED frames, vs 213.6 GB for Motion + goaltab).

Bin layout matches MimicNow's rule:
  For clip length L = end - start + 1 (L >= 2), n_bins = max(1, ceil((L - 1) / 50)).
  Resets cap strictly at clip_end - 1 so no dead final bin is created when L % 50 == 1.
"""

from __future__ import annotations

import dataclasses
import json
import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .compact_io import CompactRead
from .rot import mat_to_6d, mm3, mv3, tr3, yaw_mat

BIN_FRAMES = 50
GOAL_Q_OFFSET = 15  # index of q(f+1) inside each K-frame goal block


def decode_ref_state(p, rest, num_joints: int):
    """Decode (p, R, v, w, q, qd) in float32 from pre-fetched (p, rest) arrays."""
    r = rest.astype(jnp.float32)
    R = r[..., :9].reshape(r.shape[:-1] + (3, 3))
    v = r[..., 9:12]
    w = r[..., 12:15]
    q = r[..., 15 : 15 + num_joints]
    qd = r[..., 15 + num_joints : 15 + 2 * num_joints]
    return p.astype(jnp.float32), R, v, w, q, qd


@partial(jax.tree_util.register_dataclass,
         data_fields=["root_p", "rest_fp16", "clip_id", "clip_start", "clip_end", "bin_clip", "bin_start", "frame_bin"],
         meta_fields=["names", "num_frames", "num_bins", "num_joints", "library_sha256", "is_compact"])  # fmt: skip
@dataclasses.dataclass
class CompactMotion:
    """Compact concatenated motion library suitable for 1x and 4x H100 BONES-SEED training."""

    root_p: jax.Array
    rest_fp16: jax.Array
    clip_id: jax.Array
    clip_start: jax.Array
    clip_end: jax.Array
    bin_clip: jax.Array
    bin_start: jax.Array
    frame_bin: jax.Array
    names: tuple
    num_frames: int
    num_bins: int
    num_joints: int
    library_sha256: str = ""
    is_compact: bool = True

    def goal_dim(self, K: int) -> int:
        return K * (3 + 6 + 3 + 3 + 2 * self.num_joints)

    def ref_root(self, f):
        p = self.root_p[f]
        R = self.rest_fp16[f, :9].astype(jnp.float32).reshape(f.shape + (3, 3))
        return p, R

    def ref_root_R(self, f):
        return self.rest_fp16[f, :9].astype(jnp.float32).reshape(f.shape + (3, 3))

    def ref_state(self, f):
        """Decode (p, R, v, w, q, qd) in float32 AFTER gathering compact storage rows."""
        J = self.num_joints
        p = self.root_p[f]
        r = self.rest_fp16[f].astype(jnp.float32)
        R = r[..., :9].reshape(f.shape + (3, 3))
        v = r[..., 9:12]
        w = r[..., 12:15]
        q = r[..., 15 : 15 + J]
        qd = r[..., 15 + J : 15 + 2 * J]
        return p, R, v, w, q, qd

    def ref_q(self, f):
        J = self.num_joints
        return self.rest_fp16[f, 15 : 15 + J].astype(jnp.float32)

    def reference_bodies(self, f, kin):
        """Compute tracked-body (bp, bR, bv, bw) on the fly via Kinematics.forward."""
        return kin.forward(*self.ref_state(f))

    def future_frames(self, f, K: int):
        """K frames after f, clamped strictly to the originating clip's last frame."""
        end = self.clip_end[self.clip_id[f]]
        fut = f[..., None] + jnp.arange(1, K + 1, dtype=f.dtype)
        return jnp.minimum(fut, end[..., None])

    def _local_from_rest(self, rest_f32):
        J = self.num_joints
        R = rest_f32[..., :9].reshape(rest_f32.shape[:-1] + (3, 3))
        Rt = tr3(R)
        v_loc = mv3(Rt, rest_f32[..., 9:12])
        w_loc = mv3(Rt, rest_f32[..., 12:15])
        return jnp.concatenate((v_loc, w_loc, rest_f32[..., 15 : 15 + J], jnp.float32(0.1) * rest_f32[..., 15 + J : 15 + 2 * J]), -1)

    def goal(self, f, K: int):
        """Single-step lookahead goal (..., K * (15 + 2J)), exact match to Motion.goal."""
        fut = self.future_frames(f, K)
        p_now = self.root_p[f]
        R_now = self.rest_fp16[f, :9].astype(jnp.float32).reshape(f.shape + (3, 3))
        p_fut = self.root_p[fut]
        rest_fut = self.rest_fp16[fut].astype(jnp.float32)
        R_fut = rest_fut[..., :9].reshape(fut.shape + (3, 3))
        Ht = tr3(yaw_mat(R_now))[..., None, :, :]
        dp = mv3(Ht, p_fut - p_now[..., None, :])
        rot = mat_to_6d(mm3(Ht, R_fut))
        local = self._local_from_rest(rest_fut)
        return jnp.concatenate((dp, rot, local), -1).reshape(f.shape + (-1,))

    def _goal_window_core(self, first, H: int, K: int, once: bool = False):
        last = self.clip_end[self.clip_id[first]]
        t_all = jnp.arange(H + K + 1, dtype=first.dtype)[:, None]
        idx = jnp.minimum(first[None, :] + t_all, last[None, :])
        p = self.root_p[idx]
        rest = self.rest_fp16[idx].astype(jnp.float32)
        R = rest[..., :9].reshape(idx.shape + (3, 3))
        local = self._local_from_rest(rest)
        p, R, local, rest = jax.lax.optimization_barrier((p, R, local, rest))

        step = jnp.arange(H + 1, dtype=jnp.int32)[:, None]
        look = jnp.arange(1, K + 1, dtype=jnp.int32)[None, :]
        w_idx = step + look  # (H + 1, K)
        # Index axis 0 with (H + 1, K) -> (H + 1, K, B, ...); swapaxes(1, 2) -> (H + 1, B, K, ...)
        p_fut = jnp.swapaxes(p[w_idx], 1, 2)
        R_fut = jnp.swapaxes(R[w_idx], 1, 2)
        loc_fut = jnp.swapaxes(local[w_idx], 1, 2)

        p_now = p[: H + 1]
        R_now = R[: H + 1]
        Ht = tr3(yaw_mat(R_now))[:, :, None, :, :]
        dp = mv3(Ht, p_fut - p_now[:, :, None, :])
        rot = mat_to_6d(mm3(Ht, R_fut))
        if once:  # else every kernel that reads the goals turns the frames again, for each of their numbers
            dp, rot = jax.lax.optimization_barrier((dp, rot))
        G_all = jnp.concatenate((dp, rot, loc_fut), -1).reshape(H + 1, first.shape[0], -1)
        valid = (first[None, :] + jnp.arange(H + 1, dtype=first.dtype)[:, None]) <= last[None, :]
        return G_all, R_now, valid, p_now, rest[: H + 1]

    def goal_window(self, first, H: int, K: int):
        """Barrier-fused trajectory lookahead (2.28x faster on 51.9M rows).

        Gathers [H + K + 1, B, 76] once clamped to each row's originating clip_end, computes local
        velocities once, inserts optimization_barrier so XLA does not recompute gathers across K shifts,
        and returns:
          G_all : (H + 1, B, K * (15 + 2J))  goals for frames first .. first + H
          R_ref : (H + 1, B, 3, 3)           reference root rotations for first .. first + H
          valid : (H + 1, B)                 bool mask (first + step <= clip_end)
        """
        G_all, R_now, valid, _, _ = self._goal_window_core(first, H, K)
        return G_all, R_now, valid

    def goal_window_with_ref(self, first, H: int, K: int, once: bool = False):
        """Like ``goal_window``, also returning pre-fetched ``(ref_p_all, ref_rest_all)`` for frames ``first .. first + H``."""
        return self._goal_window_core(first, H, K, once)


def _build_bins_np(lengths: np.ndarray, clip_starts: np.ndarray, bin_frames: int = BIN_FRAMES):
    """Build exact ceil((L - 1) / bin_frames) bins per clip (no dead final bin at L = 51, 101)."""
    counts = np.maximum(1, (np.maximum(lengths - 1, 0) + bin_frames - 1) // bin_frames).astype(np.int32)
    total_bins = int(counts.sum())
    bin_clip = np.repeat(np.arange(len(lengths), dtype=np.int32), counts)
    # Per-bin offset within clip
    bin_group_start = np.cumsum(counts, dtype=np.int64) - counts
    local_bin = np.arange(total_bins, dtype=np.int64) - np.repeat(bin_group_start, counts)
    bin_start = (clip_starts[bin_clip].astype(np.int64) + local_bin * bin_frames).astype(np.int32)
    # Assign frame_bin for every frame; clamp final frame (clip_end) to the clip's last valid bin
    total_frames = int(lengths.sum())
    clip_id = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    local_frame = np.arange(total_frames, dtype=np.int64) - np.repeat(clip_starts, lengths)
    max_local_bin = counts[clip_id] - 1
    f_local_bin = np.minimum(local_frame // bin_frames, max_local_bin).astype(np.int32)
    frame_bin = (bin_group_start[clip_id] + f_local_bin).astype(np.int32)
    return clip_id, bin_clip, bin_start, frame_bin, counts


def sample_bin_frames_safe(motion: CompactMotion, bins: jax.Array, key: jax.Array, bin_frames: int = BIN_FRAMES):
    """Sample frames in [bin_start, min(bin_start + bin_frames, clip_end)) so f <= clip_end - 1 strictly."""
    start = motion.bin_start[bins]
    end = jnp.minimum(start + bin_frames, motion.clip_end[motion.bin_clip[bins]])
    span = jnp.maximum(end - start, 1)
    return start + jnp.minimum((jax.random.uniform(key, bins.shape) * span.astype(jnp.float32)).astype(jnp.int32), span - 1)


def sample_valid_starts_safe(motion: CompactMotion, buf_f: jax.Array, key: jax.Array, B: int, H: int):
    """Safe replacement for fast.py:394 start selection (never pads invalid rows, handles zero-valid batches).

    buf_f: (M,) candidate frame indices (e.g. from 2*B replay draws).
    Returns:
      sel_idx : (B,) indices into buf_f. When >= 1 valid start (f + H <= clip_end) exists, samples valid rows
                (exact prefix when >= B valid, resampled with replacement when 0 < n_valid < B).
                When 0 valid starts exist (all clips <= H), falls back to the first B rows clamped downstream.
      n_valid : () int32 count of valid rows in buf_f.
    """
    end = motion.clip_end[motion.clip_id[buf_f]]
    ok = (buf_f + H) <= end
    n_valid = jnp.sum(ok).astype(jnp.int32)
    order = jnp.argsort((~ok).astype(jnp.int32), stable=True)
    # If n_valid >= B: exact stable top-B valid indices (matches fast.py when plenty valid)
    # If 0 < n_valid < B: wrap/sample uniformly over valid positions [0, n_valid)
    k_rep = jax.random.randint(key, (B,), 0, jnp.maximum(n_valid, 1))
    pos_fill = jnp.where(jnp.arange(B, dtype=jnp.int32) < n_valid, jnp.arange(B, dtype=jnp.int32), k_rep)
    sel_valid = order[pos_fill]
    sel_fallback = jnp.arange(B, dtype=jnp.int32) % buf_f.shape[0]
    sel_idx = jnp.where(n_valid > 0, sel_valid, sel_fallback)
    return sel_idx, n_valid


def from_arrays(states_f32: np.ndarray, lengths: np.ndarray, names=None, num_joints: int = 29, library_sha256: str = "", device=None) -> CompactMotion:
    """Build a CompactMotion from concatenated (F, 76) float32 states and per-clip lengths (unit tests & dev)."""
    lengths = np.asarray(lengths, dtype=np.int32)
    assert states_f32.shape == (int(lengths.sum()), 18 + 2 * num_joints), f"bad shape {states_f32.shape}"
    assert np.all(lengths >= 2), "all clips must have at least 2 frames"
    clip_starts = (np.cumsum(lengths, dtype=np.int64) - lengths).astype(np.int32)
    clip_ends = (clip_starts + lengths - 1).astype(np.int32)
    clip_id, bin_clip, bin_start, frame_bin, _ = _build_bins_np(lengths, clip_starts)
    root_p = np.ascontiguousarray(states_f32[:, :3], dtype=np.float32)
    rest_fp16 = np.ascontiguousarray(states_f32[:, 3:], dtype=np.float16)
    if names is None:
        names = tuple(f"clip_{i}" for i in range(len(lengths)))
    put = (lambda x: jax.device_put(x, device)) if device is not None else jnp.asarray
    return CompactMotion(
        root_p=put(root_p),
        rest_fp16=put(rest_fp16),
        clip_id=put(clip_id),
        clip_start=put(clip_starts),
        clip_end=put(clip_ends),
        bin_clip=put(bin_clip),
        bin_start=put(bin_start),
        frame_bin=put(frame_bin),
        names=tuple(names),
        num_frames=int(lengths.sum()),
        num_bins=int(len(bin_start)),
        num_joints=int(num_joints),
        library_sha256=library_sha256,
    )


def _read_clip_filter(clip_list_path: str) -> set[str]:
    keep = set()
    with open(clip_list_path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            keep.add(s)
            if s.endswith(".csv"):
                # Archive path g1/csv/<date>/<name>.csv -> seed_<date>__<name>
                parts = s[:-4].split("/")
                if len(parts) >= 2:
                    keep.add(f"seed_{parts[-2]}__{parts[-1]}")
    return keep


def load_compact_dir(compact_dir: str, device=None, threads: int = 32) -> CompactMotion:
    """Load pre-packed CompactMotion .npy arrays via parallel preadv (~1.3 s for 7.4 GB on C43)."""
    return finish_compact(CompactRead(compact_dir, threads), device)


def finish_compact(read: CompactRead, device=None) -> CompactMotion:
    """The library on ``device`` from a read that may have started long ago. The copies may still run: JAX waits where it must."""
    put = (lambda x: jax.device_put(x, device)) if device is not None else jnp.asarray
    arrays, meta = (read if read.placed else read.place(put)).take()
    return CompactMotion(
        **arrays,
        names=tuple(meta["names"]),
        num_frames=int(meta["num_frames"]),
        num_bins=int(meta["num_bins"]),
        num_joints=int(meta["num_joints"]),
        library_sha256=str(meta.get("library_sha256", "")),
        is_compact=True,
    )


def load_bones_store(
    motion_dir: str,
    clip_list: str | None = None,
    limit: int | None = None,
    chunk_rows: int = 131072,
    device=None,
    threads: int = 32,
) -> CompactMotion:
    """Load MimicNow's prepared g1_50hz/{states.npy, library.json} into compact 166 B/frame device arrays.

    Uses the pre-packed ``compact/`` fast path (~1.3 s) when available and unfiltered; otherwise streams
    chunks from mmap'd states.npy directly into fp32 root_p and fp16 rest_fp16.
    """
    compact_dir = os.path.join(motion_dir, "compact")
    if clip_list is None and limit is None and os.path.isdir(compact_dir) and os.path.exists(os.path.join(compact_dir, "meta.json")):
        return load_compact_dir(compact_dir, device=device, threads=threads)
    lib_path = os.path.join(motion_dir, "library.json")
    states_path = os.path.join(motion_dir, "states.npy")
    with open(lib_path, "r") as f:
        lib = json.load(f)
    motions = lib["motions"]
    if clip_list is not None:
        keep = _read_clip_filter(clip_list)
        motions = [m for m in motions if m["name"] in keep or m.get("filename", "") in keep or m.get("archive_path", "") in keep]
    if limit is not None:
        motions = motions[: int(limit)]
    assert motions, f"no clips selected from {motion_dir}"

    width = int(lib.get("state_width", 76))
    num_joints = (width - 18) // 2
    lengths = np.asarray([int(m["resampled_frames"]) for m in motions], dtype=np.int32)
    total_frames = int(lengths.sum())
    clip_starts = (np.cumsum(lengths, dtype=np.int64) - lengths).astype(np.int32)
    clip_ends = (clip_starts + lengths - 1).astype(np.int32)
    clip_id, bin_clip, bin_start, frame_bin, _ = _build_bins_np(lengths, clip_starts)

    mm = np.load(states_path, mmap_mode="r")
    root_p = np.empty((total_frames, 3), dtype=np.float32)
    rest_fp16 = np.empty((total_frames, width - 3), dtype=np.float16)

    # Check if selected motions form a single contiguous slice (common case: full store or prefix --limit)
    src_starts = np.asarray([int(m["start"]) for m in motions], dtype=np.int64)
    src_ends = np.asarray([int(m["end_inclusive"]) + 1 for m in motions], dtype=np.int64)
    contiguous = bool(len(motions) == 1 or np.all(src_starts[1:] == src_ends[:-1]))
    if contiguous:
        s0 = int(src_starts[0])
        for off in range(0, total_frames, chunk_rows):
            n = min(chunk_rows, total_frames - off)
            blk = np.asarray(mm[s0 + off : s0 + off + n], dtype=np.float32)
            root_p[off : off + n] = blk[:, :3]
            rest_fp16[off : off + n] = blk[:, 3:].astype(np.float16)
    else:
        for i, m in enumerate(motions):
            dst0, dst1 = int(clip_starts[i]), int(clip_ends[i]) + 1
            blk = np.asarray(mm[int(m["start"]) : int(m["end_inclusive"]) + 1], dtype=np.float32)
            root_p[dst0:dst1] = blk[:, :3]
            rest_fp16[dst0:dst1] = blk[:, 3:].astype(np.float16)

    put = (lambda x: jax.device_put(x, device)) if device is not None else jnp.asarray
    return CompactMotion(
        root_p=put(root_p),
        rest_fp16=put(rest_fp16),
        clip_id=put(clip_id),
        clip_start=put(clip_starts),
        clip_end=put(clip_ends),
        bin_clip=put(bin_clip),
        bin_start=put(bin_start),
        frame_bin=put(frame_bin),
        names=tuple(m["name"] for m in motions),
        num_frames=total_frames,
        num_bins=int(len(bin_start)),
        num_joints=num_joints,
        library_sha256=str(lib.get("states_sha256", "")),
    )
