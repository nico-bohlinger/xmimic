"""BONES-SEED Device Curriculum, Thompson Screening Review Pool, and StartMemory.

Design goals:
1. Cluster-hierarchical base sampler (reads curricula/bones_seed_categories.json) -> cluster -> clip -> bin -> frame,
   avoiding a dense 1M-bin CDF on every control step.
2. Phase gate (t0 -> t1): 0% review share before t1 so ordinary base tracking is never starved (a failure share of
   0.4 to 0.6 starved ordinary motions early in our experiments).
3. Screened review pool (fed by xmimic/screen.py): stores (clip, start_frame, stop_frame, risk)
   segments seeded at `max(clip_start, fail_or_peak_body_err_frame - lead)` (lead up to 300 frames, catching the
   bad approach BEFORE the fall!), sampled with Beta-Thompson weights after t1 (default 60% review share).
4. StartMemory ring + carried-state reset support (25% share of review pool), keeping host Python out of hot loop.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np


def category_ids(data: dict, clip_names: Sequence[str], field: str) -> list[int]:
    """Validate positional IDs using MimicNow tools/prepare_curricula.py::names_digest."""
    if not isinstance(data, dict) or data.get("format") != "bones_categories_v1":
        raise ValueError("Expected a bones_categories_v1 taxonomy")
    digest = hashlib.sha256(json.dumps(list(clip_names), separators=(",", ":")).encode()).hexdigest()
    if data.get("motion_count") != len(clip_names) or data.get("motion_names_sha256") != digest:
        raise ValueError("BONES clip count or order mismatch. Run tools/prepare_curricula.py for this motion store.")
    ids = data.get(field)
    if not isinstance(ids, list) or len(ids) != len(clip_names) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError(f"Expected one nonnegative integer per clip in {field}")
    return ids


def load_cluster_index(categories_json: str, clip_names: Sequence[str]):
    """Build CSR cluster -> clip tables from MimicNow's curricula/bones_seed_categories.json.

    Positional IDs require matching clip order. Missing files and unmatched name maps use a single cluster.
    Returns (cluster_offsets, cluster_clips, num_clusters, cluster_weights).
    """
    n_clips = len(clip_names)
    if not categories_json or not os.path.exists(categories_json):
        return (
            np.asarray([0, n_clips], dtype=np.int32),
            np.arange(n_clips, dtype=np.int32),
            1,
            np.asarray([1.0], dtype=np.float32),
        )
    with open(categories_json, encoding="utf-8") as f:
        data = json.load(f)
    name_to_idx = {nm: i for i, nm in enumerate(clip_names)}
    parsed = []
    if data.get("format") == "bones_categories_v1" or "clip_group_ids" in data or "clip_family_ids" in data:
        gids = category_ids(data, clip_names, "clip_group_ids")
        buckets: dict[int, list[int]] = {}
        for i, gid in enumerate(gids):
            buckets.setdefault(gid, []).append(i)
        parsed = [buckets[k] for k in sorted(buckets)]
    groups = data.get("categories") or data.get("clusters") or {}
    if not parsed and isinstance(groups, list):
        # Support [{"name": ..., "motions": [...]}] or list of lists
        for g in groups:
            if isinstance(g, dict):
                ms = g.get("motions") or g.get("clips") or g.get("items") or []
            else:
                ms = g
            ids = [name_to_idx[m] for m in ms if m in name_to_idx]
            if ids:
                parsed.append(ids)
    elif not parsed and isinstance(groups, dict):
        for _, ms in sorted(groups.items()):
            if isinstance(ms, dict):
                ms = ms.get("motions") or ms.get("clips") or []
            ids = [name_to_idx[m] for m in ms if m in name_to_idx]
            if ids:
                parsed.append(ids)

    if not parsed:
        # Also support flat mapping {clip_name: cluster_id}
        if isinstance(data, dict) and any(k in name_to_idx for k in list(data.keys())[:20]):
            buckets: dict[int, list[int]] = {}
            for nm, cid in data.items():
                if nm in name_to_idx:
                    buckets.setdefault(int(cid), []).append(name_to_idx[nm])
            parsed = [buckets[k] for k in sorted(buckets)]

    if not parsed:
        return (
            np.asarray([0, n_clips], dtype=np.int32),
            np.arange(n_clips, dtype=np.int32),
            1,
            np.asarray([1.0], dtype=np.float32),
        )

    # Guarantee every clip in clip_names appears in at least one cluster (append unmatched to overflow cluster)
    covered = np.zeros(n_clips, dtype=bool)
    for ids in parsed:
        covered[ids] = True
    missing = np.flatnonzero(~covered).tolist()
    if missing:
        parsed.append(missing)

    offsets = [0]
    clips_flat = []
    for ids in parsed:
        clips_flat.extend(ids)
        offsets.append(len(clips_flat))
    counts = np.diff(offsets).astype(np.float32)
    weights = counts / np.maximum(counts.sum(), 1.0)
    return (
        np.asarray(offsets, dtype=np.int32),
        np.asarray(clips_flat, dtype=np.int32),
        len(parsed),
        weights.astype(np.float32),
    )


def sample_cluster_frames(
    key: jax.Array,
    cluster_offsets: jax.Array,
    cluster_clips: jax.Array,
    clip_start: jax.Array,
    clip_end: jax.Array,
    n: int,
    cluster_probs: jax.Array | None = None,
):
    """Sample ``n`` frames hierarchically: cluster -> clip -> frame in [clip_start, clip_end - 1]."""
    kc, ki, kf = jax.random.split(key, 3)
    num_c = cluster_offsets.shape[0] - 1
    if cluster_probs is None:
        c = jax.random.randint(kc, (n,), 0, num_c)
    else:
        c = jax.random.choice(kc, num_c, shape=(n,), p=cluster_probs)
    lo = cluster_offsets[c]
    hi = cluster_offsets[c + 1]
    span_c = jnp.maximum(hi - lo, 1)
    idx = lo + jnp.minimum((jax.random.uniform(ki, (n,)) * span_c.astype(jnp.float32)).astype(jnp.int32), span_c - 1)
    cid = cluster_clips[idx]
    fs = clip_start[cid]
    fe = clip_end[cid]
    span_f = jnp.maximum(fe - fs, 1)
    f = fs + jnp.minimum((jax.random.uniform(kf, (n,)) * span_f.astype(jnp.float32)).astype(jnp.int32), span_f - 1)
    return f, cid


def build_review_segments(
    bin_clip: np.ndarray,
    bin_start: np.ndarray,
    clip_start: np.ndarray,
    clip_end: np.ndarray,
    margin: np.ndarray,
    body_err: np.ndarray,
    *,
    fail_margin: float = 1.0,
    body_scale: float = 0.25,
    lead_frames: int = 150,
    max_pool: int = 8192,
):
    """Convert the outputs of screen.py (bin margin, bin peak body error) into a fixed-cap review pool.

    For each risky clip (peak margin >= fail_margin OR peak margin + body_err/body_scale >= 0.9), anchors the
    review segment at `max(clip_start, worst_bin_start - lead_frames)` so resets practice the approach drift
    BEFORE the fall (resets right before a fall were too late in our experiments).
    Returns dict of numpy arrays: (frames, clips, risk, alpha, beta, count).
    """
    bc = np.asarray(bin_clip, dtype=np.int32)
    bs = np.asarray(bin_start, dtype=np.int32)
    cs = np.asarray(clip_start, dtype=np.int32)
    ce = np.asarray(clip_end, dtype=np.int32)
    mg = np.asarray(margin, dtype=np.float32)
    be = np.asarray(body_err, dtype=np.float32)
    score = mg + be / float(body_scale)

    first = np.flatnonzero(np.diff(bc, prepend=-1))
    # Peak score and its bin index per clip
    clip_max_score = np.maximum.reduceat(score, first)
    clip_max_margin = np.maximum.reduceat(mg, first)
    # Identify failing / high-risk clips
    risky_mask = (clip_max_margin >= float(fail_margin)) | (clip_max_score >= 0.9)
    risky_clips = np.flatnonzero(risky_mask)
    if len(risky_clips) == 0:
        order = np.argsort(-clip_max_score)[: min(64, len(clip_max_score))]
        risky_clips = order
    elif len(risky_clips) > max_pool:
        order = np.argsort(-clip_max_score[risky_clips])[:max_pool]
        risky_clips = risky_clips[order]
    else:
        risky_clips = risky_clips[np.argsort(-clip_max_score[risky_clips])]

    # For each risky clip, find the bin within that clip achieving max score
    last_pos = np.append(first[1:], len(bc))
    frames = np.zeros(len(risky_clips), dtype=np.int32)
    risks = np.zeros(len(risky_clips), dtype=np.float32)
    for k, cid in enumerate(risky_clips):
        b0, b1 = int(first[cid]), int(last_pos[cid])
        local_worst = int(np.argmax(score[b0:b1]))
        anchor = max(int(cs[cid]), int(bs[b0 + local_worst]) - int(lead_frames))
        frames[k] = min(anchor, max(int(cs[cid]), int(ce[cid]) - 1))
        risks[k] = float(clip_max_score[cid])

    n = len(risky_clips)
    # Thompson Beta(alpha, beta): start pessimistic on risky segments (alpha=2, beta=1 -> mean fail prob 0.67)
    return {
        "frames": frames,
        "clips": risky_clips.astype(np.int32),
        "risk": risks,
        "alpha": np.full(n, 2.0, dtype=np.float32),
        "beta": np.full(n, 1.0, dtype=np.float32),
        "count": np.int32(n),
    }


def thompson_sample_review(key: jax.Array, alpha: jax.Array, beta: jax.Array, n: int, active_count=None):
    """Sample ``n`` pool indices proportional to Thompson Beta(alpha, beta) draws (failure-rate estimates).

    When ``active_count`` is provided, masks out inactive padding slots ``>= active_count``.
    """
    ka, kb, kc = jax.random.split(key, 3)
    ga = jax.random.gamma(ka, jnp.maximum(alpha, 1e-2))
    gb = jax.random.gamma(kb, jnp.maximum(beta, 1e-2))
    p_fail = ga / jnp.maximum(ga + gb, 1e-6)
    if active_count is not None:
        mask = jnp.arange(alpha.shape[0], dtype=jnp.int32) < active_count
        p_fail = jnp.where(mask, p_fail, 0.0)
    probs = p_fail / jnp.maximum(p_fail.sum(), 1e-9)
    return jax.random.choice(kc, alpha.shape[0], shape=(n,), p=probs)


def thompson_update(alpha: jax.Array, beta: jax.Array, pool_idx: jax.Array, failed: jax.Array, decay: float = 0.995):
    """Update Beta(alpha, beta) posteriors from completed review episodes."""
    f = failed.astype(jnp.float32)
    a = jnp.maximum(1.0, alpha * decay).at[pool_idx].add(f)
    b = jnp.maximum(1.0, beta * decay).at[pool_idx].add(1.0 - f)
    return a, b


def thompson_update_masked(
    alpha: jax.Array,
    beta: jax.Array,
    pool_idx: jax.Array,
    failed: jax.Array,
    active_mask: jax.Array,
    decay: float = 0.995,
):
    """Masked Beta(alpha, beta) update safe against ``pool_idx == -1`` padding (uses drop scatter)."""
    cap = alpha.shape[0]
    valid = active_mask & (pool_idx >= 0) & (pool_idx < cap)
    dst = jnp.where(valid, pool_idx, cap)
    f = jnp.where(valid, failed.astype(jnp.float32), 0.0)
    nf = jnp.where(valid, 1.0 - failed.astype(jnp.float32), 0.0)
    do_decay = valid.any()
    a0 = jnp.where(do_decay, jnp.maximum(1.0, alpha * decay), alpha)
    b0 = jnp.where(do_decay, jnp.maximum(1.0, beta * decay), beta)
    a = a0.at[dst].add(f, mode="drop")
    b = b0.at[dst].add(nf, mode="drop")
    return a, b


class StartMemory:
    """Fixed-capacity ring of promising carried/feasible start states (MimicNow StartMemory analogue)."""

    def __init__(self, capacity: int, qpos_dim: int, qvel_dim: int, j_dim: int):
        self.capacity = int(capacity)
        self.qpos_dim = int(qpos_dim)
        self.qvel_dim = int(qvel_dim)
        self.j_dim = int(j_dim)

    def init(self):
        c = self.capacity
        return {
            "qpos": jnp.zeros((c, self.qpos_dim), jnp.float32),
            "qvel": jnp.zeros((c, self.qvel_dim), jnp.float32),
            "a_prev": jnp.zeros((c, self.j_dim), jnp.float32),
            "f": jnp.zeros((c,), jnp.int32),
            "ptr": jnp.zeros((), jnp.int32),
            "size": jnp.zeros((), jnp.int32),
        }

    def push(self, mem: dict, qpos, qvel, a_prev, f, valid_mask):
        """Compact up to ``B`` valid states into the ring via sequential prefix offsets."""
        c = self.capacity
        n_v = jnp.sum(valid_mask).astype(jnp.int32)
        b = valid_mask.shape[0]
        pos = (mem["ptr"] + jnp.cumsum(valid_mask.astype(jnp.int32)) - 1) % c
        dst = jnp.where(valid_mask, pos, c)
        return {
            "qpos": mem["qpos"].at[dst].set(qpos, mode="drop"),
            "qvel": mem["qvel"].at[dst].set(qvel, mode="drop"),
            "a_prev": mem["a_prev"].at[dst].set(a_prev, mode="drop"),
            "f": mem["f"].at[dst].set(f, mode="drop"),
            "ptr": (mem["ptr"] + n_v) % c,
            "size": jnp.minimum(mem["size"] + n_v, c),
        }

    def sample(self, key: jax.Array, mem: dict, n: int):
        idx = jax.random.randint(key, (n,), 0, jnp.maximum(mem["size"], 1))
        return {
            "qpos": mem["qpos"][idx],
            "qvel": mem["qvel"][idx],
            "a_prev": mem["a_prev"][idx],
            "f": mem["f"][idx],
            "has_data": mem["size"] > 0,
        }


def review_share_for_phase(t_sec: float, t1_sec: float, target_share: float = 0.60, ramp_sec: float = 0.0) -> float:
    """0% review before t1 (never starve base tracking!), then target_share (optionally ramped)."""
    if t_sec < t1_sec:
        return 0.0
    if ramp_sec <= 0.0:
        return float(target_share)
    return float(target_share) * min(1.0, (t_sec - t1_sec) / ramp_sec)
