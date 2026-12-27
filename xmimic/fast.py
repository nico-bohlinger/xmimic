"""The fast learner: XMimic's world-model update, BPTT policy update and critic fit with fewer, larger GPU kernels on
the sequential paths. Same algorithm and hyperparameters as the reference (xmimic/algorithm.py); tests/test_fast_equiv.py
checks each piece against it on the CPU.

What changes, and how close it stays to the reference (exact = bitwise; fp32 = same math, another fp32 rounding order;
bf16 = bf16 roundings in other places, well inside the reference's own bf16 error):

Policy update
- start sampling   exact  draw 2B candidate starts, but gather states and histories only for the B kept ones.
- imagination      fp32   everything that does not depend on the imagined state is hoisted out of the 32-step recurrence:
                          the observation noise of all steps in one batched draw, reference rotations, the ref-skip term
                          of the policy, the goal of the last step. Each observation is normalized once when produced
                          (the reference renormalizes the 10-frame history every step), and the critic bootstrap reuses
                          the reward's forward kinematics.
- contact reward   exact  feet heights and slips by static slices (an index list is a gather, whose transpose scatters).
- decoder grads    bf16   weight and bias gradients of the policy decoder as one bf16 GEMM per layer over all H*B rows
                          after the backward recurrence, instead of per-step GEMMs inside it.
- Muon             bf16   Newton-Schulz of same-shape matrices as batched GEMMs.
- critic           fp32   inputs reuse the imagination's kinematics, are normalized and cast to bf16 once; the 5
                          permutations come from one batched sort; GAE and the 20 regression steps are unrolled.
- GEMM outputs     bf16   every learner GEMM returns bf16 (torch autocast's bf16 Linear), so JAX's own transpose runs all
                          backward GEMMs in bf16 instead of fp32 / TF32.
- no remat         exact  imagination activations are stored, not recomputed in the backward pass (more memory).
World model
- presampling      exact  the windows of all wm_batches updates are sampled and mirrored in one pass before the update
                          loop; target rotations and the error scale are computed once per iteration.
- weight grads     bf16   one bf16 GEMM per layer over the 8*B rows.
- rotations        fp32   an elementwise so3_log in the loss (no argmax, no scatter-add in the backward pass).
- LayerNorm        fp32   a hand-written backward pass (fast_nets.layer_norm).
"""

from __future__ import annotations

import copy
import dataclasses
import os
from functools import partial

import jax
import jax.numpy as jnp

from . import buffer as rb
from . import chain
from . import fast_nets as fn
from . import nets, optim, sym
from .algorithm import XMimic
from .mdp import BODY_ANGVEL_STD, BODY_LINVEL_STD, BODY_ORI_STD, BODY_POS_STD, CONTACT_Z, MAX_STEP_REWARD, ROOT_ORI_STD, ROOT_POS_STD
from .mdp import PENALTY_HEIGHT, PENALTY_TILT, W_ACTION_RATE, W_JOINT_LIMIT, drifted, flatten_state, invariant_features, unflatten_state
from .motion import CONTROL_DT
from .pull import STEPS, pull_grads, with_offsets
from .rot import mat_to_6d, mm3, mv3, rot_angle_sq, tr3, yaw_mat
from .sim import delay_blend

BF16 = jnp.bfloat16
sg = jax.lax.stop_gradient

# (MACH for --pi_sym 1 in the split and pair forms): XMIMIC_SYM_AT=grad projects the policy gradient onto the
# mirror-tied set at the end of policy_part (on every learner card) and not at the start of policy_apply. Same numbers up to
# fp32 summation order. Reason: with the projection inside the update stage the pair form lost 17 percent of its rate (H200,
# apply2 7.5 ms of host time against 1.3 ms). Default = apply (the behaviour of NN_05).
_SYM_AT_GRAD = os.environ.get("XMIMIC_SYM_AT", "apply") == "grad"


@jax.custom_vjp
def _gclip(carry, k):
    """the identity. In the backward pass the cotangent of each rollout (row) of the imagined step carry is
    scaled down to at most k times the batch median of its norm, so a few diverging rollouts cannot set the policy gradient."""
    return carry


def _median(n):
    """jnp.median of a vector, bit by bit: the two middle values by rank counts (ties by index), NaN if any value is NaN. One
    pass over the (B, B) comparisons. jnp.median sorts, and XLA's sort is a chain of small kernels at every imagined step."""
    B = n.shape[0]
    i = jnp.arange(B)
    rank = ((n[None, :] < n[:, None]) | ((n[None, :] == n[:, None]) & (i[None, :] < i[:, None]))).sum(1)
    pick = lambda k: jnp.where(rank == k, n, 0.0).sum()  # noqa: E731
    return jnp.where(jnp.isnan(n).any(), jnp.nan, (pick((B - 1) // 2) + pick(B // 2)) * 0.5)


def _gclip_scale(n, k, mode: str):
    B = n.shape[0]
    if mode == "median":
        med = _median(n)
    elif mode == "sort":
        med = jnp.median(n)
    elif mode == "rms":
        med = jnp.where(jnp.isnan(n).any(), jnp.nan, jnp.sqrt(jnp.mean(jnp.square(n)) + 1e-30))
    elif mode == "bmed":
        if B % 32 == 0:
            med = jnp.where(jnp.isnan(n).any(), jnp.nan, _median(n.reshape(32, B // 32).mean(1)))
        else:
            med = jnp.median(n)
    elif mode == "winsor":
        g_mean = jnp.exp(jnp.mean(jnp.log(jnp.maximum(n, 1e-12))))
        med = jnp.where(jnp.isnan(n).any(), jnp.nan, jnp.mean(jnp.minimum(n, 3.0 * g_mean)))
    else:
        raise ValueError(f"unknown gclip_mode: {mode!r}")
    return jnp.minimum(1.0, k * med / (n + 1e-30))


def _gclip_bwd(k, g):
    n = jnp.sqrt(sum(jnp.square(x.astype(jnp.float32)).reshape(x.shape[0], -1).sum(-1) for x in jax.tree.leaves(g)))
    s = _gclip_scale(n, k, "median")
    return jax.tree.map(lambda x: x * s.reshape((-1,) + (1,) * (x.ndim - 1)).astype(x.dtype), g), jnp.zeros_like(k)


def _blend_fall_grads(g_n, g_f, ratio_eff):
    """Add fall-start policy gradient ``g_f`` scaled so its global norm equals ``ratio_eff * ||g_n||``.
    Uses ``jnp.where`` so a non-finite ``g_f`` falls back cleanly to ``g_n`` without IEEE-754 ``0.0 * NaN``."""
    gn_n = jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32) ** 2) for x in jax.tree.leaves(g_n)))
    gn_f = jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32) ** 2) for x in jax.tree.leaves(g_f)))
    ratio_f = jnp.asarray(ratio_eff, jnp.float32)
    ok_f = jnp.isfinite(gn_f) & (gn_f > jnp.float32(1e-8)) & (ratio_f > jnp.float32(0.0))
    scale = jnp.where(ok_f, ratio_f * gn_n / jnp.maximum(gn_f, jnp.float32(1e-8)), jnp.float32(0.0))
    return jax.tree.map(lambda a, b: jnp.where(ok_f, a + scale.astype(a.dtype) * b, a), g_n, g_f)


def _gclip_mode(c):
    return c.gclip_mode or os.environ.get("XMIMIC_GCLIP_MODE", "median")


def _make_gclip(mode: str):
    if mode == "median":
        return _gclip

    @jax.custom_vjp
    def gclip_m(carry, k):
        return carry

    def _bwd(k, g):
        leaves, tdef = jax.tree.flatten(g)
        if mode == "ffi" or (mode == "rms" and os.environ.get("XMIMIC_FFI_GCLIP", "0") == "1"):
            from . import ffi_kernels as ffk

            if (ffk.available() and len(leaves) == 4 and all(x.ndim == 2 and x.dtype in (jnp.float32, BF16) for x in leaves)
                    and len({x.shape[0] for x in leaves}) == 1):
                outs = (ffk.gclip_rms_bwd4 if mode == "rms" else ffk.gclip_bwd4)(leaves[0], leaves[1], leaves[2], leaves[3], k)
                return jax.tree.unflatten(tdef, outs), jnp.zeros_like(k)
            if mode == "ffi":
                n = jnp.sqrt(sum(jnp.square(x.astype(jnp.float32)).reshape(x.shape[0], -1).sum(-1) for x in leaves))
                s = ffk.gclip_med_scale(n, k) if ffk.available() else _gclip_scale(n, k, "median")
                return jax.tree.map(lambda x: x * s.reshape((-1,) + (1,) * (x.ndim - 1)).astype(x.dtype), g), jnp.zeros_like(k)
        n = jnp.sqrt(sum(jnp.square(x.astype(jnp.float32)).reshape(x.shape[0], -1).sum(-1) for x in leaves))
        s = _gclip_scale(n, k, mode)
        return jax.tree.map(lambda x: x * s.reshape((-1,) + (1,) * (x.ndim - 1)).astype(x.dtype), g), jnp.zeros_like(k)

    gclip_m.defvjp(lambda carry, k: (carry, k), _bwd)
    return gclip_m


_gclip.defvjp(lambda carry, k: (carry, k), _gclip_bwd)


def _make_act_clip(mode: str):
    """Identity forward; backward clips each row's action-cotangent L2 norm to kappa * batch ref over live rows."""

    @jax.custom_vjp
    def _act_clip(a, kappa):
        return a

    def _fwd(a, kappa):
        return a, kappa

    def _bwd(kappa, g):
        gf = g.astype(jnp.float32)
        nrm = jnp.sqrt(jnp.sum(gf * gf, axis=-1))
        live = nrm > 0.0
        if mode == "median":
            ref = jnp.nanmedian(jnp.where(live, nrm, jnp.nan))
            thr = jnp.where(jnp.isfinite(ref), kappa * ref + jnp.float32(1e-8), jnp.inf)
            sc = jnp.minimum(jnp.float32(1.0), thr / (nrm + jnp.float32(1e-8)))
        else:
            sc_raw = _gclip_scale(jnp.where(live, nrm, jnp.float32(0.0)), kappa, mode)
            sc = jnp.where(jnp.isfinite(nrm).all(), jnp.where(live, sc_raw, jnp.float32(1.0)), jnp.float32(1.0))
        return g * sc[..., None].astype(g.dtype), jnp.zeros_like(kappa)

    _act_clip.defvjp(_fwd, _bwd)
    return _act_clip


_ACT_CLIP = {m: _make_act_clip(m) for m in ("median", "rms", "bmed", "winsor")}


def keyed_map(f, keys):
    """[f(k) for k in keys] stacked, as one vmapped computation (vmapped threefry draws are bitwise the per-key draws)."""
    return jax.vmap(f)(keys)


def _excursion(policy, average, part, step, begin):
    """Evaluate the gradient on either side of the current weights on successive updates."""
    shift = jnp.where(step >= begin, jnp.where(step % 2 == 0, .2, -.2), 0.)

    def blend(p, a):
        return p + shift * (a - p)

    return {k: jax.tree.map(blend, p, average[k]) if part in ("both", k) else p for k, p in policy.items()}


def _pair_excursion(new, part, begin, pack):
    """The two learners start together at the latest weights. Offset each for its own update."""
    step = new["avg_n"]
    policy, avg = new["pi"], new["avg"][0]
    return tuple(pack(_excursion(policy, avg, part, step + i, begin)) for i in (0, 1))


def _replay_worlds(key, worlds, count):
    """Shuffle whole sets of worlds until there are enough candidates for the horizon check."""
    if count <= worlds:
        return jax.random.permutation(key, worlds)[:count]
    keys = jax.random.split(key, (count + worlds - 1) // worlds)
    return jax.vmap(lambda k: jax.random.permutation(k, worlds))(keys).reshape(-1)[:count]


class FastXMimic(XMimic):
    # ------------------------------------------------------------------ helpers
    def _mlp(self, layers, x, act, **kw):
        return fn.mlp_apply(layers, x, act, **kw)

    def _wm_step(self, wm, wm_b, S, a, xi_n, taps=None, defer=False):
        """nets.wm_step; returns (S1, the bf16 inputs of the world-model layers)."""
        sd = bool(self.cfg.wm_strapdown)
        y, ins = self._mlp(wm["net"], nets.rn_apply(wm_b["in_norm"], nets.wm_inputs(S, a, xi_n, strapdown=sd)), nets.WM_ACT, taps=taps, defer=defer)
        return nets.wm_integrate(S, y * nets.rn_std(wm_b["out_norm"], 1e-4) + wm_b["out_norm"]["mean"], CONTROL_DT, strapdown=sd), ins

    def _critic_logits(self, params, x_n):
        return self._mlp(params["net"], x_n, nets.CRITIC_ACT, no_act=(os.environ.get("XMIMIC_CRITIC_NO_ACT", "0") == "1"))[0]

    def _critic_apply(self, params, x_n):
        """nets.critic_apply on inputs already normalized (and cast to bf16, which the first layer does anyway)."""
        y = self._critic_logits(params, x_n)
        if self._critic_hlg:
            return nets.hlg_logits_to_v(y, -self._critic_vlim, self._critic_vlim, self.cfg.critic_hlg_atoms)
        return y[..., 0]

    def _feet(self, x, comp):
        return jnp.stack([x[..., i, comp] for i in self.mdp.feet], -1)

    def _reward_soa_fk(self, motion, S, f, a, a_prev, w_contact, a_prev2=None, qd_prev=None, td_scale=1.0):
        """XMIMIC_IMAG_SOA=1: SoA forward kinematics + reward over all H*B imagined states in elementwise form so XLA fuses
        the entire kinematic tree + reward forward and backward into minimal kernels. Returns (r, bp, (rp, rR, ref_bp))."""
        c, mdp = self.cfg, self.mdp
        assert mdp.obs_mode != "tilt" and c.w_self_col == 0.0, "_reward_soa_fk requires default obs_mode and w_self_col == 0"
        p, R, v, w, q, qd = S
        pc, vc, wc = [p[..., k] for k in range(3)], [v[..., k] for k in range(3)], [w[..., k] for k in range(3)]
        Rc = [R[..., i, j] for i in range(3) for j in range(3)]
        P, Rs, V, W = self.kin.forward_soa(pc, Rc, vc, wc, lambda j: q[..., j], lambda j: qd[..., j])
        rp, rR = motion.root_p[f], motion.root_R[f]
        rpc = [rp[..., k] for k in range(3)]
        rRc = [rR[..., i, j] for i in range(3) for j in range(3)]
        fx = Rc[0] * rRc[0] + Rc[1] * rRc[1] + Rc[2] * rRc[2]
        fy = Rc[3] * rRc[0] + Rc[4] * rRc[1] + Rc[5] * rRc[2]
        n = jnp.sqrt(fx * fx + fy * fy + 1e-9)
        cs, sn = fx / n, fy / n
        bpf, bRf, bvf, bwf = motion.body_p[f], motion.body_R[f], motion.body_v[f], motion.body_w[f]
        e_pos = e_ori = e_lv = e_av = None
        acc = lambda t, x: x if t is None else t + x  # noqa: E731
        bp_list, ref_bp_list = [], []
        for t, i in enumerate(self.kin.tracked_idx):
            d0, d1, d2 = bpf[..., t, 0] - rpc[0], bpf[..., t, 1] - rpc[1], bpf[..., t, 2] - rpc[2]
            rx0, rx1, rx2 = pc[0] + (cs * d0 - sn * d1), pc[1] + (sn * d0 + cs * d1), rpc[2] + d2
            ref_bp_list.append(jnp.stack((rx0, rx1, rx2), -1))
            bp_list.append(jnp.stack((P[i][0], P[i][1], P[i][2]), -1))
            e0, e1, e2 = rx0 - P[i][0], rx1 - P[i][1], rx2 - P[i][2]
            e_pos = acc(e_pos, e0 * e0 + e1 * e1 + e2 * e2)
            B = [bRf[..., t, r, k] for r in range(3) for k in range(3)]
            rb = [cs * B[k] - sn * B[3 + k] for k in range(3)] + [sn * B[k] + cs * B[3 + k] for k in range(3)] + [B[6 + k] for k in range(3)]
            tr = None
            for k in range(9):
                tr = acc(tr, rb[k] * Rs[i][k])
            e_ori = acc(e_ori, jnp.arccos(jnp.clip((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)) ** 2)
            ev0, ev1, ev2 = bvf[..., t, 0] - V[i][0], bvf[..., t, 1] - V[i][1], bvf[..., t, 2] - V[i][2]
            e_lv = acc(e_lv, ev0 * ev0 + ev1 * ev1 + ev2 * ev2)
            ew0, ew1, ew2 = bwf[..., t, 0] - W[i][0], bwf[..., t, 1] - W[i][1], bwf[..., t, 2] - W[i][2]
            e_av = acc(e_av, ew0 * ew0 + ew1 * ew1 + ew2 * ew2)
        nt = jnp.float32(len(self.kin.tracked_idx))
        e_pos, e_ori, e_lv, e_av = e_pos / nt, e_ori / nt, e_lv / nt, e_av / nt
        er0, er1, er2 = rpc[0] - pc[0], rpc[1] - pc[1], rpc[2] - pc[2]
        e_rp = er0 * er0 + er1 * er1 + er2 * er2
        tr = None
        for k in range(9):
            tr = acc(tr, rRc[k] * Rc[k])
        e_ro = jnp.arccos(jnp.clip((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)) ** 2
        r_track = (jnp.exp(-e_pos / BODY_POS_STD**2) + jnp.exp(-e_ori / BODY_ORI_STD**2) + jnp.exp(-e_lv / BODY_LINVEL_STD**2)
                   + jnp.exp(-e_av / BODY_ANGVEL_STD**2) + 0.5 * jnp.exp(-e_rp / ROOT_POS_STD**2) + 0.5 * jnp.exp(-e_ro / ROOT_ORI_STD**2))  # fmt: skip
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (jax.nn.relu(q - mdp.soft_hi) + jax.nn.relu(mdp.soft_lo - q)).sum(-1)
        extra = 0.0
        if c.track_dense != 0.0:
            rho = lambda e2, s2: jnp.sqrt(1.0 + e2 / s2) - 1.0  # noqa: E731
            extra = extra - (c.track_dense * td_scale) * (
                rho(e_pos, BODY_POS_STD**2) + rho(e_ori, BODY_ORI_STD**2)
                + 0.5 * rho(e_rp, ROOT_POS_STD**2) + 0.5 * rho(e_ro, ROOT_ORI_STD**2)
            )
        if c.w_q_track != 0.0:
            extra = extra + c.w_q_track * jnp.exp(-((motion.q[f] - q) ** 2).mean(-1) / 0.25)
        if c.w_action_jerk != 0.0 and a_prev2 is not None:
            extra = extra + c.w_action_jerk * ((a - 2.0 * a_prev + a_prev2) ** 2).sum(-1)
        if c.w_qacc != 0.0 and qd_prev is not None:
            extra = extra + c.w_qacc * ((qd - qd_prev) ** 2).sum(-1)
        if c.w_torque_lim != 0.0:
            tau_raw = self.sim.kp * (self.sim.default_q + self.sim.alpha * a - q) - self.sim.kd * qd
            extra = extra + c.w_torque_lim * (jax.nn.relu(jnp.abs(tau_raw) / self.sim.effort - 0.85) ** 2).sum(-1)
        r = (r_track + W_ACTION_RATE * r_rate + W_JOINT_LIMIT * r_lim + extra) * CONTROL_DT
        if w_contact > 0:
            f0, f1 = [self.kin.tracked_idx[k] for k in mdp.feet]
            fz = jnp.stack((P[f0][2], P[f1][2]), -1)
            slip = jnp.stack((V[f0][0] * V[f0][0] + V[f0][1] * V[f0][1], V[f1][0] * V[f1][0] + V[f1][1] * V[f1][1]), -1)
            c_sim = jax.nn.sigmoid((CONTACT_Z - fz) / 0.005)
            c_ref = motion.ref_contact[f]
            r_contact = (1.0 - (c_sim - c_ref) ** 2) + c_ref * jnp.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        return r, jnp.stack(bp_list, -2), (rp, rR, jnp.stack(ref_bp_list, -2))

    def _reward_fk(self, motion, S, f, a, a_prev, fk, w_contact, a_prev2=None, qd_prev=None, fk_all=None, td_scale=1.0):
        """mdp.reward from precomputed forward kinematics; also returns the anchored reference for the critic (exact)."""
        c, mdp = self.cfg, self.mdp
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = fk
        if getattr(motion, "is_compact", False):
            rp, rR = motion.ref_root(f)
            rbp, rbR, rbv, rbw = motion.reference_bodies(f, self.kin)
            dR = yaw_mat(mm3(R, tr3(rR)))
            anchor = jnp.concatenate((p[..., :2], rp[..., 2:3]), -1)
            ref_bp = anchor[..., None, :] + mv3(dR[..., None, :, :], rbp - rp[..., None, :])
            rq = motion.ref_q(f)
        else:
            rp, rR, dR, ref_bp = mdp._anchored_ref(motion, p, R, f)
            rbR, rbv, rbw = motion.body_R[f], motion.body_v[f], motion.body_w[f]
            rq = motion.q[f]
        ref_bR = mm3(dR[..., None, :, :], rbR)
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        if mdp.obs_mode == "tilt":
            e_lv = ((mv3(dR[..., None, :, :], rbv) - bv) ** 2).sum(-1).mean(-1)
            e_av = ((mv3(dR[..., None, :, :], rbw) - bw) ** 2).sum(-1).mean(-1)
            e_rp = (rp[..., 2] - p[..., 2]) ** 2
            e_ro = rot_angle_sq(mm3(dR, rR), R)
        else:
            e_lv = ((rbv - bv) ** 2).sum(-1).mean(-1)
            e_av = ((rbw - bw) ** 2).sum(-1).mean(-1)
            e_rp = ((rp - p) ** 2).sum(-1)
            e_ro = rot_angle_sq(rR, R)
        r_track = (jnp.exp(-e_pos / BODY_POS_STD**2) + jnp.exp(-e_ori / BODY_ORI_STD**2) + jnp.exp(-e_lv / BODY_LINVEL_STD**2)
                   + jnp.exp(-e_av / BODY_ANGVEL_STD**2) + 0.5 * jnp.exp(-e_rp / ROOT_POS_STD**2) + 0.5 * jnp.exp(-e_ro / ROOT_ORI_STD**2))  # fmt: skip
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (jax.nn.relu(q - mdp.soft_hi) + jax.nn.relu(mdp.soft_lo - q)).sum(-1)
        extra = 0.0
        if c.track_dense != 0.0:
            rho = lambda e2, s2: jnp.sqrt(1.0 + e2 / s2) - 1.0  # noqa: E731
            extra = extra - (c.track_dense * td_scale) * (
                rho(e_pos, BODY_POS_STD**2) + rho(e_ori, BODY_ORI_STD**2)
                + 0.5 * rho(e_rp, ROOT_POS_STD**2) + 0.5 * rho(e_ro, ROOT_ORI_STD**2)
            )
        if c.w_q_track != 0.0:
            e_q = ((rq - q) ** 2).mean(-1)
            extra = extra + c.w_q_track * jnp.exp(-e_q / 0.25)
        if c.w_action_jerk != 0.0 and a_prev2 is not None:
            extra = extra + c.w_action_jerk * ((a - 2.0 * a_prev + a_prev2) ** 2).sum(-1)
        if c.w_qacc != 0.0 and qd_prev is not None:
            extra = extra + c.w_qacc * ((qd - qd_prev) ** 2).sum(-1)
        if c.w_torque_lim != 0.0:
            tau_raw = self.sim.kp * (self.sim.default_q + self.sim.alpha * a - q) - self.sim.kd * qd
            extra = extra + c.w_torque_lim * (jax.nn.relu(jnp.abs(tau_raw) / self.sim.effort - 0.85) ** 2).sum(-1)
        if c.w_self_col != 0.0 and fk_all is not None and self.self_col is not None:
            extra = extra + c.w_self_col * self.self_col.penalty(fk_all[0], fk_all[1])
        r = (r_track + W_ACTION_RATE * r_rate + W_JOINT_LIMIT * r_lim + extra) * CONTROL_DT
        if w_contact > 0:
            fz, slip = self._feet(bp, 2), (self._feet(bv, 0) ** 2 + self._feet(bv, 1) ** 2)
            c_sim = jax.nn.sigmoid((CONTACT_Z - fz) / 0.005)
            c_ref = jax.nn.sigmoid((CONTACT_Z - self._feet(rbp, 2)) / 0.005) if getattr(motion, "is_compact", False) else motion.ref_contact[f]
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * jnp.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        return r, (rp, rR, ref_bp)

    def _reward_soa_fk_compact(self, ref_p, ref_rest, S, a, a_prev, w_contact, a_prev2=None, qd_prev=None, td_scale=1.0):
        """XMIMIC_IMAG_SOA=1 for CompactMotion: fused SoA FK on both pre-fetched reference and imagined states (zero re-gather)."""
        from .compact_motion import decode_ref_state

        c, mdp = self.cfg, self.mdp
        assert mdp.obs_mode != "tilt" and c.w_self_col == 0.0, "_reward_soa_fk_compact requires default obs_mode and w_self_col == 0"
        rp, rR, rv, rw, rq, rqd = jax.tree.map(sg, decode_ref_state(ref_p, ref_rest, self.J))
        rpc = [rp[..., k] for k in range(3)]
        rRc = [rR[..., i, j] for i in range(3) for j in range(3)]
        rvc = [rv[..., k] for k in range(3)]
        rwc = [rw[..., k] for k in range(3)]
        ref_P, ref_Rs, ref_V, ref_W = self.kin.forward_soa(rpc, rRc, rvc, rwc, lambda j: rq[..., j], lambda j: rqd[..., j])

        p, R, v, w, q, qd = S
        columns = fn.columns if fn.opt("once") else lambda x: [x[..., k] for k in range(x.shape[-1])]
        pc, vc, wc, Rc, qc, qdc = map(columns, (p, v, w, R.reshape(R.shape[:-2] + (9,)), q, qd))
        P, Rs, V, W = self.kin.forward_soa(pc, Rc, vc, wc, lambda j: qc[j], lambda j: qdc[j])

        fx = Rc[0] * rRc[0] + Rc[1] * rRc[1] + Rc[2] * rRc[2]
        fy = Rc[3] * rRc[0] + Rc[4] * rRc[1] + Rc[5] * rRc[2]
        n = jnp.sqrt(fx * fx + fy * fy + 1e-9)
        cs, sn = fx / n, fy / n
        e_pos = e_ori = e_lv = e_av = None
        acc = lambda t, x: x if t is None else t + x  # noqa: E731
        bp_list, ref_bp_list = [], []
        for i in self.kin.tracked_idx:
            d0, d1, d2 = ref_P[i][0] - rpc[0], ref_P[i][1] - rpc[1], ref_P[i][2] - rpc[2]
            rx0, rx1, rx2 = pc[0] + (cs * d0 - sn * d1), pc[1] + (sn * d0 + cs * d1), rpc[2] + d2
            ref_bp_list.append(jnp.stack((rx0, rx1, rx2), -1))
            bp_list.append(jnp.stack((P[i][0], P[i][1], P[i][2]), -1))
            e0, e1, e2 = rx0 - P[i][0], rx1 - P[i][1], rx2 - P[i][2]
            e_pos = acc(e_pos, e0 * e0 + e1 * e1 + e2 * e2)
            B = ref_Rs[i]
            rb = [cs * B[k] - sn * B[3 + k] for k in range(3)] + [sn * B[k] + cs * B[3 + k] for k in range(3)] + [B[6 + k] for k in range(3)]
            tr = None
            for k in range(9):
                tr = acc(tr, rb[k] * Rs[i][k])
            e_ori = acc(e_ori, jnp.arccos(jnp.clip((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)) ** 2)
            ev0, ev1, ev2 = ref_V[i][0] - V[i][0], ref_V[i][1] - V[i][1], ref_V[i][2] - V[i][2]
            e_lv = acc(e_lv, ev0 * ev0 + ev1 * ev1 + ev2 * ev2)
            ew0, ew1, ew2 = ref_W[i][0] - W[i][0], ref_W[i][1] - W[i][1], ref_W[i][2] - W[i][2]
            e_av = acc(e_av, ew0 * ew0 + ew1 * ew1 + ew2 * ew2)
        nt = jnp.float32(len(self.kin.tracked_idx))
        e_pos, e_ori, e_lv, e_av = e_pos / nt, e_ori / nt, e_lv / nt, e_av / nt
        er0, er1, er2 = rpc[0] - pc[0], rpc[1] - pc[1], rpc[2] - pc[2]
        e_rp = er0 * er0 + er1 * er1 + er2 * er2
        tr = None
        for k in range(9):
            tr = acc(tr, rRc[k] * Rc[k])
        e_ro = jnp.arccos(jnp.clip((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)) ** 2
        r_track = (jnp.exp(-e_pos / BODY_POS_STD**2) + jnp.exp(-e_ori / BODY_ORI_STD**2) + jnp.exp(-e_lv / BODY_LINVEL_STD**2)
                   + jnp.exp(-e_av / BODY_ANGVEL_STD**2) + 0.5 * jnp.exp(-e_rp / ROOT_POS_STD**2) + 0.5 * jnp.exp(-e_ro / ROOT_ORI_STD**2))  # fmt: skip
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (jax.nn.relu(q - mdp.soft_hi) + jax.nn.relu(mdp.soft_lo - q)).sum(-1)
        extra = 0.0
        if c.track_dense != 0.0:
            rho = lambda e2, s2: jnp.sqrt(1.0 + e2 / s2) - 1.0  # noqa: E731
            extra = extra - (c.track_dense * td_scale) * (
                rho(e_pos, BODY_POS_STD**2) + rho(e_ori, BODY_ORI_STD**2)
                + 0.5 * rho(e_rp, ROOT_POS_STD**2) + 0.5 * rho(e_ro, ROOT_ORI_STD**2)
            )
        if c.w_q_track != 0.0:
            extra = extra + c.w_q_track * jnp.exp(-((rq - q) ** 2).mean(-1) / 0.25)
        if c.w_action_jerk != 0.0 and a_prev2 is not None:
            extra = extra + c.w_action_jerk * ((a - 2.0 * a_prev + a_prev2) ** 2).sum(-1)
        if c.w_qacc != 0.0 and qd_prev is not None:
            extra = extra + c.w_qacc * ((qd - qd_prev) ** 2).sum(-1)
        if c.w_torque_lim != 0.0:
            tau_raw = self.sim.kp * (self.sim.default_q + self.sim.alpha * a - q) - self.sim.kd * qd
            extra = extra + c.w_torque_lim * (jax.nn.relu(jnp.abs(tau_raw) / self.sim.effort - 0.85) ** 2).sum(-1)
        r = (r_track + W_ACTION_RATE * r_rate + W_JOINT_LIMIT * r_lim + extra) * CONTROL_DT
        if w_contact > 0:
            f0, f1 = [self.kin.tracked_idx[k] for k in mdp.feet]
            fz = jnp.stack((P[f0][2], P[f1][2]), -1)
            rfz = jnp.stack((ref_P[f0][2], ref_P[f1][2]), -1)
            slip = jnp.stack((V[f0][0] * V[f0][0] + V[f0][1] * V[f0][1], V[f1][0] * V[f1][0] + V[f1][1] * V[f1][1]), -1)
            c_sim = jax.nn.sigmoid((CONTACT_Z - fz) / 0.005)
            c_ref = jax.nn.sigmoid((CONTACT_Z - rfz) / 0.005)
            r_contact = (1.0 - (c_sim - c_ref) ** 2) + c_ref * jnp.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        return r, jnp.stack(bp_list, -2), (rp, rR, jnp.stack(ref_bp_list, -2))

    def _critic_features_fk(self, motion, S, f, xi_n, bp, anch, rq=None):
        """mdp.critic_features with the forward kinematics and anchored reference given (exact)."""
        p, R, v, w, q, qd = S
        rp, rR, ref_bp = anch
        Ht = tr3(yaw_mat(R))
        e_body = mv3(Ht[..., None, :, :], ref_bp - bp).reshape(bp.shape[:-2] + (-1,))
        e_root = mv3(Ht, rp - p)
        if self.mdp.obs_mode == "tilt":
            e_root = e_root.at[..., :2].set(0.0)
        rel = self.mdp.rel_ori(R, rR)
        if rq is None:
            rq = motion.ref_q(f) if getattr(motion, "is_compact", False) else motion.q[f]
        return jnp.concatenate((invariant_features(S), rq - q, e_body, e_root, rel, xi_n), -1)

    # ------------------------------------------------------------------ policy batch
    def _hard_mask(self):
        """(PRE): frames whose reference root is tilted (R22 below hard_r22) now or within the next hard_lead frames."""
        m = getattr(self, "_hard_np", None)
        if m is None:
            import numpy as np
            c = self.cfg
            up = np.asarray(self.motion.rest_fp16)[:, 8] if getattr(self.motion, "is_compact", False) else np.asarray(self.motion.root_R)[:, 2, 2]
            low = up < float(c.hard_r22)
            cs, n = np.cumsum(low.astype(np.int64)), len(low)
            end = np.asarray(self.motion.clip_end)[np.asarray(self.motion.clip_id)]  # the lead-in stays inside the frame's own clip
            m = (cs[np.minimum(np.arange(n) + int(c.hard_lead), end)] - cs + low) > 0
            self._hard_np = m
            print(f"hard frames: {int(m.sum())} of {n} ({100 * m.mean():.2f} percent), R22 below {float(c.hard_r22)}, lead {int(c.hard_lead)}", flush=True)
        return jnp.asarray(m)

    def _follow_w(self, env):
        """--hard_follow: a weight per reset bin from the CURRENT failures. The reset rule's failure
        average bin_fail, spread over the 6 bins before the fall (as --fail_lead 6), divided by its largest value."""
        w = f = env["bin_fail"]
        for _ in range(6):
            w = jnp.zeros_like(w).at[self.sim.bin_prev].add(w)
            f = f + w
        return f / jnp.maximum(f.max(), 1e-9)

    def _hard_windows(self, buf, key, B, k, fw=None, include_f: bool = False):
        """rb.sample_windows with Bh of the B windows drawn from 16 B candidates, windows that start on a hard frame first."""
        Bh = int(round(self.cfg.hard_slots * B))
        kt, ke, k1, k2, k3, k4 = jax.random.split(key, 6)
        N = buf["s"].shape[1]
        M = 16 * B
        t_h = rb._uniform_int(k1, buf["size"] - k + 1, M)
        e_h = jax.random.randint(k2, (M,), 0, N)
        f_h = buf["f"][rb._row(buf, t_h), e_h]
        hard = self._hard_mask()[f_h] & (jax.random.uniform(k3, (M,)) < self.cfg.hard_wm_p)
        if fw is not None:  # --hard_follow: windows that start in a bin where the policy fails NOW (over a tenth of the worst bin) count as hard too
            fb = self.motion.frame_bin[jnp.minimum(f_h, self.motion.num_frames - 1)]
            hard = hard | ((fw[fb] > 0.1) & (jax.random.uniform(jax.random.fold_in(k3, 1), (M,)) < self.cfg.hard_follow))
        ih = jnp.argsort((~hard).astype(jnp.int32), stable=True)[:Bh]
        perm = jax.random.permutation(k4, B)
        t0 = jnp.concatenate((t_h[ih], rb._uniform_int(kt, buf["size"] - k + 1, B - Bh)))[perm]
        env = jnp.concatenate((e_h[ih], jax.random.randint(ke, (B - Bh,), 0, N)))[perm]
        rows = rb._row(buf, t0[:, None] + jnp.arange(k))
        fkeys = ("s", "s1", "a", "a_prev", "xi", "cut") + (("f",) if include_f else ())
        out = {name: buf[name][rows, env[:, None]] for name in fkeys}
        d = out["cut"].astype(jnp.float32)
        out["mask"] = jnp.cumprod(jnp.concatenate((jnp.ones((B, 1)), 1 - d[:, :-1]), -1), -1)
        return out

    def _risk_windows(self, buf, key, B, k, risk_clip, motion, include_f: bool = False):
        """Gumbel-top-k risk-prioritized window share (``practice_buf_slots``) + uniform remainder."""
        Br = int(round(self.cfg.practice_buf_slots * B))
        Bu = B - Br
        kt, ke, k1, k2, k3, k4 = jax.random.split(key, 6)
        N = buf["s"].shape[1]
        M = 4 * B
        t_h = rb._uniform_int(k1, buf["size"] - k + 1, M)
        e_h = jax.random.randint(k2, (M,), 0, N)
        f_h = buf["f"][rb._row(buf, t_h), e_h]
        rc = risk_clip[motion.clip_id[jnp.minimum(f_h, motion.num_frames - 1)]]
        sc = jnp.log(jnp.maximum(rc, jnp.float32(1e-4))) + jax.random.gumbel(k3, (M,))
        ih = jnp.argsort(-sc)[:Br]
        perm = jax.random.permutation(k4, B)
        t0 = jnp.concatenate((t_h[ih], rb._uniform_int(kt, buf["size"] - k + 1, Bu)))[perm]
        env = jnp.concatenate((e_h[ih], jax.random.randint(ke, (Bu,), 0, N)))[perm]
        rows = rb._row(buf, t0[:, None] + jnp.arange(k))
        fkeys = ("s", "s1", "a", "a_prev", "xi", "cut") + (("f",) if include_f else ())
        out = {name: buf[name][rows, env[:, None]] for name in fkeys}
        d = out["cut"].astype(jnp.float32)
        out["mask"] = jnp.cumprod(jnp.concatenate((jnp.ones((B, 1)), 1 - d[:, :-1]), -1), -1)
        return out

    def sample_valid_starts(self, motion, buf, key, B, fw=None, risk_clip=None, update=None):
        """rb.sample_starts(buf, key, 2B, hist) and the stable partition of the reference, but every field is gathered
        for the kept rows only (exact)."""
        H, hist = self.cfg.horizon, self.cfg.hist
        ka, ke = jax.random.split(key)
        N = buf["s"].shape[1]
        use_fw = (fw is not None) and (self.cfg.hard_follow_pi > 0.0)
        Bh = int(round(self.cfg.hard_slots * B)) if (self.cfg.hard_pi_p > 0 or use_fw or os.environ.get("XMIMIC_SKIP_PI_SORT", "1") == "0") else 0
        Br = int(round(self.cfg.practice_buf_slots * B)) if (self.cfg.practice_buf_slots > 0.0 and risk_clip is not None) else 0
        Bf = self.cfg.fall_slots
        Bu = B - Bh - Br - Bf
        assert Bu >= 0, f"hard_slots ({Bh}) + practice_buf_slots ({Br}) + fall starts ({Bf}) exceed the replayed rollouts ({B})"
        age_parts, env_parts, row_parts = [], [], []
        if Bu > 0:
            age_u = rb._uniform_int(ka, buf["size"], 2 * Bu)
            if self.cfg.pi_spread & 1:
                env_u = _replay_worlds(ke, N, 2 * Bu)
            else:
                env_u = jax.random.randint(ke, (2 * Bu,), 0, N)
            row_u = rb._row(buf, age_u)
            f = buf["f"][row_u, env_u]
            if getattr(motion, "is_compact", False):
                from . import compact_motion as cm_mod

                idx, _ = cm_mod.sample_valid_starts_safe(motion, f, jax.random.fold_in(key, 313), Bu, H)
            else:
                ok = f + H <= motion.clip_end[motion.clip_id[f]]
                idx = jnp.argsort((~ok).astype(jnp.int32), stable=True)[:Bu]
            age, env, row = age_u[idx], env_u[idx], row_u[idx]
            if self.cfg.pi_lag_lead >= 0:
                lag_key = jax.random.fold_in(key, 1631)
                age, env = rb.before_height_deficit(buf, motion, lag_key, age, env, H, self.cfg.pi_lag_lead, self.cfg.pi_lag_share)
                row = rb._row(buf, age)
            age_parts.append(age); env_parts.append(env); row_parts.append(row)
        if Bh > 0:  # Bh starts from 16 B candidates, hard frames first (each with chance hard_pi_p / hard_follow_pi), then other valid ones
            k1, k2, k3 = jax.random.split(jax.random.fold_in(key, 977), 3)
            M = 16 * B
            age_h = rb._uniform_int(k1, buf["size"], M)
            env_h = jax.random.randint(k2, (M,), 0, N)
            row_h = rb._row(buf, age_h)
            f_h = buf["f"][row_h, env_h]
            ok_h = f_h + H <= motion.clip_end[motion.clip_id[f_h]]
            hard = self._hard_mask()[f_h] & (jax.random.uniform(k3, (M,)) < self.cfg.hard_pi_p)
            if use_fw:
                fb = motion.frame_bin[jnp.minimum(f_h, motion.num_frames - 1)]
                hard = hard | ((fw[fb] > 0.1) & (jax.random.uniform(jax.random.fold_in(k3, 1), (M,)) < self.cfg.hard_follow_pi))
            ih = jnp.argsort(2 * (~ok_h).astype(jnp.int32) + (~hard).astype(jnp.int32), stable=True)[:Bh]
            age_parts.insert(0, age_h[ih]); env_parts.insert(0, env_h[ih]); row_parts.insert(0, row_h[ih])
        if Br > 0:
            k1, k2, k3 = jax.random.split(jax.random.fold_in(key, 1217), 3)
            M = 4 * B
            age_r = rb._uniform_int(k1, buf["size"], M)
            env_r = jax.random.randint(k2, (M,), 0, N)
            row_r = rb._row(buf, age_r)
            f_r = buf["f"][row_r, env_r]
            cid_r = motion.clip_id[jnp.minimum(f_r, motion.num_frames - 1)]
            ok_r = (f_r + H) <= motion.clip_end[cid_r]
            sc = jnp.where(ok_r, jnp.log(jnp.maximum(risk_clip[cid_r], jnp.float32(1e-4))) + jax.random.gumbel(k3, (M,)), jnp.float32(-1e9))
            ir = jnp.argsort(-sc)[:Br]
            age_parts.append(age_r[ir]); env_parts.append(env_r[ir]); row_parts.append(row_r[ir])
        if Bf > 0:
            use = Bf
            if self.cfg.pi_fall_fade:
                if update is None:
                    raise ValueError("--pi_fall_fade needs the number of the policy update")
                at, length = self.cfg.fall_fade()
                use = Bf * jnp.clip((at + length - update.astype(jnp.float32)) / length, 0.0, 1.0)
            age_f, env_f, row_f, _ = self.fall_starts(motion, buf, jax.random.fold_in(key, 2027), Bf, use=use)
            if self.cfg.pi_fall_grad_ratio > 0.0:
                if len(age_parts) == 0:
                    age, env, row = age_f, env_f, row_f
                else:
                    if len(age_parts) == 1:
                        age_n, env_n, row_n = age_parts[0], env_parts[0], row_parts[0]
                    else:
                        perm = jax.random.permutation(jax.random.fold_in(key, 1301), B - Bf)
                        age_n = jnp.concatenate(age_parts)[perm]
                        env_n = jnp.concatenate(env_parts)[perm]
                        row_n = jnp.concatenate(row_parts)[perm]
                    age = jnp.concatenate((age_n, age_f))
                    env = jnp.concatenate((env_n, env_f))
                    row = jnp.concatenate((row_n, row_f))
            else:
                age_parts.append(age_f); env_parts.append(env_f); row_parts.append(row_f)
        if not (Bf > 0 and self.cfg.pi_fall_grad_ratio > 0.0):
            if len(age_parts) == 1:
                age, env, row = age_parts[0], env_parts[0], row_parts[0]
            else:
                perm = jax.random.permutation(jax.random.fold_in(key, 1301), B)
                age = jnp.concatenate(age_parts)[perm]
                env = jnp.concatenate(env_parts)[perm]
                row = jnp.concatenate(row_parts)[perm]
        if self.cfg.lag_starts:  # the first ones, the rest of the batch stays as it is
            n = max(1, round(self.cfg.lag_starts * B))
            age_l, env_l, found = self.lag_starts(motion, buf, jax.random.fold_in(key, 1631), n)
            age = age.at[:n].set(jnp.where(found, age_l, age[:n]))
            env = env.at[:n].set(jnp.where(found, env_l, env[:n]))
            row = rb._row(buf, age)
        ep_step = buf["ep_step"][row, env]
        back = jnp.arange(hist - 1, -1, -1)
        back = jnp.minimum(back[None, :], ep_step[:, None])
        back = jnp.minimum(back, age[:, None])
        hrows = rb._row(buf, age[:, None] - back)
        henv = env[:, None]
        skeys = ("s", "a_prev", "xi", "f") + tuple(k for k in ("a_prev2", "delay_sub") if k in buf)
        start = {k: buf[k][row, env] for k in skeys}
        hist_d = {k: buf[k][hrows, henv] for k in ("s", "a_prev", "xi", "f")}
        return start, hist_d

    def lag_starts(self, motion, buf, key, B, candidates=128, late=48, height=0.06):
        """B replayed states ``lag_lead`` steps before one in which the pelvis is more than ``height`` m below the reference, at least ``late`` steps
        into the episode -> (age, world, found). Each is the first of ``candidates`` random states that fits; found is False where none does."""
        k_age, k_env = jax.random.split(key)
        lead = self.cfg.lag_lead
        age = rb._uniform_int(k_age, buf["size"], B * candidates).reshape(B, candidates)
        env = jax.random.randint(k_env, age.shape, 0, buf["s"].shape[1])
        row = rb._row(buf, age)
        f = buf["f"][row, env]
        fits = (age >= lead) & (buf["ep_step"][row, env] >= max(late, lead)) & (f - lead + self.cfg.horizon <= motion.clip_end[motion.clip_id[f]])
        fits &= motion.root_p[f, 2] - buf["s"][row, env, 2] > height
        pick = jnp.arange(B), jnp.argmax(fits, 1)
        return age[pick] - lead, env[pick], fits[pick]

    def real_fall(self, motion, s1, f):
        """True where the state after a stored step ended its episode by a fall (and not by time or the end of the clip)."""
        return self.mdp.termination(motion, unflatten_state(s1), f + 1)

    def fall_starts(self, motion, buf, key, B, lead=(4, 48), use=None):
        """B replayed states ``lead`` steps before a real fall -> (age, world, row, found). Every fall in the buffer is as likely as any
        other, and none starts more than ``pi_fall_repeat`` rollouts on average. Slots without a fall, and those from ``use`` on, hold other valid states (found False)."""
        T, N = buf["cut"].shape
        ka, ke, kf, kl = jax.random.split(key, 4)
        fell = buf["cut"] & self.real_fall(motion, buf["s1"], buf["f"])
        fell = fell & (((jnp.arange(T)[:, None] - buf["ptr"] + buf["size"]) % T) < buf["size"])  # rows that are filled
        n = jnp.cumsum(fell.reshape(-1).astype(jnp.int32))
        i = jnp.searchsorted(n, rb._uniform_int(kf, jnp.maximum(n[-1], 1), B), side="right").clip(0, T * N - 1)
        row, env = i // N, i % N
        age, f = (row - buf["ptr"] + buf["size"]) % T, buf["f"][row, env]
        room = jnp.minimum(age, buf["ep_step"][row, env])  # steps of this episode that the buffer still holds before the fall
        least = jnp.maximum(lead[0], f + self.cfg.horizon - motion.clip_end[motion.clip_id[f]])  # the rollout must fit into the clip
        most = jnp.minimum(lead[1], room)
        back = least + jnp.minimum((jax.random.uniform(kl, (B,)) * (most - least + 1)).astype(jnp.int32), most - least)
        found = (n[-1] > 0) & (most >= least) & (jnp.arange(B) < self.cfg.pi_fall_repeat * n[-1])
        if use is not None:
            found = found & (jnp.arange(B) < use)
        M = 4 * B  # the other slots
        age_o, env_o = rb._uniform_int(ka, buf["size"], M), jax.random.randint(ke, (M,), 0, N)
        f_o = buf["f"][rb._row(buf, age_o), env_o]
        o = jnp.argsort((f_o + self.cfg.horizon > motion.clip_end[motion.clip_id[f_o]]).astype(jnp.int32), stable=True)[:B]
        age, env = jnp.where(found, age - back, age_o[o]), jnp.where(found, env, env_o[o])
        return age, env, rb._row(buf, age), found

    # ------------------------------------------------------------------ imagination
    def _noise(self, keys, B):
        """mdp.add_noise's draws for every imagined step: one uniform(k, (B, D)) per step key, in one batch."""
        D = self.obs_dim
        u = keyed_map(lambda k: jax.random.uniform(k, (B, D)), keys)
        return (2 * u - 1) * self.mdp.obs_noise

    def imagine(self, pi, pi_b, wm, wm_b, critic, critic_b, motion, start, o_hist0, keys, taps=None, rows=None, td_scale=1.0):
        """XMimic.imagine with the hoisting described in the module docstring. ``taps`` (zeros per decoder layer): defer
        the decoder's weight gradients (``policy_grads``). ``rows`` = (lo, hi, B_full): ``start`` and ``o_hist0`` are the
        rows lo:hi of a batch of B_full rollouts (a policy update split over GPUs); the observation noise is then the
        rows lo:hi of the full batch's draw, so every rollout sees the numbers it sees in the unsplit update."""
        c = self.cfg
        mdp, H, K, J, D = self.mdp, c.horizon, c.goal_frames, self.J, self.obs_dim
        defer = taps is not None
        S0, xi, f0, a_prev0 = unflatten_state(start["s"]), start["xi"], start["f"], start["a_prev"]
        B = f0.shape[0]
        xi_n = self.layout.normalize(xi)
        is_compact = bool(getattr(motion, "is_compact", False))
        ref_p_all = ref_rest_all = ref_p1 = ref_rest1 = ref_q_all = None
        if is_compact:
            last_f = motion.clip_end[motion.clip_id[f0]]
            F_all = jnp.minimum(f0[None] + jnp.arange(H + 1, dtype=f0.dtype)[:, None], last_f[None])
            F, F1 = F_all[:H], F_all[1:]
            G_all, RR_all, _, ref_p_all, ref_rest_all = motion.goal_window_with_ref(f0, H, K, once=fn.opt("once"))
            G, g_H = G_all[:H], G_all[H]
            RR = RR_all[1:]
            ref_p1, ref_rest1 = ref_p_all[1:], ref_rest_all[1:]
            ref_q_all = ref_rest_all[..., 15 : 15 + J]
        else:
            F_all = f0[None] + jnp.arange(H + 1, dtype=f0.dtype)[:, None]  # frames f0 .. f0+H
            F, F1 = F_all[:H], F_all[1:]
            G_all = motion.goal(F_all, K)
            G, g_H = G_all[:H], G_all[H]
            RR = motion.root_R[F1]  # reference root rotation in mdp.obs at frame f+1
        Gn = nets.rn_apply(pi_b["goal_norm"], G)
        if nets.PBODY:
            if c.pi_body_stencil:
                first = nets.PBODY.first_rollout(G, native=True)
            else:
                far, first = nets.PBODY.goal(G, native=True, rollout=True, once=fn.opt("once"))
        code, enc_in = self._mlp(pi["enc"], jnp.concatenate((Gn, far), -1) if nets.PBODY and nets.PBODY.far else Gn, nets.PI_ACT)
        Z = nets.with_skip(jnp.tanh(code), Gn)  # nets.pi_encode
        off, q0, alpha = self.ref[:3]
        if c.action_prior_rho > 0.0:
            qd_ref = G[..., off + J : off + 2 * J] * jnp.float32(10.0)
            GR = (G[..., off : off + J] - q0 + jnp.float32(c.action_prior_rho) * self.prior_kd_over_kp * qd_ref) / alpha
        else:
            GR = (G[..., off : off + J] - q0) / alpha  # ref-skip term of pi_apply
        if c.pi_hold_off > 0.0:
            B_tot = B if rows is None else rows[2]
            Bf = c.fall_slots if (c.pi_fall_grad_ratio > 0.0 and c.fall_slots > 0) else 0
            n_ref = round(c.pi_ref_share * c.pi_batch)
            ref_hi = B_tot - Bf
            ref_lo = max(0, ref_hi - n_ref)
            if ref_hi > ref_lo:
                k_pick, k_off, k_dur, k_t0 = jax.random.split(jax.random.fold_in(keys[0], 2903), 4)
                idx = jnp.arange(B_tot)
                in_ref = (idx >= ref_lo) & (idx < ref_hi)
                on = in_ref & (jax.random.uniform(k_pick, (B_tot,)) < jnp.float32(c.pi_hold_off))
                dur = jax.random.randint(k_dur, (B_tot,), 8, 17)
                t0 = jax.random.randint(k_t0, (B_tot,), 0, max(1, H - 15))
                ts = jnp.arange(H)[:, None]
                active = on[None, :] & (ts >= t0[None, :]) & (ts < (t0 + dur)[None, :])
                off_val = jax.random.uniform(k_off, (B_tot, J), minval=-float(c.pi_hold_scale), maxval=float(c.pi_hold_scale))
                if rows is not None:
                    active = active[:, rows[0] : rows[1]]
                    off_val = off_val[rows[0] : rows[1]]
                GR = GR + jax.lax.stop_gradient(jnp.where(active[:, :, None], off_val[None, :, :], jnp.float32(0.0)))
        NZ = self._noise(keys, B) if rows is None else self._noise(keys, rows[2])[:, rows[0] : rows[1]]  # mdp.add_noise for every step
        dq0 = xi[..., 1 : 1 + J]
        hn0 = nets.rn_apply(pi_b["obs_norm"], o_hist0).reshape(B, -1)  # normalized history, oldest first
        on = pi_b["obs_norm"]

        def obs(S, a_prev, rr):  # mdp.obs (exact), reference rotation given
            p, R, v, w, q, qd = S
            Rt = tr3(R)
            return jnp.concatenate((q - mdp.default_q - dq0, qd, mv3(Rt, w), -R[..., 2, :], a_prev, mdp.rel_ori(R, rr)), -1)

        _gc_fn = _make_gclip(_gclip_mode(c))
        clip = (lambda carry: _gc_fn(carry, jnp.float32(c.pi_gclip))) if c.pi_gclip > 0 else (lambda carry: carry)  # pi_gclip
        act_clip_fn = _ACT_CLIP[c.cot_clip_mode]
        cot_k = jnp.float32(c.cot_clip)
        use_prev2 = (c.delay_max_substeps > 0) or (c.w_action_jerk != 0.0)
        dsub = start["delay_sub"] if (c.delay_max_substeps > 0 and "delay_sub" in start) else None
        a_prev2_0 = start["a_prev2"] if (use_prev2 and "a_prev2" in start) else a_prev0

        def step(carry, x):
            if use_prev2:
                S, hn, a_prev, a_prev2 = carry
            else:
                S, hn, a_prev = carry
                a_prev2 = a_prev
            z, gr, rr, nz, tp = x
            a, ins = self._mlp(pi["dec"], jnp.concatenate((z, hn), -1), nets.PI_ACT, taps=tp, defer=defer, res=nets.PI_RES)
            a = a + gr
            if c.cot_clip > 0.0:
                a = act_clip_fn(a, cot_k)
            a_wm = delay_blend(dsub, a, a_prev, a_prev2) if dsub is not None else a
            S1, _ = self._wm_step(wm, wm_b, S, a_wm, xi_n)
            o1 = obs(S1, a, rr) + nz
            hn1 = jnp.concatenate((hn[:, D:], nets.rn_apply(on, o1)), -1)
            next_c = (S1, hn1, a, a_prev) if use_prev2 else (S1, hn1, a)
            out_y = (S1, a, a_prev, a_prev2 if use_prev2 else None, ins if defer else None)
            return clip(next_c), out_y

        if c.imag_remat == "dots":
            step = jax.checkpoint(step, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)
        elif c.imag_remat == "full":
            step = jax.checkpoint(step)
        use_ffistep = fn.opt("ffistep") and (c.obs_mode == "default") and (c.delay_max_substeps == 0)
        sd = bool(c.wm_strapdown)
        if use_ffistep:  # the state glue of a step as one block on a packed state (fn.step_glue)
            NF = 13 + 2 * J
            im, isd = wm_b["in_norm"]["mean"], nets.rn_std(wm_b["in_norm"])
            Cst = fn.step_consts(nets.rn_std(wm_b["out_norm"], 1e-4), wm_b["out_norm"]["mean"], mdp.default_q, on["mean"], nets.rn_std(on), im, isd)
            tail_m, tail_s = im[NF:], isd[NF:]
            ft0 = (invariant_features(S0, strapdown=sd) - im[:NF]) / isd[:NF]
            RR9 = RR.reshape(H, B, 9)

            dec_bf = [{**l, "w": sg(l["w"]).astype(BF16)} for l in pi["dec"]] if defer else pi["dec"]
            wm_bf = [{**l, "w": sg(l["w"]).astype(BF16)} for l in wm["net"]]
            a_m, a_inv = tail_m[:J], 1.0 / tail_s[:J]
            NX = J + xi_n.shape[-1]
            xi_norm = (xi_n - tail_m[J:NX]) / tail_s[J:NX]
            body = lambda X, a: (nets.BODY(X, a, xi_n, tail_m[NX:], tail_s[NX:]),) if nets.BODY else ()  # noqa: E731

            use_hnbf16 = fn.opt("hnbf16") and BF16 == jnp.bfloat16
            use_ffiglue = fn.opt("ffiglue") and nets.BODY is None and BF16 == jnp.bfloat16 and fn.ffk.available()
            use_ffid2w = (fn.opt("ffiglue") or fn.opt("ffid2w")) and BF16 == jnp.bfloat16 and fn.ffk.available()
            use_ffihn = (fn.opt("ffiglue") or fn.opt("ffihn")) and use_hnbf16 and fn.ffk.available()

            pb, on_m, on_s = nets.PBODY if nets.PBODY and nets.PBODY.near else None, on["mean"], nets.rn_std(on)

            def step_k(carry, x):
                X, ft, hn, a_prev = carry
                if pb:
                    x, near1 = x
                    hn, newest = hn
                z, gr, rr, nz, tp = x
                zhn = jnp.concatenate((z.astype(BF16), hn), -1) if use_hnbf16 else jnp.concatenate((z, hn), -1)
                if pb:
                    zhn = jnp.concatenate((zhn, pb.now(newest * on_s + on_m, near1, native=True).astype(zhn.dtype)), -1)
                a_raw, ins = self._mlp(dec_bf, zhn, nets.PI_ACT, taps=tp, defer=defer, res=nets.PI_RES)
                if c.cot_clip > 0.0:
                    a_raw = act_clip_fn(a_raw, cot_k)
                if use_ffid2w and nets.BODY is None:
                    a, xw = fn.dec_to_wm(a_raw, gr, ft, a_m, a_inv, xi_norm)
                elif use_ffid2w and nets.BODY is not None:
                    a = a_raw + gr
                    bf_out = nets.BODY(X, a, xi_n, tail_m[NX:], tail_s[NX:])
                    xw = fn.dec_to_wm_body(a, ft, a_m, a_inv, xi_norm, bf_out)
                else:
                    a = a_raw + gr
                    xw = jnp.concatenate((ft, (a - a_m) * a_inv, xi_norm, *body(X, a)), -1)  # rn_apply(in_norm, wm_inputs(S, a, xi_n))
                y, _ = self._mlp(wm_bf, xw, nets.WM_ACT, frozen=True)  # the policy gradient needs no world-model weight gradient
                X1, o1n, ft1 = fn.step_glue(X, y, a, rr, nz, dq0, Cst, strapdown=sd)
                if use_hnbf16:
                    hn1 = fn.hn_shift(hn, o1n) if (use_ffihn and hn.shape[1] > D) else jnp.concatenate((hn[:, D:], o1n.astype(BF16)), -1)
                else:
                    hn1 = jnp.concatenate((hn[:, D:], o1n), -1)
                return clip((X1, ft1, (hn1, o1n) if pb else hn1, a)), (X1, a, a_prev, ins if defer else None)

            xs = (Z, GR, RR9, NZ, tuple(taps) if defer else None)
            X0, hist0 = fn.pack_state(S0), hn0.astype(BF16) if use_hnbf16 else hn0
            carry0 = (X0, ft0, (hist0, hn0[:, -D:]) if pb else hist0, a_prev0)
            if pb:
                xs = (xs, first)
            CB = fn.cbsplit() if H <= 32 else 0  # with 64 steps one graph is faster (1.2 ms per iteration)
            if defer and chain.usable(c, nets.BODY, D, Z.shape[-1], dec_bf, wm_bf):
                size = chain.Sizes(nets.BODY.number, nets.BODY.F, float(c.pi_gclip), float(c.cot_clip), CB, fn.opt("place"), bool(pb), fn.opt("native"), bool(getattr(c, "pi_res", 0)))
                see = dict(first=first, see=pb.now(hn0[:, -D:] * on_s + on_m, first[0], native=True)) if pb else {}
                given = dict(**see, skip=Z[..., chain.CODE :], X=carry0[0], ft=ft0, hist=hist0.astype(BF16), a=a_prev0, ref=GR, rr=RR9, noise=NZ, xi=xi_n, xi_norm=xi_norm, dq0=dq0, step=Cst,
                             dec=[(chain.pad(l["w"], *map(chain.padded, l["w"].shape)), l["b"]) for l in dec_bf],
                             wm=[(chain.pad(l["w"], *map(chain.padded, l["w"].shape)), l["b"], l.get("rms_g")) for l in wm_bf],
                             body=jnp.concatenate((tail_m[NX:], 1.0 / tail_s[NX:])), scale=jnp.concatenate((pi["dec"][-1]["b"], a_m, a_inv)))  # fmt: skip
                X_H, X_all, A, Ap, dec_in = chain.rollout(size, (Z[..., : chain.CODE], tuple(taps)), sg(given))
            elif CB and H % CB == 0:  # groups of CB steps with a graph barrier on the state after each group (fn.cbsplit)
                def group(carry, xg):
                    (X, ft, hn, ap), ys = jax.lax.scan(step_k, carry, xg, unroll=True)
                    return (fn.cb_barrier(X), ft, hn, ap), ys

                xs_g = jax.tree.map(lambda x: x.reshape((H // CB, CB) + x.shape[1:]), xs)
                roll_groups = os.environ.get("XMIMIC_IMAG_ROLL_GROUPS", "0") == "1"
                (X_H, _, _, _), ys = jax.lax.scan(group, carry0, xs_g, unroll=not roll_groups)
                X_all, A, Ap, dec_in = jax.tree.map(lambda y: y.reshape((H,) + y.shape[2:]), ys)
            else:
                (X_H, _, _, _), (X_all, A, Ap, dec_in) = jax.lax.scan(step_k, carry0, xs, unroll=True)
            S_H, S_all = fn.unpack_state(X_H), fn.unpack_state(X_all)
            Ap2 = jnp.concatenate((a_prev2_0[None], Ap[:-1]), 0) if use_prev2 else None
        else:
            xs = (Z, GR, RR, NZ, tuple(taps) if defer else None)
            init_c = (S0, hn0, a_prev0, a_prev2_0) if use_prev2 else (S0, hn0, a_prev0)
            out_c, (S_all, A, Ap, Ap2, dec_in) = jax.lax.scan(step, init_c, xs, unroll=True)
            S_H = out_c[0]
        flat = lambda x: x.reshape((-1,) + x.shape[2:])  # noqa: E731
        Sf = tuple(flat(x) for x in S_all)
        F1f = flat(F1)
        qd_prev_f = flat(jnp.concatenate((S0[5][None], S_all[5][:-1]), 0)) if c.w_qacc != 0.0 else None
        ap2_f = flat(Ap2) if (c.w_action_jerk != 0.0 and Ap2 is not None) else None
        use_imag_soa = (os.environ.get("XMIMIC_IMAG_SOA", "0") == "1") and (mdp.obs_mode == "default") and (c.w_self_col == 0.0)
        ref_p1_f = flat(ref_p1) if is_compact else None
        ref_rest1_f = flat(ref_rest1) if is_compact else None
        ref_R1_f = ref_rest1_f[..., :9].reshape((-1, 3, 3)) if is_compact else None
        ref_q1_f = flat(ref_q_all[1:]) if is_compact else None
        if use_imag_soa and is_compact:
            r, bp_f, anch = self._reward_soa_fk_compact(ref_p1_f, ref_rest1_f, Sf, flat(A), flat(Ap), c.contact_reward, a_prev2=ap2_f, qd_prev=qd_prev_f, td_scale=td_scale)
        elif use_imag_soa:
            r, bp_f, anch = self._reward_soa_fk(motion, Sf, F1f, flat(A), flat(Ap), c.contact_reward, a_prev2=ap2_f, qd_prev=qd_prev_f, td_scale=td_scale)
        else:
            if c.w_self_col != 0.0 and self.self_col is not None:
                fk_all = self.kin.forward(*Sf, all_bodies=True)
                tidx = jnp.asarray(self.kin.tracked_idx)
                fk = (fk_all[0][..., tidx, :], fk_all[1][..., tidx, :, :], fk_all[2][..., tidx, :], fk_all[3][..., tidx, :])
            else:
                fk_all = None
                fk = self.kin.forward(*Sf)
            r, anch = self._reward_fk(motion, Sf, F1f, flat(A), flat(Ap), fk, c.contact_reward, a_prev2=ap2_f, qd_prev=qd_prev_f, fk_all=fk_all, td_scale=td_scale)
            bp_f = fk[0]
        r = r.reshape(H, -1)
        r_crit = None if c.critic_gap_pen else sg(r)
        if (c.leg_gap_w > 0.0 or c.body_gap_w > 0.0) and getattr(self, "gap_nets_bf", None) is not None:
            from . import gap_nets as gn_mod

            gs = int(c.gap_stride)
            if gs > 1:
                q_sub = S_all[4][::gs]
                h_sub, b_sub = q_sub.shape[:2]
                qf_s = q_sub.reshape(h_sub * b_sub, q_sub.shape[-1])
                pen = jnp.zeros((h_sub, b_sub), jnp.float32)
                if c.leg_gap_w > 0.0:
                    if c.leg_gap_ref_cap:
                        qr_s = (ref_q_all[1:][::gs] if is_compact else motion.q[F1[::gs]]).reshape(h_sub * b_sub, -1)
                    else:
                        qr_s = None
                    pen = pen + gn_mod.leg_clearance_cost(
                        self.gap_nets_bf, qf_s, margin=c.leg_gap_margin, weight=c.leg_gap_w, compute_dtype=BF16,
                        q29_ref=qr_s, floor=c.leg_gap_floor,
                    ).reshape(h_sub, b_sub)
                if c.body_gap_w > 0.0:
                    if c.body_gap_floor == c.body_gap_margin:
                        qr_b = None
                    else:
                        qr_b = (ref_q_all[1:][::gs] if is_compact else motion.q[F1[::gs]]).reshape(h_sub * b_sub, -1)
                    pen = pen + gn_mod.admissibility_cost(
                        self.gap_nets_bf, qf_s, q29_ref=qr_b, margin=c.body_gap_margin, floor=c.body_gap_floor,
                        weight=c.body_gap_w, compute_dtype=BF16
                    ).reshape(h_sub, b_sub)
                r = r.at[::gs].add(-jnp.float32(gs) * pen)
            else:
                qf = Sf[4]
                if c.leg_gap_w > 0.0:
                    q_ref_leg = (ref_q1_f if is_compact else motion.q[F1f]) if c.leg_gap_ref_cap else None
                    r = r - gn_mod.leg_clearance_cost(
                        self.gap_nets_bf, qf, margin=c.leg_gap_margin, weight=c.leg_gap_w, compute_dtype=BF16,
                        q29_ref=q_ref_leg, floor=c.leg_gap_floor, horizon=H, lead=c.leg_gap_lead,
                    ).reshape(H, -1)
                if c.body_gap_w > 0.0:
                    q_ref_f = None if c.body_gap_floor == c.body_gap_margin else (ref_q1_f if is_compact else motion.q[F1f])
                    r = r - gn_mod.admissibility_cost(
                        self.gap_nets_bf, qf, q29_ref=q_ref_f, margin=c.body_gap_margin, floor=c.body_gap_floor,
                        weight=c.body_gap_w, compute_dtype=BF16, horizon=H, lead=c.body_gap_lead
                    ).reshape(H, -1)
        if c.term_pen > 0.0:
            rp_z = ref_p1[..., 2] if is_compact else motion.root_p[F1, 2]
            rR_22 = ref_rest1[..., 8] if is_compact else motion.root_R[F1, 2, 2]
            dz_p = jnp.abs(S_all[0][..., 2] - rp_z)
            dg_p = jnp.abs(S_all[1][..., 2, 2] - rR_22)
            height_cost = jnp.square(jax.nn.relu(dz_p - PENALTY_HEIGHT) / 0.17)
            tilt_cost = jnp.square(jax.nn.relu(dg_p - PENALTY_TILT) / 0.70)
            if 0 < c.soft_height_horizon <= H:
                # A rise can start by dipping lower and leaning further. Keep the original value and slope at the fall limit.
                soften = lambda cost: cost * (1.0 - jnp.square(jax.nn.relu(1.0 - cost)))  # noqa: E731
                height_cost = soften(height_cost)
                tilt_cost = soften(tilt_cost) if c.soft_tilt else tilt_cost
            pen_t = height_cost + tilt_cost
            pen_t = jnp.float32(c.term_pen * CONTROL_DT) * pen_t
            r = r - pen_t
            if c.critic_term_pen:
                r_crit = r_crit - sg(pen_t)
        if r_crit is None:
            r_crit = sg(r)
        ref_root_f = (ref_p1_f, ref_R1_f) if is_compact else None
        d = mdp.soft_termination(motion, Sf, F1f, rot=0.0 if c.obs_mode == "tilt" else c.term_rot,
                                 st_term=bool(c.st_term), st_sharp=c.st_term_sharp, ref_root=ref_root_f).reshape(H, -1)  # fmt: skip
        # Optional: both bootstrap paths use emitted S_all[-1] while keeping recurrent carry clipping
        if c.fix_terminal_boot:
            S_H = tuple(s[-1] for s in S_all)
        # critic bootstrap on S_H from the same kinematics (the reference runs a second forward kinematics on S_H)
        unf = lambda x: x.reshape((H, -1) + x.shape[1:])  # noqa: E731
        bp_all = unf(bp_f)
        anch_all = tuple(unf(x) for x in anch)
        f_H = F_all[H]
        feat_H = self._critic_features_fk(motion, S_H, f_H, xi_n, bp_all[-1], tuple(x[-1] for x in anch_all),
                                          rq=(ref_q_all[H] if is_compact else None))
        v_boot = self._critic_apply(critic, nets.rn_apply(critic_b["norm"], jnp.concatenate((feat_H, g_H), -1)))
        if c.critic_vmax:
            v_lim = MAX_STEP_REWARD / (1.0 - c.gamma)
            v_boot = jnp.clip(v_boot, -v_lim, v_lim) if c.critic_vclip_sym else jnp.minimum(v_boot, v_lim)
        alive = jnp.cumprod(1 - d, 0)
        c_t = jnp.concatenate((jnp.ones_like(alive[:1]), alive[:-1]), 0)
        disc = (c.pi_gam or c.gamma) ** jnp.arange(H, dtype=jnp.float32)[:, None]  # the actor's own reward discount
        if not c.pi_term_credit:
            d_p = sg(d)
            alive_p = jnp.cumprod(1 - d_p, 0)
            c_tp = jnp.concatenate((jnp.ones_like(alive_p[:1]), alive_p[:-1]), 0)
            Jr = (disc * c_tp * r).sum(0) + c.gamma**H * alive_p[-1] * v_boot
        else:
            Jr = (disc * c_t * r).sum(0) + c.gamma**H * alive[-1] * v_boot
        aux = {"S0": S0, "S_all": S_all, "F": F, "G": G, "g_H": g_H, "xi_n": xi_n, "r": r_crit, "d": d, "c_t": c_t, "surv": alive[-1],
               "F_all": F_all, "G_all": G_all, "bp_all": sg(bp_all), "anch_all": jax.tree.map(sg, anch_all)}  # fmt: skip
        if is_compact:
            aux["ref_q1"] = sg(ref_q_all[1:])
        if defer:
            aux["dec_in"] = dec_in
            if c.pi_white > 0.0:
                aux["enc_in"] = [sg(x) for x in enc_in]
        if c.pi_cvar_beta > 0.0 and c.pi_cvar_alpha > 0.0:
            jr_sg = sg(Jr)
            z = jnp.clip((jr_sg - jr_sg.mean()) / jnp.maximum(jr_sg.std(), jnp.float32(1e-4)), -4.0, 4.0)
            w_tail = jax.nn.softmax(-jnp.float32(c.pi_cvar_beta) * z) * jnp.float32(Jr.shape[0])
            w = (jnp.float32(1.0) - jnp.float32(c.pi_cvar_alpha)) + jnp.float32(c.pi_cvar_alpha) * w_tail
            pi_loss = -(w * Jr).mean()
        else:
            pi_loss = -Jr.mean()
        return pi_loss, aux

    # ------------------------------------------------------------------ critic
    def critic_features(self, motion, aux):
        """The state part of the critic inputs of the H+1 states (start and imagined), from the imagination's kinematics:
        X = concat(features, goals of the frames aux["F_all"])."""
        H = self.cfg.horizon
        S0, S_all = tuple(sg(x) for x in aux["S0"]), tuple(sg(x) for x in aux["S_all"])
        xi_n = aux["xi_n"]
        feat0 = self.mdp.critic_features(motion, S0, aux["F"][0], xi_n)
        feat = self._critic_features_fk(motion, S_all, aux["F_all"][1:], jnp.broadcast_to(xi_n, (H,) + xi_n.shape),
                                        aux["bp_all"], aux["anch_all"], rq=aux.get("ref_q1"))  # fmt: skip
        return jnp.concatenate((feat0[None], feat), 0)

    def critic_fit(self, carry, X, rews, dones, k_c, lr, ok=None):
        """The critic phase on its inputs X (H+1, B, D) and the imagined rewards and soft terminations (H, B): normalizer
        update, GAE(lambda) targets, epochs x minibatches of regression. ``carry`` holds critic, critic_b and opt_v."""
        c, H = self.cfg, self.cfg.horizon
        if c.critic_rollouts:  # every k-th: each kind of start keeps its share of the batch. The same ones in all fits of the update
            k = X.shape[1] // c.critic_rollouts
            X, rews, dones = X[:, ::k], rews[:, ::k], dones[:, ::k]
        critic_b_new = {"norm": nets.rn_update(carry["critic_b"]["norm"], X)}
        if c.critic_sym:
            critic_b_new = {"norm": sym.rn(critic_b_new["norm"], self.sym["critic_in"])}
        critic_b = jax.tree.map(lambda n, o: jnp.where(ok, n, o), critic_b_new, carry["critic_b"]) if (ok is not None and c.critic_vmax) else critic_b_new
        Xn = nets.rn_apply(critic_b["norm"], X).astype(BF16)  # what the first critic layer computes from every row
        V = self._critic_apply(carry["critic"], Xn)
        R, tg = V[-1], [None] * H
        for t in range(H - 1, -1, -1):  # the GAE recursion, unrolled (the same expression per step)
            R = rews[t] + c.gamma * (1 - dones[t]) * ((1 - c.lam) * V[t + 1] + c.lam * R)
            tg[t] = R
        targets = jnp.stack(tg)
        if c.critic_vmax:
            v_lim = MAX_STEP_REWARD / (1.0 - c.gamma)
            targets = jnp.clip(targets, -v_lim, v_lim) if c.critic_vclip_sym else jnp.minimum(targets, v_lim)
        # minibatch rows are drawn from range(H*B): the first H*B rows of the flattened (H+1, B, D) inputs are X[:-1], so
        # gather from the whole array instead of materializing the X[:-1] slice
        Xf, Yf = Xn.reshape(-1, X.shape[-1]), targets.reshape(-1)
        Pf = nets.hl_gauss_targets(Yf, -self._critic_vlim, self._critic_vlim, c.critic_hlg_atoms, c.critic_hlg_sigma) if self._critic_hlg else None
        n = Yf.shape[0]
        mb = n // c.critic_minibatches
        if (align := int(os.environ.get("XMIMIC_CRITIC_ALIGN", "0"))) and mb >= align:  # whole tiles for the matrix products
            mb -= mb % align
        P = keyed_map(lambda k: jax.random.permutation(k, n), jax.random.split(k_c, c.critic_epochs))
        perms = P[:, : mb * c.critic_minibatches].reshape(c.critic_epochs * c.critic_minibatches, mb)

        def critic_step(vc, idx):
            params, opt = vc
            if self._critic_hlg:
                vloss = lambda p: -(Pf[idx] * jax.nn.log_softmax(self._critic_logits(p, Xf[idx]).astype(jnp.float32), axis=-1)).sum(-1).mean()  # noqa: E731
            else:
                vloss = lambda p: ((self._critic_apply(p, Xf[idx]) - Yf[idx]) ** 2).mean()  # noqa: E731
            l, g = jax.value_and_grad(vloss)(params)
            if c.critic_sym:
                g = self._symg("critic", g)
            g, gn = optim.clip_by_global_norm(g, 1.0)
            c_opt_fn = fn.optim_step if c.critic_muon else optim.step
            c_kw = dict(ns_steps=c.ns_steps, ns_polar=c.ns_polar, normuon=bool(c.critic_normuon)) if c.critic_muon else {}
            if c.critic_muon and c.critic_sym:
                c_kw["sym_block"] = True
            if c.critic_vmax:
                step_ok = jnp.isfinite(gn) & (True if ok is None else ok)
                g = jax.tree.map(lambda x: jnp.where(step_ok, x, 0.0), g)
                params, opt = c_opt_fn(params, g, opt, self.critic_mask, lr, ok=step_ok, **c_kw)
            else:
                params, opt = c_opt_fn(params, g, opt, self.critic_mask, lr, **c_kw)
            return (params, opt), l

        (critic, opt_v), v_losses = jax.lax.scan(critic_step, (carry["critic"], carry["opt_v"]), perms, unroll=True)
        return critic, critic_b, opt_v, v_losses

    # ------------------------------------------------------------------ policy update
    def policy_grads(self, carry, motion, start, o_hist0, keys, rows=None):
        """(loss, aux, d loss / d pi) of the imagination, with the decoder's weight gradients deferred: bf16 zero taps on
        the decoder pre-activations collect the cotangents, ``fn.deferred_grads`` turns them into dW and db."""
        c, H = self.cfg, self.cfg.horizon
        B = start["f"].shape[0]
        td_scale = jnp.maximum(0.0, 1.0 - carry["avg_n"].astype(jnp.float32) / float(c.td_fade_it)) if c.td_fade_it > 0 else 1.0
        args = (carry["pi_b"], carry["wm"], carry["wm_b"], carry["critic"], carry["critic_b"], motion, start, o_hist0, keys)
        whole = chain.padded if fn.opt("chain") else lambda n: n  # that chain works with padded products
        taps0 = tuple(jnp.zeros((H, B, whole(layer["w"].shape[1])), BF16) for layer in carry["pi"]["dec"])
        (loss, aux), (g_pi, g_taps) = jax.value_and_grad(lambda p, t: self.imagine(p, *args, taps=t, rows=rows, td_scale=td_scale), argnums=(0, 1),
                                                         has_aux=True)(carry["pi"], taps0)  # fmt: skip
        dg = fn.deferred_grads(aux["dec_in"], g_taps)  # w and b; the other leaves of a layer (norm gains) keep autodiff's gradient
        if fn.opt("stacksum"):  # the stacks' column sums as a program output (fn.stack_stat)
            aux["dx"] = fn.stack_stat(aux["dec_in"])
        return loss, aux, {"enc": g_pi["enc"], "dec": [{**gl, "w": d["w"][: gl["w"].shape[0], : gl["w"].shape[1]], "b": d["b"][: gl["b"].shape[0]]} for gl, d in zip(g_pi["dec"], dg)]}

    def _policy_grads_with_ratio(self, carry, motion, start, o_hist0, keys):
        """Split a full batch into non-fall rows ``[0:B-Bf]`` and fall-start rows ``[B-Bf:B]``, mirror-project both
        gradients, and blend ``g_f`` so its global norm equals ``ratio_eff * ||g_n||``."""
        c, H = self.cfg, self.cfg.horizon
        B = start["f"].shape[0]
        Bf = c.fall_slots
        Bn = B - Bf
        if Bf <= 0 or Bn <= 0:
            raise ValueError(f"--pi_fall_grad_ratio needs 0 < fall_slots ({Bf}) < batch ({B})")
        sl = lambda t, a, b: jax.tree.map(lambda x: x[a:b], t)  # noqa: E731
        loss_n, aux_n, g_n = self.policy_grads(carry, motion, sl(start, 0, Bn), sl(o_hist0, 0, Bn), keys, rows=(0, Bn, B))
        loss_f, aux_f, g_f = self.policy_grads(carry, motion, sl(start, Bn, B), sl(o_hist0, Bn, B), keys, rows=(Bn, B, B))
        g_n, g_f = self._symg("pi", g_n), self._symg("pi", g_f)
        ratio_eff = jnp.float32(c.pi_fall_grad_ratio)
        if c.pi_fall_fade:
            at, length = c.fall_fade()
            ratio_eff = ratio_eff * jnp.clip((at + length - carry["avg_n"].astype(jnp.float32)) / length, 0.0, 1.0)
        grads = _blend_fall_grads(g_n, g_f, ratio_eff)
        wn, wf = jnp.float32(Bn / B), jnp.float32(Bf / B)
        rews_n, rews_f = sg(aux_n["r"]), sg(aux_f["r"])
        stats = {
            "pi": wn * loss_n + wf * loss_f,
            "ir": wn * ((aux_n["c_t"] * rews_n).sum(0) / H / 0.1).mean() + wf * ((aux_f["c_t"] * rews_f).sum(0) / H / 0.1).mean(),
            "surv": wn * aux_n["surv"].mean() + wf * aux_f["surv"].mean(),
        }
        if "dx" in aux_n:
            stats["dx"] = wn * aux_n["dx"] + wf * aux_f["dx"]
        crit_cat = {
            "feat": jnp.concatenate((self.critic_features(motion, aux_n), self.critic_features(motion, aux_f)), axis=1),
            "F": jnp.concatenate((aux_n["F_all"], aux_f["F_all"]), axis=1),
            "r": jnp.concatenate((rews_n, rews_f), axis=1),
            "d": jnp.concatenate((sg(aux_n["d"]), sg(aux_f["d"])), axis=1),
        }
        g_all = jnp.concatenate((aux_n["G_all"], aux_f["G_all"]), axis=1)
        return grads, stats, crit_cat, g_all

    def hold_grads(self, consts, carry, key):
        """(mean squared distance, its gradient times the weight) of --pi_hold: how far the actions are from those of the policy that played the last
        pass in the real simulator, on replayed observations of the clips it is to keep. Nothing is imagined. Zero before the first pass."""
        c, hold, motion, small = self.cfg, carry["hold"], consts["motion"], copy.copy(self)
        small.cfg = dataclasses.replace(c, horizon=1, pi_batch=c.pi_hold_batch, pi_ref_share=0.0, pi_fall_share=0.0, pi_fall_extra=0)

        def pull(pi):
            start, obs = small.sample_policy_batch(consts, carry["buf"], key)
            goal, keep = motion.goal(start["f"], c.goal_frames), hold["clips"][motion.clip_id[start["f"]]]
            act = lambda policy: nets.pi_apply(*policy, obs, goal, self.ref) / c.action_noise  # noqa: E731
            checked = act(hold["policy"])

            def loss(pi):
                far = ((act((pi, carry["pi_b"])) - checked) ** 2).mean(-1)
                far = (keep * far).sum() / jnp.maximum(keep.sum(), 1)
                return hold["weight"] * far, far

            grads, far = jax.grad(loss, has_aux=True)(pi)
            return far, grads

        return jax.lax.cond(hold["weight"] > 0, pull, lambda pi: (jnp.zeros(()), jax.tree.map(jnp.zeros_like, pi)), carry["pi"])

    # ------------------------------------------------------------------ policy update split over GPUs
    def _white_due(self, t, pair_even=False):
        c = self.cfg
        due = (t < 20) | (t % c.pi_white_every == 0) if c.pi_white_every > 1 else jnp.bool_(True)
        return ((t % 2 == 0) & due) if pair_even else due

    def white_zero(self, pi):
        some = slice(0, 1) if self.cfg.pi_white_in else slice(None)
        return {k: [jnp.zeros((l["w"].shape[0], l["w"].shape[0]), jnp.float32) for l in pi[k][some]] for k in ("enc", "dec")}

    def white_moments(self, aux, pi):
        c = self.cfg
        tied = bool(self.sym is not None and c.pi_sym)
        some = slice(0, 1) if c.pi_white_in else slice(None)
        now = {}
        for k in ("enc", "dec"):
            widths = [l["w"].shape[0] for l in pi[k][some]]
            now[k] = fn.second_moments(list(aux[f"{k}_in"])[some], widths=widths)
        if tied:
            both = lambda A, m: 0.5 * (A + A[jnp.asarray(m[0])][:, jnp.asarray(m[0])] * (jnp.asarray(m[1])[:, None] * jnp.asarray(m[1])[None]))  # noqa: E731
            now = {k: [both(A, self.sym["pi"][k][i]) for i, A in enumerate(v)] for k, v in now.items()}
        return now

    def white_refresh(self, old, now, t, pair_even=False):
        c = self.cfg
        tied = bool(self.sym is not None and c.pi_sym)
        tf = t.astype(jnp.float32)
        keep = jnp.where(tf < 20, jnp.minimum(c.pi_white_mem, tf / (tf + (2.0 if pair_even else 1.0))), c.pi_white_mem ** c.pi_white_every)
        cov = jax.tree.map(lambda a, b: jnp.where(jnp.isfinite(b).all(), keep * a + (1.0 - keep) * b, a), old[0], now)

        def inverse(k, i, A):
            if c.pi_white_parity and i == 0:
                return fn.parity_inverse(A, c.pi_white, self.sym["pi"][k][0])
            return fn.white_inverse(A, c.pi_white, tied=(tied and i > 0), sym_sqrt=(tied and i == 0))

        winv = {k: [inverse(k, i, A) for i, A in enumerate(v)] for k, v in cov.items()}
        if c.pi_white_parity:
            # Failed Cholesky can return NaNs despite finite inputs. Retain the last good pair.
            ok = jax.tree.map(lambda C: jnp.isfinite(C).all(), winv)
            cov = jax.tree.map(jnp.where, ok, cov, old[0])
            winv = jax.tree.map(jnp.where, ok, winv, old[1])
        return cov, winv

    def _white_chol(self, pi, winv):
        return {k: [{q: C if q == "w" else None for q in layer} for layer, C in zip(pi[k], list(winv[k]) + [None] * (len(pi[k]) - len(winv[k])))] for k in winv}


    def policy_part(self, consts, carry, key, batch, lo, hi, return_white=False, pair_even=False):
        """The gradient stage of policy_update for the rows lo:hi of ``batch`` (same ``key`` on every GPU): the gradient of
        the mean loss over these rows, its statistics, and the critic inputs of these rows. The rollouts of a batch are
        independent, so the mean of the parts' gradients over equal parts is the gradient of the unsplit update (fp32
        summation order aside). ``carry`` holds pi, pi_b, wm, wm_b, critic, critic_b, avg_n."""
        motion, H = consts["motion"], self.cfg.horizon
        k_s, k_n, k_i, k_c = jax.random.split(key, 4)
        start, o_hist0 = batch
        B = start["f"].shape[0]
        if self.cfg.pi_fall_grad_ratio > 0.0:
            if lo != 0 or hi != B:
                raise ValueError("--pi_fall_grad_ratio requires full-batch policy_part (AWLL pair=1 or 1GPU)")
            grads, stats, crit, _ = self._policy_grads_with_ratio(carry, motion, start, o_hist0, jax.random.split(k_i, H))
            return grads, stats, crit, k_c
        part = lambda t: jax.tree.map(lambda x: x[lo:hi], t)  # noqa: E731
        loss, aux, grads = self.policy_grads(carry, motion, part(start), part(o_hist0), jax.random.split(k_i, H), rows=(lo, hi, B))
        if _SYM_AT_GRAD:  # the mirror projection inside the gradient program of each learner card
            grads = self._symg("pi", grads)
        rews = sg(aux["r"])
        stats = {"pi": loss, "ir": ((aux["c_t"] * rews).sum(0) / H / 0.1).mean(), "surv": aux["surv"].mean()}
        if "dx" in aux:
            stats["dx"] = aux["dx"]
        crit = {"feat": self.critic_features(motion, aux), "F": aux["F_all"], "r": rews, "d": sg(aux["d"])}
        if return_white and self.cfg.pi_white > 0.0:
            do_w = self._white_due(carry["avg_n"], pair_even=pair_even)
            white_now = jax.lax.cond(do_w, lambda _: self.white_moments(aux, carry["pi"]), lambda _: self.white_zero(carry["pi"]), None)
            return grads, stats, crit, k_c, white_now
        return grads, stats, crit, k_c

    def policy_apply(self, carry, grads, pi_lr, white_now=None, pair_even=False):
        """The update stage of policy_update on the gradient of the whole batch: clips, MuonAdam step, weight average.
        ``carry`` holds pi, pi_b, opt_pi, avg, avg_n, nonfinite. -> (the updated entries, gradient norm)."""
        c = self.cfg
        if not _SYM_AT_GRAD:  # (the projection is linear: projected parts give the projected mean)
            grads = self._symg("pi", grads)
        grads, gn = optim.clip_by_global_norm(grads, 1.0)
        if c.pi_clip_value > 0:
            grads = jax.tree.map(lambda g: jnp.clip(g, -c.pi_clip_value, c.pi_clip_value), grads)
        finite = jnp.isfinite(gn)
        grads = jax.tree.map(lambda g: jnp.where(finite, g, 0.0), grads)
        opt_in = {k: v for k, v in carry["opt_pi"].items() if k not in ("cov", "winv")}
        chol = None
        if c.pi_white > 0.0:
            assert white_now is not None, "policy_apply needs white_now when --pi_white > 0"
            old = (carry["opt_pi"]["cov"], carry["opt_pi"]["winv"])
            do_r = self._white_due(carry["avg_n"], pair_even=pair_even)
            cov, winv = jax.lax.cond(do_r, lambda o: self.white_refresh(o, white_now, carry["avg_n"], pair_even=pair_even), lambda o: o, old)
            chol = self._white_chol(carry["pi"], winv)
        pi_sb = self.pi_sym_block_mask if (c.pi_sym and c.pi_muon_in) else bool(c.pi_sym)
        pi, opt_pi = fn.optim_step(carry["pi"], grads, opt_in, self.pi_mask, pi_lr, betas=(c.pi_beta1, 0.95), momentum=c.pi_mom, ok=finite, unit=c.pi_unit, ns_steps=c.ns_steps, ns_polar=c.ns_polar, normuon=bool(c.pi_normuon), sym_block=pi_sb, wd=c.pi_wd, in_polar=c.pi_in_polar,
                                   pi_maps=self.sym["pi"] if c.pi_in_blocks else None,
                                   temporal=(c.goal_frames, c.hist, c.z_dim + 73 * c.pi_skip) if c.pi_temporal_adam else None,
                                   history=(c.hist, c.z_dim + 73 * c.pi_skip) if c.pi_history_muon else None, chol=chol)
        if c.pi_white > 0.0:
            opt_pi = {**opt_pi, "cov": cov, "winv": winv}
        if c.pi_sym and c.pi_muon_in:
            pi = self._symg("pi", pi)
        avg = optim.ema(carry["avg"], (pi, carry["pi_b"]), self._ema_decay(carry["avg_n"]), carry["avg_n"] == 0)
        return {"pi": pi, "opt_pi": opt_pi, "avg": avg, "avg_n": carry["avg_n"] + 1,
                "nonfinite": carry["nonfinite"] + (~finite).astype(jnp.int32)}, gn  # fmt: skip


    def policy_update(self, consts, carry, key, lr, pi_lr, batch=None, critic_out=False, risk_clip=None):
        """XMimic.policy_update. ``critic_out``: skip the critic phase and return its inputs instead, for a critic that runs
        on another GPU (AWL / AWLP with critic_offload) -> (carry, stats, {feat, F, r, d, k, lr}), the critic inputs being
        X = concat(feat, motion.goal(F))."""
        c, motion, H = self.cfg, consts["motion"], self.cfg.horizon
        k_s, k_n, k_i, k_c = jax.random.split(key, 4)
        fw_pi = self._follow_w(carry["env"]) if (c.hard_follow_pi > 0.0 and c.hard_slots > 0 and "env" in carry and batch is None) else None
        start, o_hist0 = batch if batch is not None else self.sample_policy_batch(consts, carry["buf"], k_s, fw=fw_pi, risk_clip=risk_clip, practice=carry["env"].get("practice"), update=carry["avg_n"])
        keys = jax.random.split(k_i, H)
        # XMIMIC_PI_DELAY=1 (a test): the gradient is taken at the policy BEFORE the last update
        # (opt_pi["pi_old"]) and applied to the current policy. This is the update rule of two policy learner cards that
        # work half a period apart (each gradient is one update old). Off: the published update.
        # XMIMIC_PI_DELAY=2 (generation 6): only every second update (odd update count) takes the old policy. This is the
        # rule of two learner cards with the learner state on card 1: card 1 takes its gradient at the newest policy and
        # updates, card 2 works side by side on the policy before that update.
        delay = "pi_old" in carry["opt_pi"]
        g_carry = carry
        if c.pi_excursion:
            if delay:
                raise ValueError("pi_excursion with one-step policy delay")
            pi_g = _excursion(carry["pi"], carry["avg"][0], c.pi_excursion, carry["avg_n"], c.pi_excursion_at)
            g_carry = {**carry, "pi": pi_g}
        if delay:
            pi_g = carry["opt_pi"]["pi_old"]
            if os.environ.get("XMIMIC_PI_DELAY", "0") == "2":
                odd = (carry["avg_n"] % 2) == 1
                pi_g = jax.tree.map(lambda o, n: jnp.where(odd, o, n), pi_g, carry["pi"])
            g_carry = {**carry, "pi": pi_g}
        if c.pi_fall_grad_ratio > 0.0:
            if critic_out and os.environ.get("XMIMIC_CRIT_FEAT_W", "0") in ("1", "2"):
                raise ValueError("--pi_fall_grad_ratio does not support XMIMIC_CRIT_FEAT_W")
            grads, stats_r, crit_cat, g_all = self._policy_grads_with_ratio(g_carry, motion, start, o_hist0, keys)
            loss = stats_r["pi"]
            rews = crit_cat["r"]
            dones_c = crit_cat["d"]
            feat_c = crit_cat["feat"]
            F_all_c = crit_cat["F"]
            aux = None
        else:
            dreamer = self
            if c.pi_offset_share > 0.0 and H >= STEPS:
                dreamer = with_offsets(self, carry, motion, start, jax.random.fold_in(k_i, 911))
            loss, aux, grads = dreamer.policy_grads(g_carry, motion, start, o_hist0, keys)
            grads = self._symg("pi", grads)
        n_pull = {}
        if c.pi_pull > 0.0 and H >= STEPS:
            size = jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(grads))) if c.pi_pull_cap > 0.0 else None
            pull, n_pull = pull_grads(self, carry, motion, start, o_hist0, jax.tree.map(sg, aux), jax.random.fold_in(k_i, 4099), size)
            grads = jax.tree.map(jnp.add, grads, self._symg("pi", pull))
        if "hold" in carry:
            _, pull = self.hold_grads(consts, carry, jax.random.fold_in(k_s, 3571))
            grads = jax.tree.map(jnp.add, grads, self._symg("pi", pull))
        grads, gn = optim.clip_by_global_norm(grads, 1.0)
        if c.pi_clip_value > 0:
            grads = jax.tree.map(lambda g: jnp.clip(g, -c.pi_clip_value, c.pi_clip_value), grads)
        finite = jnp.isfinite(gn)
        grads = jax.tree.map(lambda g: jnp.where(finite, g, 0.0), grads)
        opt_in = {k: v for k, v in carry["opt_pi"].items() if k not in ("pi_old", "cov", "winv")}
        chol = None
        if c.pi_white > 0.0:  # second moments of the inputs of all layers, remembered over about 1 / (1 - pi_white_mem) updates, mirror-symmetric like the weights
            tied = bool(self.sym is not None and c.pi_sym)
            t = carry["avg_n"].astype(jnp.float32)

            def refresh(old):
                some = slice(0, 1) if c.pi_white_in else slice(None)
                now = {"enc": fn.second_moments(list(aux["enc_in"])[some]), "dec": fn.second_moments([x[..., : l["w"].shape[0]] for x, l in zip(aux["dec_in"], carry["pi"]["dec"])][some])}
                if tied:
                    both = lambda A, m: 0.5 * (A + A[jnp.asarray(m[0])][:, jnp.asarray(m[0])] * (jnp.asarray(m[1])[:, None] * jnp.asarray(m[1])[None]))  # noqa: E731
                    now = {k: [both(A, self.sym["pi"][k][i]) for i, A in enumerate(v)] for k, v in now.items()}
                keep = jnp.where(t < 20, jnp.minimum(c.pi_white_mem, t / (t + 1.0)), c.pi_white_mem**c.pi_white_every)
                cov = jax.tree.map(lambda a, b: jnp.where(jnp.isfinite(b).all(), keep * a + (1 - keep) * b, a), old[0], now)
                return cov, {k: [fn.white_inverse(A, c.pi_white, tied and i > 0) for i, A in enumerate(v)] for k, v in cov.items()}

            old = (carry["opt_pi"]["cov"], carry["opt_pi"]["winv"])
            cov, winv = refresh(old) if c.pi_white_every <= 1 else jax.lax.cond((t < 20) | (carry["avg_n"] % c.pi_white_every == 0), refresh, lambda o: o, old)
            chol = {k: [{q: C if q == "w" else None for q in layer} for layer, C in zip(carry["pi"][k], list(winv[k]) + [None] * (len(carry["pi"][k]) - len(winv[k])))] for k in winv}
        pi_sb = self.pi_sym_block_mask if (c.pi_sym and c.pi_muon_in) else bool(c.pi_sym)
        pi, opt_pi = fn.optim_step(carry["pi"], grads, opt_in, self.pi_mask, pi_lr, betas=(c.pi_beta1, 0.95), momentum=c.pi_mom, ok=finite, unit=c.pi_unit, ns_steps=c.ns_steps, ns_polar=c.ns_polar, normuon=bool(c.pi_normuon), sym_block=pi_sb, wd=c.pi_wd,
                                   temporal=(c.goal_frames, c.hist, c.z_dim + 73 * c.pi_skip) if c.pi_temporal_adam else None,
                                   history=(c.hist, c.z_dim + 73 * c.pi_skip) if c.pi_history_muon else None, chol=chol,
                                   in_polar=c.pi_in_polar, pi_maps=self.sym["pi"] if c.pi_in_blocks else None)
        if c.pi_white > 0.0:
            opt_pi = {**opt_pi, "cov": cov, "winv": winv}
        if c.pi_sym and c.pi_muon_in:
            pi = self._symg("pi", pi)
        if delay:
            opt_pi = {**opt_pi, "pi_old": jax.tree.map(lambda x: x + 0, carry["pi"])}
        avg = optim.ema(carry["avg"], (pi, carry["pi_b"]), self._ema_decay(carry["avg_n"]), carry["avg_n"] == 0)
        if aux is None:
            stats = {**stats_r, "gn": gn}
        else:
            rews = sg(aux["r"])
            stats = {"pi": loss, "ir": ((aux["c_t"] * rews).sum(0) / H / 0.1).mean(), "gn": gn, "surv": aux["surv"].mean()}
            stats |= n_pull
            if "dx" in aux:
                stats["dx"] = aux["dx"]
        new = {"pi": pi, "opt_pi": opt_pi, "avg": avg, "avg_n": carry["avg_n"] + 1, "nonfinite": carry["nonfinite"] + (~finite).astype(jnp.int32)}
        if aux is None:
            if critic_out:
                crit = {"feat": feat_c, "F": F_all_c, "r": rews, "d": dones_c, "k": k_c, "lr": lr}
                return {**carry, **new}, stats, crit
            X = jnp.concatenate((feat_c, g_all), -1)
            critic, critic_b, opt_v, v_losses = self.critic_fit(carry, X, rews, dones_c, k_c, lr, ok=finite)
            stats = {"pi": loss, "v": v_losses[-1], **{k: stats[k] for k in ("ir", "gn", "surv", "dx") if k in stats}}
            return {**carry, **new, "critic": critic, "critic_b": critic_b, "opt_v": opt_v}, stats
        if critic_out and os.environ.get("XMIMIC_CRIT_FEAT_W", "0") in ("1", "2"):
            # (MACH candidate): the critic features of the H+1 states are needed only by the critic
            # fit, which runs on the world-model card (critic_offload). Send the imagination's kinematics instead, and let
            # that card call critic_features (multi_gpu.crit_learner). The policy card is the period of AWL and AWLP.
            kin = {"S0": tuple(sg(x) for x in aux["S0"]), "S_all": tuple(sg(x) for x in aux["S_all"]), "F_all": aux["F_all"],
                   "xi_n": sg(aux["xi_n"]), "bp_all": aux["bp_all"], "anch_all": aux["anch_all"]}  # fmt: skip
            crit = {"aux": kin, "F": aux["F_all"], "r": rews, "d": sg(aux["d"]), "k": k_c, "lr": lr}
            if os.environ.get("XMIMIC_CRIT_FEAT_W", "0") == "2":  # CHECK MODE: the features of this card travel too, the
                crit["feat"] = self.critic_features(motion, aux)  # world-model card compares them with the ones it builds
            return {**carry, **new}, stats, crit
        if critic_out:
            feat = self.critic_features(motion, aux)
            if os.environ.get("XMIMIC_CRIT_FEAT_ZERO", "0") == "1":
                # a SPEED CELL, NOT a training mode: the policy program sends zeros instead of the
                # critic features, so XLA drops their kernels. The rate against the normal run is the upper bound of what
                # "critic features built on the world-model card" can give (the policy card is the period of AWLP and AWL).
                feat = jnp.zeros(feat.shape, feat.dtype)
            crit = {"feat": feat, "F": aux["F_all"], "r": rews, "d": sg(aux["d"]), "k": k_c, "lr": lr}
            return {**carry, **new}, stats, crit
        seen, dones = aux, sg(aux["d"])
        if c.critic_rollouts and fn.opt("once"):  # the inputs of the rollouts that critic_fit reads, not of all
            some = slice(None, None, rews.shape[1] // c.critic_rollouts)
            rews, dones = rews[:, some], dones[:, some]
            seen = {**{k: jax.tree.map(lambda x: x[some], aux[k]) for k in ("S0", "xi_n")},
                    **{k: jax.tree.map(lambda x: x[:, some], aux[k]) for k in ("S_all", "F", "F_all", "G_all", "bp_all", "anch_all", "ref_q1") if aux.get(k) is not None}}  # fmt: skip
        X = jnp.concatenate((self.critic_features(motion, seen), seen["G_all"]), -1)
        critic, critic_b, opt_v, v_losses = self.critic_fit(carry, X, rews, dones, k_c, lr, ok=finite)
        stats = {"pi": loss, "v": v_losses[-1], **{k: stats[k] for k in ("ir", "gn", "surv", "dx", "searched", "pulled") if k in stats}}
        return {**carry, **new, "critic": critic, "critic_b": critic_b, "opt_v": opt_v}, stats

    # ------------------------------------------------------------------ world model
    def sample_wm_batch(self, buf, key, fw=None, risk_clip=None, motion=None):
        """rb.sample_windows plus optional hard/risk window slots and the mirroring of the reference wm_update."""
        c, mir, n = self.cfg, self.mirror, self.n_mirror
        need_f = (c.wm_val_consist > 0.0) or (c.wm_val_grad_w > 0.0)
        if c.hard_slots > 0:
            w = self._hard_windows(buf, key, c.wm_batch, c.wm_window, fw, include_f=need_f)
        elif c.practice_buf_slots > 0.0 and risk_clip is not None and motion is not None:
            w = self._risk_windows(buf, key, c.wm_batch, c.wm_window, risk_clip, motion, include_f=need_f)
        elif c.wm_low_share > 0 or c.wm_far_share > 0:
            w = rb.sample_windows(buf, key, c.wm_batch, c.wm_window, include_f=need_f, low_share=c.wm_low_share,
                                  far_share=c.wm_far_share, far=lambda x, f: drifted(motion, x, f))  # fmt: skip
        else:
            w = rb.sample_windows(buf, key, c.wm_batch, c.wm_window, include_f=need_f)
        if n > 0:
            ms = lambda x: flatten_state(mir.state(unflatten_state(x)))  # noqa: E731
            for k_, f_ in (("s", ms), ("s1", ms), ("a", mir.joints), ("a_prev", mir.joints), ("xi", mir.xi)):
                w[k_] = jnp.concatenate((f_(w[k_][:n]), w[k_][n:]))
        return w

    def _wm_targets(self, w, wm_b):
        """The world-model loss inputs that do not depend on its parameters (start state, targets, frames, error scale)."""
        S0 = unflatten_state(w["s"][:, 0])
        T = unflatten_state(w["s1"])
        p, R, v, wv, q, qd = T
        Rt = tr3(R)
        Ht = Rt if self.cfg.wm_strapdown else tr3(yaw_mat(R))
        return {"S0": S0, "xi_n": self.layout.normalize(w["xi"]), "T": T, "Rt": Rt, "Ht": Ht,
                "std": jnp.maximum(nets.rn_std(wm_b["inc_norm"], 1e-4), self.err_floor)}  # fmt: skip

    def wm_loss(self, wm, wm_b, w, pre, taps):
        """XMimic.wm_loss from precomputed targets, with bf16 taps for deferred weight gradients; also returns the stacked
        (window, B, in) bf16 inputs of every layer."""
        c = self.cfg
        sd = bool(c.wm_strapdown)
        S, xi_n = pre["S0"], pre["xi_n"]
        preds, ins_all, stacks = [], [], None
        if fn.opt("ffistep"):  # the state glue of a window step as the kernel pair of the imagined steps (fn.step_glue on the packed state)
            J, B, D = self.J, w["a"].shape[0], self.obs_dim
            NF = 13 + 2 * J
            im, isd = wm_b["in_norm"]["mean"], nets.rn_std(wm_b["in_norm"])
            Cst = fn.step_consts(nets.rn_std(wm_b["out_norm"], 1e-4), wm_b["out_norm"]["mean"], self.mdp.default_q, jnp.zeros((D,)), jnp.ones((D,)), im, isd)
            X, ft = fn.pack_state(S), (invariant_features(S, strapdown=sd) - im[:NF]) / isd[:NF]
            NT = NF + J + xi_n.shape[-1]
            tail_in = (jnp.concatenate((w["a"], xi_n), -1) - im[NF:NT]) / isd[NF:NT]
            body = lambda X, j: (nets.BODY(X, w["a"][:, j], xi_n[:, j], im[NT:], isd[NT:]),) if nets.BODY else ()  # noqa: E731
            wm_bf = [{**l, "w": sg(l["w"]).astype(BF16)} for l in wm["net"]]
            if chain.window_usable(c, nets.BODY, wm_bf):
                steps_first = lambda x: jnp.swapaxes(x, 0, 1)  # noqa: E731
                given = dict(X=X, ft=ft, a=steps_first(w["a"]), xi=steps_first(xi_n), xi_norm=steps_first(tail_in[..., J:]), step=Cst,
                             wm=[(chain.pad(l["w"], *map(chain.padded, l["w"].shape)), l["b"]) for l in wm_bf],
                             body=jnp.concatenate((im[NT:], 1.0 / isd[NT:])), scale=jnp.concatenate((jnp.zeros(J), im[NF : NF + J], 1.0 / isd[NF : NF + J])))  # fmt: skip
                states, stacks = chain.window(chain.Sizes(nets.BODY.number, nets.BODY.F), (tuple(taps), tuple(l["rms_g"] for l in wm["net"][:-1])), sg(given))
            else:
                for j in range(c.wm_window):
                    xw = jnp.concatenate((ft, tail_in[:, j], *body(X, j)), -1)  # rn_apply(in_norm, wm_inputs(S, a, xi_n))
                    y, ins = self._mlp(wm_bf, xw, nets.WM_ACT, taps=[t[j] for t in taps], defer=True)
                    X, ft = fn.step_glue_wm(X, y, Cst, strapdown=sd)
                    preds.append(X)
                    ins_all.append(ins)
                states = jnp.stack(preds, 1)
            ph, Rh, vh, wh, qh, qdh = fn.unpack_state(states)
        else:
            for j in range(c.wm_window):
                S, ins = self._wm_step(wm, wm_b, S, w["a"][:, j], xi_n[:, j], taps=[t[j] for t in taps], defer=True)
                preds.append(S)
                ins_all.append(ins)
            ph, Rh, vh, wh, qh, qdh = tuple(jnp.stack([P[i] for P in preds], 1) for i in range(6))
        p, R, v, wv, q, qd = pre["T"]
        Rt = pre["Rt"]
        err = jnp.concatenate((mv3(pre["Ht"], ph - p), fn.so3_log(mm3(Rt, Rh)), mv3(Rt, vh - v), mv3(Rt, wh - wv), qh - q, qdh - qd), -1)
        en = err / pre["std"]
        if c.wm_huber > 0.0:
            hd = float(c.wm_huber)
            e = (hd * hd * (jnp.sqrt(1.0 + (en / hd) ** 2) - 1.0)).mean(-1)
        else:
            e = (en ** 2).mean(-1)
        sw = w["mask"]
        if c.wm_step_gamma != 1.0:
            gw = jnp.asarray([c.wm_step_gamma ** j for j in range(c.wm_window)], dtype=jnp.float32)
            gw = gw * (c.wm_window / gw.sum())
            sw = sw * gw[None, :]
        if c.wm_low_w > 0.0:
            lw = 1.0 + jnp.float32(c.wm_low_w) * jax.nn.sigmoid((jnp.float32(c.wm_low_z) - p[..., 2]) * jnp.float32(12.5))
            lw = lw / jnp.maximum((lw * sw).sum() / jnp.maximum(sw.sum(), jnp.float32(1.0)), jnp.float32(1e-6))
            sw = sw * lw
        loss = (e * sw).sum() / w["s"].shape[0]
        return loss, (e[:, -1], stacks or [jnp.stack([ins[i] for ins in ins_all]) for i in range(len(ins_all[0]))])

    def wm_grads(self, wm, wm_b, w, pre):
        """(loss, errors of the last step, gradients) of one fit, with deferred weight gradients."""
        whole = chain.padded if fn.opt("window") else lambda n: n  # chain.window works with padded products
        taps0 = [jnp.zeros((self.cfg.wm_window, w["s"].shape[0], whole(layer["w"].shape[1])), BF16) for layer in wm["net"]]
        (loss, (e_last, ins)), (g, g_taps) = jax.value_and_grad(lambda p, t: self.wm_loss(p, wm_b, w, pre, t),
                                                                argnums=(0, 1), has_aux=True)(wm, taps0)  # fmt: skip
        dg = fn.deferred_grads(ins, g_taps)
        fb = fn.opt("ffiln")  # the LayerNorm block returns the bias gradient of its layer itself
        cut = lambda x, like: x[tuple(slice(n) for n in like.shape)]  # noqa: E731
        return loss, e_last, {"net": [{**gl, "w": cut(d["w"], gl["w"]), "b": gl["b"] if fb and "ln_g" in gl else cut(d["b"], gl["b"])} for gl, d in zip(g["net"], dg)]}

    def wm_update_presampled(self, carry, w, pre, lr):
        """XMimic.wm_update on presampled windows ``w`` and their targets ``pre``."""
        c = self.cfg
        wm, wm_b = carry["wm"], carry["wm_b"]
        loss, e_last, grads = self.wm_grads(wm, wm_b, w, pre)
        grads = self._symg("wm", grads)
        grads, _ = optim.clip_by_global_norm(grads, 1.0)
        wm_sb = self.wm_sym_block_mask if (c.wm_sym and c.wm_muon_in) else bool(c.wm_sym)
        wm, opt = fn.optim_step(wm, grads, carry["opt_wm"], self.wm_mask, lr, betas=(0.9, 0.999), momentum=c.wm_mom, unit=c.wm_unit, ns_steps=c.ns_steps, ns_polar=c.ns_polar, normuon=bool(c.wm_normuon), sym_block=wm_sb)
        if c.wm_sym and c.wm_muon_in:
            wm = self._symg("wm", wm)
        m = w["mask"][:, -1]
        return {**carry, "wm": wm, "opt_wm": opt}, {"wm": loss / c.wm_window, "wm8": (e_last * m).sum() / jnp.maximum(m.sum(), 1)}

    def _critic_val_raw(self, critic, critic_b, x):
        v = self._critic_apply(critic, nets.rn_apply(critic_b["norm"], x))
        if self.cfg.critic_vmax:
            v_lim = MAX_STEP_REWARD / (1.0 - self.cfg.gamma)
            v = jnp.clip(v, -v_lim, v_lim) if self.cfg.critic_vclip_sym else jnp.minimum(v, v_lim)
        return v

    def wm_update_vc(self, carry, w, lr, motion):
        """World-model update with optional value-consistency MSE and |dV/dx| state-error weighting (1GPU)."""
        c, mdp = self.cfg, self.mdp
        wm, wm_b, critic, critic_b = carry["wm"], carry["wm_b"], carry["critic"], carry["critic_b"]
        sd = bool(c.wm_strapdown)
        S0 = unflatten_state(w["s"][:, 0])
        xi_n = self.layout.normalize(w["xi"])
        T_st = unflatten_state(w["s1"])
        Rt = tr3(T_st[1])
        Ht = Rt if sd else tr3(yaw_mat(T_st[1]))
        std = jnp.maximum(nets.rn_std(wm_b["inc_norm"], 1e-4), self.err_floor)
        f1 = jnp.minimum(w["f"] + 1, motion.root_p.shape[0] - 1)
        g1 = motion.goal(f1, c.goal_frames)
        flat = lambda x: x.reshape((-1,) + x.shape[2:])  # noqa: E731
        f1f, xif, g1f = flat(f1), flat(xi_n), flat(g1)
        Tf = tuple(flat(x) for x in T_st)
        xt = sg(jnp.concatenate((mdp.critic_features(motion, Tf, f1f, xif), g1f), -1))
        vt_sg = sg(self._critic_val_raw(critic, critic_b, xt))
        sw_base = w["mask"]
        if c.wm_step_gamma != 1.0:
            gw = jnp.asarray([c.wm_step_gamma ** j for j in range(c.wm_window)], dtype=jnp.float32)
            gw = gw * (c.wm_window / gw.sum())
            sw_base = sw_base * gw[None, :]
        if c.wm_val_grad_w > 0.0:
            gx = jax.grad(lambda xf: self._critic_val_raw(critic, critic_b, xf).sum())(xt)
            gn = jnp.linalg.norm(gx, axis=-1).reshape(sw_base.shape)
            gn = gn / jnp.maximum(gn.mean(), jnp.float32(1e-6))
            sw_base = sw_base * (1.0 + jnp.float32(c.wm_val_grad_w) * jnp.clip(gn, 0.0, 3.0))

        def loss_fn(wm_p):
            S = S0
            preds = []
            for j in range(c.wm_window):
                S = nets.wm_step(wm_p, wm_b, S, w["a"][:, j], xi_n[:, j], CONTROL_DT, strapdown=sd)
                preds.append(S)
            Sh = tuple(jnp.stack([P[i] for P in preds], 1) for i in range(6))
            ph, Rh, vh_, wh, qh, qdh = Sh
            p, R, v, wv, q, qd = T_st
            err = jnp.concatenate((mv3(Ht, ph - p), fn.so3_log(mm3(Rt, Rh)), mv3(Rt, vh_ - v), mv3(Rt, wh - wv), qh - q, qdh - qd), -1)
            en = err / std
            if c.wm_huber > 0.0:
                hd = float(c.wm_huber)
                e = (hd * hd * (jnp.sqrt(1.0 + (en / hd) ** 2) - 1.0)).mean(-1)
            else:
                e = (en ** 2).mean(-1)
            l_st = (e * sw_base).sum() / w["s"].shape[0]
            l_v = jnp.float32(0.0)
            if c.wm_val_consist > 0.0:
                Shf = tuple(flat(x) for x in Sh)
                xh = jnp.concatenate((mdp.critic_features(motion, Shf, f1f, xif), g1f), -1)
                v_hat = self._critic_val_raw(critic, critic_b, xh)
                mf = flat(w["mask"])
                l_v = (jnp.square(v_hat - vt_sg) * mf).sum() / jnp.maximum(mf.sum(), 1.0)
            return l_st + jnp.float32(c.wm_val_consist) * l_v, e[:, -1]

        (loss, e_last), grads = jax.value_and_grad(loss_fn, has_aux=True)(wm)
        grads = self._symg("wm", grads)
        grads, _ = optim.clip_by_global_norm(grads, 1.0)
        wm_sb = self.wm_sym_block_mask if (c.wm_sym and c.wm_muon_in) else bool(c.wm_sym)
        wm1, opt = fn.optim_step(wm, grads, carry["opt_wm"], self.wm_mask, lr, betas=(0.9, 0.999), momentum=c.wm_mom, unit=c.wm_unit, ns_steps=c.ns_steps, ns_polar=c.ns_polar, normuon=bool(c.wm_normuon), sym_block=wm_sb)
        if c.wm_sym and c.wm_muon_in:
            wm1 = self._symg("wm", wm1)
        m = w["mask"][:, -1]
        return {**carry, "wm": wm1, "opt_wm": opt}, {"wm": loss / c.wm_window, "wm8": (e_last * m).sum() / jnp.maximum(m.sum(), 1)}

    def wm_updates(self, carry, k_w, lr, motion=None, risk_clip=None):
        """The iteration's wm_batches world-model updates; all windows sampled up front (keys as in the reference)."""
        keys = jax.random.split(k_w, self.cfg.wm_batches)
        fw = self._follow_w(carry["env"]) if self.cfg.hard_follow > 0 and self.cfg.hard_slots > 0 and "env" in carry else None  # one-card form only
        W = keyed_map(lambda k: self.sample_wm_batch(carry["buf"], k, fw, risk_clip=risk_clip, motion=motion), keys)
        if (self.cfg.wm_val_consist > 0.0 or self.cfg.wm_val_grad_w > 0.0) and motion is not None:
            return jax.lax.scan(lambda cr, w_: self.wm_update_vc(cr, w_, lr, motion), carry, W)
        PRE = jax.vmap(lambda w: self._wm_targets(w, carry["wm_b"]))(W)
        return jax.lax.scan(lambda cr, wp: self.wm_update_presampled(cr, wp[0], wp[1], lr), carry, (W, PRE))
