"""Convert MimicNow's fitted leg/body gap PyTorch checkpoints into a pure-NumPy .npz + parity fixture.

Usage:
  python tools/convert_gap_nets.py \
      --src /path/to/MimicNow/data/g1_description \
      --out xmimic_v6/assets/g1/gap_nets.npz
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Directory holding leg_gap_net.pt and body_gap_net.pt")
    ap.add_argument("--out", required=True, help="Output .npz path")
    ap.add_argument("--mimicnow_root", default="", help="Optional MimicNow root for parity reference fixture")
    ap.add_argument("--ref_out", default="", help="Optional .npz parity fixture path")
    args = ap.parse_args()

    leg_ck = torch.load(os.path.join(args.src, "leg_gap_net.pt"), map_location="cpu", weights_only=False)
    body_ck = torch.load(os.path.join(args.src, "body_gap_net.pt"), map_location="cpu", weights_only=False)

    leg_st = leg_ck["state"]
    body_st = body_ck["state"]

    # Determine kept non-leg non-structural pairs matching MimicNow Admissibility(skip_leg_pairs=True)
    def _is_leg(name: str) -> bool:
        return any(k in name for k in ("hip", "knee", "ankle"))

    def _side(name: str) -> str:
        return "left" if "left" in name else ("right" if "right" in name else "")

    keep = [not (_is_leg(a) and _is_leg(b) and _side(a) != _side(b)) for a, b in body_ck["pair_names"]]
    for i in body_ck.get("structural", []):
        keep[int(i)] = False
    keep_idx = np.asarray([i for i, k in enumerate(keep) if k], dtype=np.int32)

    out = {
        "leg_lo": leg_st["lo"].detach().cpu().numpy().astype(np.float32),
        "leg_span": leg_st["span"].detach().cpu().numpy().astype(np.float32),
        "leg_joints": np.asarray(leg_ck["leg_joints"], dtype=np.int32),
        "body_lo": body_st["lo"].detach().cpu().numpy().astype(np.float32),
        "body_span": body_st["span"].detach().cpu().numpy().astype(np.float32),
        "body_keep": keep_idx,
        "body_structural": np.asarray(body_ck.get("structural", []), dtype=np.int32),
        "body_n_pairs": np.asarray(int(body_ck["n_pairs"]), dtype=np.int32),
        "body_width": np.asarray(int(body_ck["width"]), dtype=np.int32),
    }
    # Transpose Linear weights (out, in) -> (in, out) for JAX matmul x @ w + b
    for i, idx in enumerate((0, 2, 4, 6)):
        out[f"leg_w{i}"] = leg_st[f"net.{idx}.weight"].detach().cpu().numpy().T.astype(np.float32)
        out[f"leg_b{i}"] = leg_st[f"net.{idx}.bias"].detach().cpu().numpy().astype(np.float32)
        out[f"body_w{i}"] = body_st[f"net.{idx}.weight"].detach().cpu().numpy().T.astype(np.float32)
        out[f"body_b{i}"] = body_st[f"net.{idx}.bias"].detach().cpu().numpy().astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **out)
    print(
        f"Saved {args.out}: leg_joints={len(out['leg_joints'])}, body_pairs={out['body_n_pairs']}, "
        f"body_keep={len(keep_idx)}, size={os.path.getsize(args.out)/1e6:.2f} MB"
    )

    if args.ref_out:
        mn_root = args.mimicnow_root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(args.src))))
        sys.path.insert(0, mn_root)
        from mimicnow.self_collision import BodyGapNet, LegGapNet

        lnet = LegGapNet()
        lnet.load_state_dict(leg_st)
        lnet.eval()
        bnet = BodyGapNet(int(body_ck["n_pairs"]), int(body_ck["width"]))
        bnet.load_state_dict(body_st)
        bnet.eval()

        rng = np.random.default_rng(1234)
        lo29 = out["body_lo"]
        hi29 = lo29 + out["body_span"]
        q = rng.uniform(lo29, hi29, size=(16, 29)).astype(np.float32)
        # Force 4 poses with legs squeezed inward (hip_roll/hip_yaw inward) to trigger P_init
        q[0, out["leg_joints"]] = np.array([0.0, -0.35, 0.2, 0.3, -0.2, 0.0, 0.0, 0.35, -0.2, 0.3, -0.2, 0.0], np.float32)
        q[1, out["leg_joints"]] = np.array([-0.2, -0.45, 0.3, 0.5, -0.3, 0.0, -0.2, 0.45, -0.3, 0.5, -0.3, 0.0], np.float32)
        q[2, out["leg_joints"]] = np.array([0.0, -0.30, 0.0, 0.2, -0.1, 0.0, 0.0, 0.30, 0.0, 0.2, -0.1, 0.0], np.float32)
        q[3, out["leg_joints"]] = np.array([0.1, -0.25, 0.1, 0.4, -0.2, 0.0, 0.1, 0.25, -0.1, 0.4, -0.2, 0.0], np.float32)
        q = np.clip(q, lo29, hi29)

        qt = torch.from_numpy(q)
        leg_idx = torch.from_numpy(out["leg_joints"].astype(np.int64))
        with torch.no_grad():
            g_leg, dg_leg = lnet.value_and_grad(qt[:, leg_idx])
            g_body = bnet(qt)[:, torch.from_numpy(keep_idx.astype(np.int64))]
            # Exact MimicNow LegSeparator P_init (gap=0.01, steps=12)
            x = qt[:, leg_idx].clone()
            g0, _ = lnet.value_and_grad(x)
            moved = g0 < 0.01
            y = x[moved]
            lo_l = torch.from_numpy(lo29[out["leg_joints"]])
            hi_l = torch.from_numpy(hi29[out["leg_joints"]])
            for _ in range(12):
                gg, dgg = lnet.value_and_grad(y)
                need = (0.012 - gg).clamp_min(0.0)
                y = torch.minimum(torch.maximum(y + (need / dgg.pow(2).sum(-1).clamp_min(1e-6)).unsqueeze(-1) * dgg, lo_l), hi_l)
            q_sep = qt.clone()
            q_sep[moved.nonzero().flatten()[:, None], leg_idx[None, :]] = y

        os.makedirs(os.path.dirname(os.path.abspath(args.ref_out)), exist_ok=True)
        np.savez(
            args.ref_out,
            q=q,
            g_leg=g_leg.numpy().astype(np.float32),
            dg_leg=dg_leg.numpy().astype(np.float32),
            g_body=g_body.numpy().astype(np.float32),
            q_sep=q_sep.numpy().astype(np.float32),
            moved=moved.numpy().astype(bool),
            lo29=lo29,
            hi29=hi29,
        )
        print(f"Saved parity fixture {args.ref_out}: moved={int(moved.sum())}/16, min_g0={float(g0.min()):.4f}m")


if __name__ == "__main__":
    main()
