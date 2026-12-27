"""Export an XMimic EMA policy for MimicNow's unchanged scripts/evaluate.py.

Run from XMimic with MimicNow (5b88138) and its Python environment::

    MN=/path/to/MimicNow
    PYTHONPATH="$MN" "$MN/.venv/bin/python" tools/xmimic_to_mimicnow.py ckpt_001000.npz policy.pt
    "$MN/.venv/bin/python" "$MN/scripts/evaluate.py" --checkpoint policy.pt --output eval.json

For a policy with --pi_body, --pi_skip or --pi_res, keep the XMimic checkout intact and run
the evaluator via PYTHONPATH="$MN" python tools/mimicnow_actor.py with the same flags.

The evaluator accepts ELU networks without hidden normalization, a 32-D latent,
and the standard G1 observation. Weight tying is already in the exported weights.
Use reference_pd with rho=0 for XMimic's position skip. The Newton evaluation
runs in FP32, whereas the embedded XMimic check uses BF16 matrix operands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mimicnow.networks import Policy


def _widths(value):
    return tuple(map(int, value.split(",") if isinstance(value, str) else value))


def checkpoint(z):
    """Build the schema consumed by the upstream evaluator, rejecting incompatible actors."""
    meta = json.loads(str(z["meta"]))
    cfg = meta["args"]
    for key, expected in (("pi_act", "elu"), ("pi_norm", "none"), ("z_dim", 32), ("obs_mode", "default")):
        if cfg.get(key, expected) != expected:
            raise ValueError(f"MimicNow requires {key}={expected!r}, got {cfg[key]!r}")
    args = {"hist": int(cfg["hist"]), "goal_frames": int(cfg["goal_frames"]), "start_gap": 0.01}
    arch = {
        "policy_hidden": _widths(cfg["dec_hidden"]),
        "encoder_hidden": _widths(cfg["enc_hidden"]),
        "action_prior": "reference_pd",
        "action_prior_rho": float(cfg.get("action_prior_rho", 0.0)),
    }
    if cfg.get("pi_gate", 0):
        raise ValueError("Unsupported gated decoder")
    if cfg.get("pi_skip", 0) != 0:
        arch["pi_skip"] = cfg["pi_skip"]
    if "pi_body" in cfg:
        arch["pi_body"] = cfg["pi_body"]
    if "pi_res" in cfg:
        arch["pi_res"] = cfg["pi_res"]
    actor = Policy
    if "pi_skip" in arch or "pi_res" in arch or "pi_body" in arch:
        if __package__:
            from .mimicnow_actor import policy_for
        else:
            from mimicnow_actor import policy_for
        actor = policy_for(arch)
    pi = actor(99, 73 * args["goal_frames"], hist=args["hist"], hidden=arch["policy_hidden"],
               encoder_hidden=arch["encoder_hidden"], action_prior=arch["action_prior"],
               action_prior_rho=arch["action_prior_rho"])
    # Preserve the official G1 PD constants. All learned parameters must come from the source.
    sd = {k: v for k, v in pi.state_dict().items() if k.startswith("prior.") or k == "residual_decoder"}
    for name, widths in (("enc", arch["encoder_hidden"]), ("dec", arch["policy_hidden"])):
        keys = {f"{name}.{i}.{leaf}" for i in range(len(widths) + 1) for leaf in ("w", "b")}
        if {k for k in z.keys() if k.startswith(name + ".")} != keys:
            raise ValueError(f"Unexpected {name} layers or normalization parameters")
        for i in range(len(widths) + 1):
            sd[f"{name}.{2*i}.weight"] = torch.from_numpy(z[f"{name}.{i}.w"].T.copy())
            sd[f"{name}.{2*i}.bias"] = torch.from_numpy(z[f"{name}.{i}.b"])
    for name in ("obs_norm", "goal_norm"):
        for key in ("mean", "var", "count"):
            k = f"{name}.{key}"
            sd[k] = torch.from_numpy(z[k])
        if (sd[f"{name}.var"] < 0).any():
            raise ValueError(f"Negative variance in {name}")
    if not all(torch.isfinite(v).all() for v in sd.values()):
        raise ValueError("Non-finite policy parameters")
    pi.load_state_dict(sd, strict=True)
    pi.eval()
    with torch.inference_mode():
        pred = pi(torch.from_numpy(z["test_oh"]), torch.from_numpy(z["test_g"])).numpy()
    ref = z["test_a"]
    if pred.shape != ref.shape or not ref.size:
        raise ValueError("Invalid checkpoint action fixture")
    err = float(np.max(np.abs(pred - ref)) / max(1.0, float(np.max(np.abs(ref)))))
    if not err < 0.05:
        raise ValueError(f"FP32 action differs from XMimic's BF16 fixture by {err:.3g} relative to peak")
    return {"pi": pi.state_dict(), "args": args, "architecture": arch, "iteration": int(meta["iteration"]),
            "xmimic_bf16_relative_error": err}


def convert(source: Path, output: Path):
    with np.load(source, allow_pickle=False) as z:
        ck = checkpoint(z)
    with source.open("rb") as f:
        ck["xmimic_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        torch.save(ck, f)
    print(json.dumps({k: v for k, v in ck.items() if k != "pi"}))
    return ck["architecture"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.checkpoint, args.output)
