"""Export the released MimicNow G1 actor and FP32 reference actions, using the official Torch policy.

    MN=/path/to/MimicNow
    PYTHONPATH="$MN" "$MN/.venv/bin/python" export_mimicnow.py "$MN/checkpoints/mimicnow_seed0.pt" seed0.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mimicnow.networks import Policy


def load_torch(ck):
    """Match MimicNow scripts/evaluate.py. This format covers its standard BONES policy only."""
    a, args, sd = ck["architecture"], ck["args"], ck["pi"]
    expected = dict(hist=10, goal_frames=10, obs_dim=99, z_dim=32, policy_hidden=[2048, 1024, 512, 256],
                    action_prior="reference_pd", action_prior_rho=0.25)
    for k, v in expected.items():
        if a[k] != v or args.get(k, v) != v:
            raise ValueError(f"Expected {k}={v!r} in the BONES policy")
    if a.get("encoder_hidden") not in (None, expected["policy_hidden"]) or args["start_gap"] != .01:
        raise ValueError("Unexpected encoder or start gap")
    if ck["checkpoint_type"] != "evaluation" or ck["format_version"] != 1:
        raise ValueError("Expected MimicNow evaluation checkpoint v1")
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in sd.values()):
        raise ValueError("Policy tensors must be finite float32")
    if sd["symmetric_policy"].item() != 1 or any((sd[n + ".var"] < 0).any() for n in ("obs_norm", "goal_norm")):
        raise ValueError("Expected symmetric policy with valid normalizers")
    pi = Policy(99, 730, hist=10, hidden=tuple(a["policy_hidden"]), encoder_hidden=a.get("encoder_hidden"),
                action_prior=a["action_prior"], action_prior_rho=a["action_prior_rho"])
    for k, v in pi.prior.state_dict().items():
        if not torch.equal(sd["prior." + k], v):
            raise ValueError(f"Policy disagrees with G1 {k}")
    pi.load_state_dict(sd, strict=True)
    return pi.eval()


@torch.inference_mode()
def export(source: Path, output: Path):
    torch.set_num_threads(1)
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        ck = torch.load(f, map_location="cpu", weights_only=True)
    pi = load_torch(ck)
    # Exercise asymmetric, nonzero-velocity goals and repeated first observations.
    rng = torch.Generator().manual_seed(510)
    h = pi.obs_norm.mean + pi.obs_norm.std() * torch.randn(32, 10, 99, generator=rng)
    g = pi.goal_norm.mean + pi.goal_norm.std() * torch.randn(32, 730, generator=rng)
    h[:8] = h[:8, :1].clone()
    h[:8, :, 64:93] = 0
    g[8:16, 44:73] = 0
    action = pi(h, g)
    if not torch.isfinite(action).all():
        raise ValueError("Non-finite Torch reference actions")
    data = {"test_oh": h.numpy(), "test_g": g.numpy(), "test_a": action.numpy()}
    for net in ("enc", "dec"):
        for i, layer in enumerate(getattr(pi, net)[::2]):
            data[f"{net}.{i}.w"] = layer.weight.T.contiguous().numpy()
            data[f"{net}.{i}.b"] = layer.bias.numpy()
    for name in ("obs", "goal", "act"):
        data[name + ".perm"] = getattr(pi, f"m_{name}_perm").int().numpy()
        data[name + ".sign"] = getattr(pi, f"m_{name}_sign").numpy()
    for name in ("obs_norm", "goal_norm", "prior"):
        for key, tensor in getattr(pi, name).state_dict().items():
            data[f"{name}.{key}"] = tensor.numpy()
    meta = dict(format="mimicnow-bones-v1", source_sha256=digest, seed=ck["seed"], iteration=ck["iteration"],
                start_gap=ck["args"]["start_gap"], rho=pi.prior.rho)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez(f, **data, meta=json.dumps(meta))
    print(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
