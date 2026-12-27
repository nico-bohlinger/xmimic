"""Parity of the exported policy with independent FP32 arithmetic.

Run with PYTHONPATH=/path/to/MimicNow in MimicNow's Python environment.
An optional real XMimic .npz exercises the same round trip on trained weights.
"""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
if __name__ != "__main__":
    from importlib.util import find_spec
    from unittest import SkipTest

    if find_spec("mimicnow") is None or find_spec("torch") is None:
        raise SkipTest("Run this integration test in the MimicNow environment")

import torch

from mimicnow.robot import G1_JOINT_NAMES

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.body_points import BodyPoints  # noqa: E402
from tools.mimicnow_actor import policy_for  # noqa: E402
from tools.xmimic_to_mimicnow import checkpoint, convert  # noqa: E402

META = json.loads((ROOT / "assets/g1/meta.json").read_text())


def reference(z):
    """XMimic nets.pi_apply with FP32 products, independent of upstream Torch weights."""
    cfg = json.loads(str(z["meta"]))["args"]

    def norm(n, x):
        return (x - z[n + ".mean"]) / np.sqrt(z[n + ".var"] + 1e-4)

    def mlp(n, x):
        i = 0
        while True:
            prev = x
            x = x @ z[f"{n}.{i}.w"] + z[f"{n}.{i}.b"]
            i += 1
            if f"{n}.{i}.w" not in z:
                return x
            x = np.maximum(x, 0) + np.expm1(np.minimum(x, 0))
            if n == "dec" and cfg.get("pi_res") and i > 1:
                a, b = prev.shape[-1], x.shape[-1]
                halves = prev.reshape(len(x), 2, a // 2)
                if a >= b:
                    skip = halves.reshape(len(x), 2, a // b, b // 2).sum(-2)
                else:
                    skip = np.tile(halves, (1, 1, b // a))
                x += skip.reshape(x.shape) * (min(a, b) / max(a, b)) ** .5

    g = z["test_g"]
    h = norm("obs_norm", z["test_oh"]).reshape(len(g), -1)
    normalized = norm("goal_norm", g)
    mode = cfg.get("pi_body", 0)
    enc = [normalized]
    dec = [normalized[:, :73 * cfg.get("pi_skip", 0)], h]
    if mode:
        points = BodyPoints()
        coords, first = points.goal(torch.from_numpy(g))
        if mode in (1, 2):
            enc.append(coords.numpy())
        if mode in (1, 3):
            dec.append(points.now(torch.from_numpy(z["test_oh"][:, -1]), first).numpy())
    latent = np.tanh(mlp("enc", np.concatenate(enc, -1)))
    residual = mlp("dec", np.concatenate([latent, *dec], -1))
    q0 = np.asarray(META["default_joint_pos"], np.float32)
    scale = np.asarray(META["action_scale"], np.float32)
    bias = np.asarray(META["exact"]["actuator_biasprm"])[META["actuator_of_joint"]]
    kd_kp = (bias[:, 2] / bias[:, 1]).astype(np.float32)
    feedforward = cfg.get("action_prior_rho", 0.0) * kd_kp * (g[:, 44:73] * 10)
    return residual + (g[:, 15:44] - q0 + feedforward) / scale


def fixture(rho, body=0, skip=0, residual=0):
    rng = np.random.default_rng(42)
    cfg = dict(hist=3, goal_frames=2, enc_hidden="64,48", dec_hidden="80", action_prior_rho=rho, pi_sym=1)
    if body:
        cfg.update(goal_frames=10, pi_body=body, pi_skip=skip, pi_res=residual)
    if residual:
        cfg["dec_hidden"] = "80,40"
    goal = 73 * cfg["goal_frames"]
    enc = goal + (1104 if body in (1, 2) else 0)
    dec = 329 + 73 * skip + (368 if body in (1, 3) else 0)
    z = {"meta": np.array(json.dumps({"args": cfg, "iteration": 5}))}
    for name, sizes in (("enc", [enc, 64, 48, 32]), ("dec", [dec, *map(int, cfg["dec_hidden"].split(",")), 29])):
        for i, (n, m) in enumerate(zip(sizes, sizes[1:])):
            z[f"{name}.{i}.w"] = rng.normal(0, n ** -.5, (n, m)).astype(np.float32)
            z[f"{name}.{i}.b"] = rng.normal(0, .1, m).astype(np.float32)
    for name, dim in (("obs_norm", 99), ("goal_norm", goal)):
        z[name + ".mean"] = rng.normal(0, .05, dim).astype(np.float32)
        z[name + ".var"] = rng.uniform(.25, 2, dim).astype(np.float32)
        z[name + ".count"] = np.array(100, np.float32)
    z["test_oh"] = rng.standard_normal((13, 3, 99), dtype=np.float32)
    z["test_g"] = rng.standard_normal((13, goal), dtype=np.float32)
    z["test_a"] = reference(z)
    return z


def check(source, dest):
    convert(source, dest)
    ck = torch.load(dest, map_location="cpu", weights_only=True)
    a, arch = ck["args"], ck["architecture"]
    assert a["start_gap"] == .01 and list(G1_JOINT_NAMES) == META["joint_names"]
    Policy = policy_for(arch)
    policy = Policy(99, 73 * a["goal_frames"], hist=a["hist"], hidden=arch["policy_hidden"],
                    encoder_hidden=arch["encoder_hidden"], action_prior=arch["action_prior"],
                    action_prior_rho=arch["action_prior_rho"])
    policy.load_state_dict(ck["pi"], strict=True)
    assert not policy.symmetric
    assert not any(k.startswith("points.") for k in ck["pi"])
    with np.load(source) as z, torch.inference_mode():
        pred = policy.eval()(torch.from_numpy(z["test_oh"]), torch.from_numpy(z["test_g"])).numpy()
        expected = reference(z)
        np.testing.assert_allclose(pred, expected, rtol=2e-5, atol=2e-5)
        print(f"FP32 max absolute error {np.max(np.abs(pred - expected)):.3g}")


def test_round_trip():
    with tempfile.TemporaryDirectory() as d:
        for i, rho in enumerate((0., .25, .5)):
            source = Path(d) / f"{i}.npz"
            np.savez(source, **fixture(rho))
            check(source, source.with_suffix(".pt"))


def test_body_round_trip():
    with tempfile.TemporaryDirectory() as d:
        for mode, skip, residual in ((3, 0, 0), (3, 3, 0), (1, 3, 0), (2, 0, 0), (1, 3, 1)):
            source = Path(d) / f"{mode}-{skip}-{residual}.npz"
            np.savez(source, **fixture(.25, mode, skip, residual))
            check(source, source.with_suffix(".pt"))


@torch.inference_mode()
def test_decoder_floor():
    """Probe only the first target point's height. Lowering a later selected frame changes that height."""
    pi = policy_for({"pi_body": 3})(99, 730, hist=1, hidden=(), encoder_hidden=(4,))
    pi.dec[0].weight.zero_()
    pi.dec[0].bias.zero_()
    pi.dec[0].weight[0, -46] = 1
    goals = torch.zeros(11, 10, 73)
    goals[:, :, 3] = goals[:, :, 6] = 1
    goals[1, 0, 2] = .3
    for i in range(1, 10):
        goals[i + 1, i, 2] = -.3
    heights = pi(torch.zeros(11, 1, 99), goals.flatten(1))[:, 0]
    torch.testing.assert_close(heights - heights[0], torch.tensor([0., 1, 1, 1, 0, 1, 0, 1, 0, 0, 1]))


def test_rejections():
    for key, bad in (("pi_act", "silu"), ("pi_norm", "rms"), ("z_dim", 64), ("obs_mode", "tilt"),
                     ("pi_body", 1), ("pi_body", 4), ("pi_body", True), ("pi_gate", 1),
                     ("action_prior_rho", 0.75), ("test_a", None), ("var", None), ("weights", None)):
        z = fixture(0.)
        m = json.loads(str(z["meta"]))
        if key == "test_a":
            z[key][:] = 0
        elif key == "var":
            z["goal_norm.var"][0] = -1
        elif key == "weights":
            z["enc.0.w"][0, 0] = np.nan
        else:
            m["args"][key] = bad
        z["meta"] = np.array(json.dumps(m))
        try:
            checkpoint(z)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid {key}")


if __name__ == "__main__":
    test_round_trip()
    test_body_round_trip()
    test_decoder_floor()
    test_rejections()
    with tempfile.TemporaryDirectory() as d:
        for i, path in enumerate(sys.argv[1:]):
            check(Path(path), Path(d) / f"{i}.pt")
    print("MimicNow policy parity passed")
