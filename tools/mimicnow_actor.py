"""Use XMimic's policy inputs and residual decoder with MimicNow's original Newton evaluator.

    PYTHONPATH=$MN python tools/mimicnow_actor.py --checkpoint policy.pt --output eval.json

Only the actor constructor changes. All arguments go to scripts/evaluate.py.
An ordinary actor can also use that script directly.
"""

import argparse
from functools import partial
from pathlib import Path
import runpy

import torch
import mimicnow.networks as networks
from mimicnow.networks import Policy


def fold(x, width):
    """Resize each side of the mirror independently, preserving the variance."""
    size = x.shape[-1]
    if size == width:
        return x
    if size % 2 or width % 2 or max(size, width) % min(size, width):
        raise ValueError("Residual widths must be even integer multiples")
    if size > width:
        paired = x.unflatten(-1, (2, size // width, width // 2))
        return paired.sum(-2).flatten(-2) * (width / size) ** 0.5
    halves = x.unflatten(-1, (2, size // 2))
    return torch.cat([halves] * (width // size), -1).flatten(-2) * (size / width) ** 0.5


class ResidualDecoder(torch.nn.Sequential):
    """Keep the upstream layer names and precision rules for Newton."""

    def forward(self, x):
        for i in range(0, len(self) - 1, 2):
            h = self[i + 1](self[i](x))
            x = h if i == 0 else h + fold(x, h.shape[-1])
        return self[-1](x)


class SkipPolicy(Policy):
    """Append the first normalized goal frames after the bounded latent."""

    def __init__(self, *args, pi_skip, residual=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.skip_width = 73 * pi_skip
        if self.skip_width > self.enc[0].in_features:
            raise ValueError("pi_skip exceeds the goal window")
        first = self.dec[0]
        self.dec[0] = torch.nn.Linear(first.in_features + self.skip_width, first.out_features)
        if residual:
            self.dec = ResidualDecoder(*self.dec)
            # A loader without residual support must reject the otherwise identical weights.
            self.register_buffer("residual_decoder", torch.tensor(True))

    def encode(self, goal):
        return self._encode_goal(goal)

    def _encode_goal(self, goal, coords=None):
        g = self.goal_norm(goal)
        x = torch.cat((g, coords), -1) if coords is not None else g
        z = torch.tanh(self._mlp(self.enc, x))
        return torch.cat((z, g[..., :self.skip_width]), -1)


class PointPolicy(SkipPolicy):
    """Add the features of the raw G1 goal and newest observation used during training."""

    def __init__(self, *args, pi_body, **kwargs):
        super().__init__(*args, **kwargs)
        if __package__:
            from .body_points import BodyPoints, DEC, ENC, FRAMES
        else:
            from body_points import BodyPoints, DEC, ENC, FRAMES
        if self.enc[0].in_features < 73 * (max(FRAMES) + 1):
            raise ValueError("pi_body requires at least ten goal frames")
        self.points = BodyPoints()
        self.far = pi_body in (1, 2)
        self.near = pi_body in (1, 3)
        if self.far:
            self.enc[0] = torch.nn.Linear(self.enc[0].in_features + ENC, self.enc[0].out_features)
        if self.near:
            self.dec[0] = torch.nn.Linear(self.dec[0].in_features + DEC, self.dec[0].out_features)

    def encode(self, goal):
        return self._encode_goal(goal, self.points.goal(goal)[0] if self.far else None)

    def forward(self, obs_hist, goal):
        if self.symmetric:
            raise ValueError("Expected one equivariant actor pass")
        coords, first = self.points.goal(goal)
        z = self._encode_goal(goal, coords if self.far else None)
        features = [z, self.obs_norm(obs_hist).flatten(-2)]
        if self.near:
            features.append(self.points.now(obs_hist[..., -1, :], first))
        return self.total_action(self._mlp(self.dec, torch.cat(features, -1)), goal)


def policy_for(architecture):
    residual = architecture.get("pi_res", 0)
    if type(residual) is not int or residual not in (0, 1):
        raise ValueError("pi_res must be 0 or 1")
    skip = architecture.get("pi_skip", 0)
    if type(skip) is not int or skip < 0:
        raise ValueError("pi_skip must be a nonnegative frame count")
    points = architecture.get("pi_body", 0)
    if type(points) is not int or points not in (0, 1, 2, 3):
        raise ValueError("pi_body must be 0, 1, 2 or 3")
    if points:
        return partial(PointPolicy, pi_skip=skip, residual=residual, pi_body=points)
    return partial(SkipPolicy, pi_skip=skip, residual=residual) if skip or residual else Policy


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--checkpoint")
    args, _ = parser.parse_known_args()
    script = Path(networks.__file__).resolve().parents[1] / "scripts/evaluate.py"
    actor = Policy
    if args.checkpoint:
        arch = torch.load(args.checkpoint, weights_only=True, map_location="meta")["architecture"]
        actor = policy_for(arch)
    if actor is Policy:
        return runpy.run_path(str(script), run_name="__main__")
    print(f"XMimic actor with {arch.get('pi_skip', 0)} direct goal frames", flush=True)
    if arch.get("pi_res"):
        print("Residual decoder enabled", flush=True)
    if arch.get("pi_body"):
        print(f"Body features enabled (pi_body={arch['pi_body']})", flush=True)
    networks.Policy = actor
    try:
        return runpy.run_path(str(script), run_name="__main__")
    finally:
        networks.Policy = Policy


if __name__ == "__main__":
    main()
