"""Train a forward model, then invert it with two candidate joint configurations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from arm import HIGH, LOW, forward, sample
from networks import FlexibleMLP


def encode(q):
    ends = q[:, [0, 4]]
    pairs = np.stack([np.sin(ends), np.cos(ends)], axis=-1)
    middle = 2 * (q[:, 1:4] - LOW[1:4]) / (HIGH - LOW)[1:4] - 1
    return torch.tensor(np.column_stack((pairs[:, 0], middle, pairs[:, 1])), dtype=torch.float32)


def project(raw):
    def unit(pair):
        norm = pair.norm(dim=-1, keepdim=True)
        return torch.where(norm > 1e-7, pair / norm.clamp_min(1e-7), pair.new_tensor([0.0, 1.0]))

    return torch.cat([unit(raw[..., :2]), raw[..., 2:5].tanh(), unit(raw[..., 5:])], dim=-1)


def decode(x):
    middle = LOW[1:4] + (x[..., 2:5] + 1) * 0.5 * (HIGH - LOW)[1:4]
    return np.concatenate(
        [np.arctan2(x[..., 0:1], x[..., 1:2]), middle, np.arctan2(x[..., 5:6], x[..., 6:7])],
        axis=-1,
    )


def loss(y, target, span):
    """Position in 10 mm units, rotation in 5° chordal units."""
    dist = ((y[..., :3] - target[..., :3]) * span / 0.01).square().sum(-1)
    rot = (y[..., 3:] - target[..., 3:]).square().sum(-1) / (4 * (1 - np.cos(np.deg2rad(5))))
    mat = y[..., 3:].unflatten(-1, (3, 3))
    gram = mat.transpose(-1, -2) @ mat
    reg = (gram - torch.eye(3)).square().mean((-1, -2)) + (torch.linalg.det(mat) - 1).square()
    return 0.5 * (dist + rot) + 0.01 * reg


def normalize(p, center, span):
    x = torch.tensor(p, dtype=torch.float32)
    x[:, :3] = (x[:, :3] - center) / span
    return x


@torch.no_grad()
def predict(fk, ik, poses, center, span):
    x = normalize(poses, center, span)
    proposals = project(ik(x).reshape(-1, 2, 7))
    scores = loss(fk(proposals), x[:, None, :], span)
    return decode(proposals.numpy()), scores.argmin(1).numpy()


def train(count, epochs, seed, out):
    if count < 2 or epochs < 1 or seed == 2025:
        raise ValueError(
            "Use at least two examples, one epoch and a seed different from evaluation seed 2025"
        )
    torch.manual_seed(seed)
    joints = sample(count, seed)
    poses = forward(joints)
    low, high = [
        torch.tensor(v, dtype=torch.float32) for v in (poses[:, :3].min(0), poses[:, :3].max(0))
    ]
    center, span = (low + high) / 2, (high - low) / 2
    features, x = encode(joints), normalize(poses, center, span)
    fk, ik = FlexibleMLP(7, 12), FlexibleMLP(12, 14)
    out.mkdir(exist_ok=True, parents=True)
    for name, model in [("fk", fk), ("ik", ik)]:
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00002)
        for epoch in range(epochs):
            total = 0
            for ids in torch.randperm(count).split(512):
                opt.zero_grad(set_to_none=True)
                if name == "fk":
                    terms = loss(fk(features[ids]), x[ids], span)
                else:
                    candidates = project(ik(x[ids]).reshape(-1, 2, 7))
                    scores = loss(fk(candidates), x[ids, None, :], span)
                    # Only the best branch receives a gradient for each target.
                    weight = 0.01 * max(0, 1 - epoch / (0.2 * epochs))
                    joint = (candidates - features[ids, None, :]).square().mean(-1)
                    terms = (scores + weight * joint).min(1).values
                terms.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
                opt.step()
                total += terms.detach().sum().item()
            scheduler.step()
            if epoch % 5 == 0 or epoch == epochs - 1:
                print(name, epoch + 1, round(total / count, 6), flush=True)
        model.eval().requires_grad_(False)
        torch.save(model.state_dict(), out / f"{name}.pt")
    np.savez(out / "scale.npz", center=center.numpy(), span=span.numpy())
    proposals, selected = predict(fk, ik, forward(sample(1000, 2025)), center, span)
    np.savetxt(
        out / "starts.csv",
        np.column_stack([proposals.reshape(-1, 10), selected]),
        delimiter=",",
        fmt="%.10g",
        header="a1,a2,a3,a4,a5,b1,b2,b3,b4,b5,selected",
        comments="",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=60000)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    train(args.count, args.epochs, args.seed, args.out)
