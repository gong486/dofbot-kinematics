"""Replay predicted angles on held-out targets, without loading any model weights."""

import argparse
import json
from pathlib import Path

import numpy as np

from analytic import inverse
from arm import HIGH, LOW, TCP, errors, forward, refine, sample


def load_starts(path):
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if (
        rows.shape != (1000, 11)
        or not np.isfinite(rows).all()
        or not np.isin(rows[:, 10], [0, 1]).all()
    ):
        raise ValueError("Expected 1000 pairs of candidates and a binary selection")
    poses = rows[:, :10].reshape(-1, 2, 5)
    if (poses < LOW - 1e-6).any() or (poses > HIGH + 1e-6).any():
        raise ValueError("Joint outside limits")
    return poses, rows[:, 10].astype(int)


def solve_pair(target, candidates, steps=2, tool=TCP):
    """Refine both branches, choose using only the planner's assumed tool length."""
    goal = np.repeat(target, 2, axis=0)
    q = refine(goal, candidates.reshape(-1, 5), steps, tool)
    d, a = errors(goal, forward(q, tool))
    # Minimize the larger of the two tolerance ratios.
    idx = np.maximum(d, a).reshape(-1, 2).argmin(1)
    return q.reshape(-1, 2, 5)[np.arange(len(target)), idx], idx


def summary(d, a):
    return {
        "mean_mm": float(d.mean()),
        "p95_mm": float(np.percentile(d, 95)),
        "max_mm": float(d.max()),
        "mean_deg": float(a.mean()),
        "p95_deg": float(np.percentile(a, 95)),
        "pass_1mm_1deg": int(((d <= 1) & (a <= 1)).sum()),
        "pass_10mm_5deg": int(((d <= 10) & (a <= 5)).sum()),
    }


def run(starts, out):
    candidates, selection = load_starts(starts)
    target = forward(sample(len(selection), 2025))
    q = candidates[np.arange(len(selection)), selection]
    center = np.broadcast_to((HIGH + LOW) / 2, q.shape)
    both, chosen = solve_pair(target, candidates)
    direct, branches = inverse(target)
    methods = {
        "analytic": direct,
        "midpoint_2": refine(target, center),
        "midpoint_30": refine(target, center, 30),
        "learned": q,
        "rerank_only": solve_pair(target, candidates, 0)[0],
        "single_2": refine(target, q),
        "pair_2": both,
        "pair_2_tcp_plus_2mm": solve_pair(target, candidates, tool=TCP + 0.002)[0],
    }
    out.mkdir(exist_ok=True, parents=True)
    stats = {
        "branch_counts": np.bincount(branches, minlength=5).tolist(),
        "n": len(q),
        "target_seed": 2025,
        "changed_branch": int((selection != chosen).sum()),
        "methods": {},
    }
    cols = {
        "valid_branches": branches,
        "target_id": np.arange(len(q)),
        "initial_branch": selection,
        "final_branch": chosen,
    }
    for key, angles in methods.items():
        d, a = errors(target, forward(angles))
        stats["methods"][key] = summary(d, a)
        cols[key + "_mm"] = d
        cols[key + "_deg"] = a
    np.savetxt(
        out / "errors.csv",
        np.column_stack(list(cols.values())),
        header=",".join(cols),
        delimiter=",",
        comments="",
        fmt="%.9g",
    )
    text = json.dumps(stats, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=Path, default=Path("results/starts.csv"))
    parser.add_argument("--out", type=Path, default=Path("runs/replay"))
    args = parser.parse_args()
    run(args.starts, args.out)
