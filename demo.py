"""Inspect one target and compare the joints of several valid or approximate solutions."""

import argparse
from pathlib import Path

import numpy as np

from analytic import inverse
from arm import errors, forward, sample
from benchmark import load_starts, solve_pair


def inspect(index):
    candidates, selected = load_starts(Path(__file__).with_name("results") / "starts.csv")
    if not 0 <= index < len(selected):
        raise ValueError("Expected target ID 0 to 999")
    original = sample(len(selected), 2025)[index : index + 1]
    goal = forward(original)
    direct, branches = inverse(goal)
    pair = candidates[index : index + 1]
    refined, _ = solve_pair(goal, pair)
    print(
        f"Target {index} | xyz (mm) {np.round(goal[0, :3] * 1000, 3)} | valid branches {branches[0]}"
    )
    print("Method      Joint angles (rad)                              mm      deg")
    for label, q in [
        ("Original", original),
        ("Analytic", direct),
        ("Learned", pair[:, selected[index]]),
        ("Refined", refined),
    ]:
        d, a = errors(goal, forward(q))
        values = " ".join(f"{v:8.4f}" for v in q[0])
        print(f"{label:10} {values} {d[0]:8.4f} {a[0]:8.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", nargs="?", type=int, default=40)
    inspect(parser.parse_args().index)
