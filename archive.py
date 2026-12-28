"""Check historical simulation exports and retain only statistics and a downsampled trace."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from arm import errors, forward, sample
from benchmark import summary


def check(data, trajectory, out):
    saved = np.load(data, allow_pickle=False)
    q = sample(1000, 2025)
    np.testing.assert_allclose(saved["test_joints"], q, atol=1e-12, rtol=0)
    target = forward(q)
    report = {}
    for label, reference, computed in [
        ("target", saved["ik_target"], target),
        ("reached", saved["ik_reached"], forward(saved["ik_joints"])),
    ]:
        d, a = errors(reference, computed)
        if max(d.max(), a.max()) > 1e-3:
            raise ValueError("Check the frame and units of the exported poses")
        report[label + "_crosscheck"] = {"max_mm": float(d.max()), "max_deg": float(a.max())}
    for label, y, t in [
        ("fk", saved["fk_prediction"], saved["fk_truth"]),
        ("ik", saved["ik_reached"], saved["ik_target"]),
    ]:
        # Match the original trace-based angle metric on single-precision exports.
        y, t = y.astype(float), t.astype(float)
        d = np.linalg.norm(y[:, :3] - t[:, :3], axis=1) * 1000
        a = np.degrees(np.arccos(np.clip(((y[:, 3:] * t[:, 3:]).sum(1) - 1) / 2, -1, 1)))
        report[label] = summary(d, a)
    with trajectory.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    def mm(row):
        return [float(row[obj + "_" + axis]) * 1000 for obj in ["tcp", "block"] for axis in "xyz"]

    last = mm(rows[-1])
    report["transport"] = {
        "final_xy_mm": float(np.linalg.norm(np.array(last[3:5]) - [200, -100])),
        "peak_center_height_mm": max(mm(row)[5] for row in rows),
        "duration_s": float(rows[-1]["time_s"]),
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "transfer.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "time_s",
                "tool_x_mm",
                "tool_y_mm",
                "tool_z_mm",
                "block_x_mm",
                "block_y_mm",
                "block_z_mm",
            ]
        )
        for row in rows[::10] + [rows[-1]]:
            w.writerow([row["time_s"], *[round(x, 4) for x in mm(row)]])
    (out / "archive.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/archive"))
    args = parser.parse_args()
    check(args.evaluation, args.trajectory, args.out)
