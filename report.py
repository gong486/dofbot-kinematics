"""Build a self-contained tolerance explorer and a static preview from a replay."""

import argparse
import json
from pathlib import Path

import numpy as np

LABELS = {
    "analytic": "解析逆解",
    "midpoint_2": "关节中点 · 2 步",
    "midpoint_30": "关节中点 · 30 步",
    "learned": "网络直接选解",
    "rerank_only": "仅几何重排",
    "single_2": "单候选 · 2 步",
    "pair_2": "双候选 · 各 2 步",
    "pair_2_tcp_plus_2mm": "工具长度多估 2 mm",
}


def render(folder, output):
    data = np.genfromtxt(folder / "errors.csv", delimiter=",", names=True)
    trace = np.loadtxt(
        Path(__file__).with_name("results") / "transfer.csv", delimiter=",", skiprows=1
    )
    series = {
        name: np.column_stack([data[key + "_mm"], data[key + "_deg"]]).tolist()
        for key, name in LABELS.items()
    }
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    output.write_text(
        template.replace(
            "/*DATA*/",
            json.dumps(
                [series, trace.tolist()], ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("report.html"))
    args = parser.parse_args()
    render(args.folder, args.output)
