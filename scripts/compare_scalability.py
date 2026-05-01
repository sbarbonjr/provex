#!/usr/bin/env python3
"""Build a lightweight scalability summary across ProVEx and competitor outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-summary",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "benchmark" / "benchmark_summary.csv",
    )
    parser.add_argument(
        "--competitor-evaluation",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "competitors" / "evaluation" / "competitor_evaluation.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "competitors" / "evaluation",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(args.benchmark_summary)[
        ["dataset", "scorer", "graph_density", "runtime_total"]
    ].rename(columns={"scorer": "method"})
    competitors = pd.read_csv(args.competitor_evaluation)[
        ["dataset", "method", "runtime_total", "num_output_artifacts", "num_explanations"]
    ]

    merged = benchmark.merge(
        competitors,
        on=["dataset", "method"],
        how="outer",
        suffixes=("", "_competitor"),
    )
    if "runtime_total_competitor" in merged.columns:
        merged["runtime_total"] = merged["runtime_total"].fillna(merged["runtime_total_competitor"])
        merged = merged.drop(columns=["runtime_total_competitor"])
    output_path = args.output_dir / "scalability.csv"
    merged.to_csv(output_path, index=False)
    print(f"[OK] Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
