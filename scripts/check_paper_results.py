#!/usr/bin/env python3
"""Check that committed aggregate tables match the manuscript headline values."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO_ROOT / "results" / "paper"

EXPECTED_MACRO_F1 = {
    ("bpi_2017", "contrastive"): (200, 0.8338528684295458),
    ("bpi_2017", "mutual_information"): (200, 0.8206731391572388),
    ("road_fines", "contrastive"): (200, 0.9929835332194392),
    ("road_fines", "mutual_information"): (200, 0.9930804824089604),
    ("sepsis_clustered", "contrastive"): (200, 0.8482897955744321),
    ("sepsis_clustered", "mutual_information"): (200, 0.8541868728408185),
    ("synthetic_log", "contrastive"): (30, 1.0),
    ("synthetic_log", "mutual_information"): (30, 1.0),
    ("temporal_synthetic_log", "contrastive"): (30, 1.0),
    ("temporal_synthetic_log", "mutual_information"): (30, 1.0),
}

EXPECTED_CONTRASTIVE_STABILITY = {
    "bpi_2017": 0.7456306532663316,
    "road_fines": 0.8714924623115577,
    "sepsis_clustered": 0.5914154103852597,
    "synthetic_log": 1.0,
    "temporal_synthetic_log": 1.0,
}


def verify(results_root: Path = DEFAULT_RESULTS) -> list[str]:
    """Validate headline means, replicate counts, and stability values."""

    aggregate = pd.read_csv(results_root / "E1" / "aggregate_metrics.csv")
    stability = pd.read_csv(results_root / "E3" / "top_k_jaccard_summary.csv")
    checked: list[str] = []

    for (dataset, configuration), (expected_n, expected_mean) in EXPECTED_MACRO_F1.items():
        rows = aggregate[
            aggregate["dataset"].eq(dataset)
            & aggregate["configuration"].eq(configuration)
            & aggregate["metric"].eq("m3_macro_f1")
        ]
        if len(rows) != 1:
            raise AssertionError(
                f"Expected one macro-F1 row for {dataset}/{configuration}; found {len(rows)}"
            )
        row = rows.iloc[0]
        if int(row["n"]) != expected_n:
            raise AssertionError(
                f"Unexpected replicate count for {dataset}/{configuration}: {row['n']}"
            )
        if abs(float(row["mean"]) - expected_mean) > 1e-12:
            raise AssertionError(
                f"Unexpected macro-F1 for {dataset}/{configuration}: {row['mean']}"
            )
        checked.append(f"macro-F1 {dataset}/{configuration}")

    contrastive = stability[
        stability["experiment"].eq("E1")
        & stability["configuration"].eq("contrastive")
    ]
    for dataset, expected_value in EXPECTED_CONTRASTIVE_STABILITY.items():
        rows = contrastive[contrastive["dataset"].eq(dataset)]
        if len(rows) != 1:
            raise AssertionError(
                f"Expected one stability row for {dataset}; found {len(rows)}"
            )
        actual = float(rows.iloc[0]["mean_top_k_jaccard"])
        if abs(actual - expected_value) > 1e-12:
            raise AssertionError(f"Unexpected contrastive stability for {dataset}: {actual}")
        checked.append(f"stability {dataset}/contrastive")

    return checked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    checked = verify(args.results_root)
    print(f"[OK] Verified {len(checked)} manuscript result checks in {args.results_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
