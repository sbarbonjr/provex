#!/usr/bin/env python3
"""Compare max-vs-mean aggregation inside the contrastive scorer."""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from provex.evaluation import run_scorer_benchmark
from scripts.run_benchmark import DATASET_SPECS


DEFAULT_DATASETS = ("sepsis", "road_fines")
ABLATION_SCORERS = ("contrastive", "contrastive_mean")
SUMMARY_COLUMNS = [
    "dataset",
    "scorer",
    "aggregation",
    "m1_exclusivity",
    "m2_contrast_strength",
    "m3_macro_f1",
    "m3_balanced_accuracy",
    "m10_precision_recovered_patterns",
    "m11_recall_recovered_patterns",
    "m12_mean_rank_planted_patterns",
    "runtime_total",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(DATASET_SPECS),
        dest="datasets",
        help="Datasets to include. Defaults to Sepsis and Road Fines.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "contrastive_aggregation_ablation",
        help="Directory where ablation outputs will be written.",
    )
    parser.add_argument(
        "--stability-resamples",
        type=int,
        default=0,
        help="Optional stability resamples override. Defaults to 0 for fast iteration.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = args.datasets or list(DEFAULT_DATASETS)

    all_metrics: list[pd.DataFrame] = []
    for dataset_name in selected:
        spec = DATASET_SPECS[dataset_name]
        if args.stability_resamples is not None:
            spec = replace(spec, stability_resamples=args.stability_resamples)
        metrics = run_scorer_benchmark(
            spec,
            output_root=args.output_dir,
            scorers=ABLATION_SCORERS,
        ).copy()
        metrics["aggregation"] = metrics["scorer"].map(
            {"contrastive": "max", "contrastive_mean": "mean"}
        )
        all_metrics.append(metrics)
        print(f"[OK] Contrastive aggregation ablation for {dataset_name}")

    combined = pd.concat(all_metrics, ignore_index=True).sort_values(
        ["dataset", "aggregation"], kind="stable"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = combined[SUMMARY_COLUMNS].copy()
    summary_path = args.output_dir / "contrastive_aggregation_ablation.csv"
    if summary_path.exists():
        existing = pd.read_csv(summary_path)
        existing = existing[~existing["dataset"].isin(selected)]
        summary = pd.concat([existing, summary], ignore_index=True)
        summary = summary.sort_values(["dataset", "aggregation"], kind="stable").reset_index(drop=True)
    summary.to_csv(summary_path, index=False)

    pivot = summary.pivot_table(
        index="dataset",
        columns="aggregation",
        values=[
            "m1_exclusivity",
            "m2_contrast_strength",
            "m3_macro_f1",
            "m3_balanced_accuracy",
            "runtime_total",
        ],
        aggfunc="first",
    )
    pivot_path = args.output_dir / "contrastive_aggregation_ablation_pivot.csv"
    pivot.to_csv(pivot_path)

    paper_table = summary.rename(
        columns={
            "m1_exclusivity": "M1",
            "m2_contrast_strength": "M2",
            "m3_macro_f1": "Macro-F1",
            "m3_balanced_accuracy": "Balanced-Acc",
            "runtime_total": "Runtime (s)",
        }
    )
    paper_table_path = args.output_dir / "contrastive_aggregation_paper_table.csv"
    paper_table.to_csv(paper_table_path, index=False)

    print(f"[OK] Wrote {summary_path}")
    print(f"[OK] Wrote {pivot_path}")
    print(f"[OK] Wrote {paper_table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
