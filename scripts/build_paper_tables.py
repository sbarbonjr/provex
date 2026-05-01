#!/usr/bin/env python3
"""Build compact paper-facing tables from benchmark and ablation outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from scripts.run_benchmark import DATASET_SPECS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-summary",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "benchmark" / "benchmark_summary.csv",
    )
    parser.add_argument(
        "--ablation-summary",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "candidate_family_ablation" / "candidate_family_ablation_summary.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "paper_tables",
    )
    parser.add_argument(
        "--competitor-comparison",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "competitors" / "evaluation" / "competitor_comparison.csv",
    )
    parser.add_argument(
        "--contrastive-aggregation",
        type=Path,
        default=(
            REPO_ROOT
            / "data"
            / "processed"
            / "contrastive_aggregation_ablation"
            / "contrastive_aggregation_paper_table.csv"
        ),
    )
    return parser.parse_args()


def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _setting_label(dataset_name: str) -> str:
    if dataset_name == "bpi_2017":
        return "Setting A - exact trace variants with cutoff"
    if dataset_name == "sepsis_clustered":
        return "Setting B - clustered trace groups"
    return "Setting C - attribute/outcome groups"


def _event_log_settings_table() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset_name, spec in DATASET_SPECS.items():
        if spec.kind != "event":
            continue
        declare_kwargs = spec.declare_backend_kwargs or {}
        rows.append(
            {
                "dataset": dataset_name,
                "setting": _setting_label(dataset_name),
                "source_path": str(spec.source_path),
                "process_details": spec.process_details,
                "partition_notes": spec.process_details,
                "trace_attribute_cols": " | ".join(spec.trace_attribute_cols),
                "candidate_families": " | ".join(spec.candidate_families),
                "declare_templates": " | ".join(spec.templates),
                "structural_templates": " | ".join(spec.structural_templates),
                "temporal_templates": " | ".join(spec.temporal_templates),
                "attribute_templates": " | ".join(spec.attribute_templates),
                "attribute_columns": " | ".join(spec.attribute_columns),
                "min_support": spec.min_support,
                "declare_backend": spec.candidate_backend,
                "declare_itemsets_support": declare_kwargs.get("itemsets_support"),
                "declare_n_jobs": declare_kwargs.get("n_jobs"),
                "top_k": spec.top_k,
                "start_activities": " | ".join(spec.start_activities),
                "end_activities": " | ".join(spec.end_activities),
            }
        )
    return pd.DataFrame(rows).sort_values("dataset", kind="stable").reset_index(drop=True)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(args.benchmark_summary)
    ablation = pd.read_csv(args.ablation_summary)
    competitor = pd.read_csv(args.competitor_comparison)
    contrastive_aggregation = pd.read_csv(args.contrastive_aggregation)

    benchmark_table = benchmark[
        [
            "dataset",
            "scorer",
            "m1_exclusivity",
            "m2_contrast_strength",
            "m3_macro_f1",
            "m3_balanced_accuracy",
            "m6_redundancy",
            "graph_density",
            "runtime_mine_candidates",
            "runtime_total",
            "m10_precision_recovered_patterns",
            "m11_recall_recovered_patterns",
            "m12_mean_rank_planted_patterns",
        ]
    ].sort_values(["dataset", "scorer"], kind="stable")
    _write_table(benchmark_table, args.output_dir / "benchmark_main_table.csv")

    benchmark_pivot = benchmark_table.pivot_table(
        index="dataset",
        columns="scorer",
        values=[
            "m1_exclusivity",
            "m2_contrast_strength",
            "m3_macro_f1",
            "m3_balanced_accuracy",
            "graph_density",
            "runtime_total",
            "m10_precision_recovered_patterns",
            "m11_recall_recovered_patterns",
        ],
        aggfunc="first",
    )
    benchmark_pivot.to_csv(args.output_dir / "benchmark_main_pivot.csv")

    ablation_table = ablation[
        [
            "base_dataset",
            "family_config",
            "m1_exclusivity",
            "m2_contrast_strength",
            "m3_macro_f1",
            "m3_balanced_accuracy",
            "graph_density",
            "runtime_mine_candidates",
            "m10_precision_recovered_patterns",
            "m11_recall_recovered_patterns",
            "m12_mean_rank_planted_patterns",
        ]
    ].sort_values(["base_dataset", "family_config"], kind="stable")
    _write_table(ablation_table, args.output_dir / "candidate_family_table.csv")

    top_family_rows: list[pd.DataFrame] = []
    for dataset, frame in ablation.groupby("base_dataset", sort=True):
        ranked = frame.sort_values(
            ["m3_macro_f1", "m2_contrast_strength", "m1_exclusivity"],
            ascending=[False, False, False],
            kind="stable",
        ).head(3)
        top_family_rows.append(ranked)
    top_family = pd.concat(top_family_rows, ignore_index=True)
    _write_table(
        top_family[
            [
                "base_dataset",
                "family_config",
                "m3_macro_f1",
                "m2_contrast_strength",
                "m1_exclusivity",
                "runtime_mine_candidates",
            ]
        ],
        args.output_dir / "candidate_family_top3.csv",
    )

    competitor_table = competitor[
        competitor["method"].isin(["contrastive", "tfidf", "frequency", "c3_flat_declare", "c1_dfg", "c2_heatmap"])
    ][
        [
            "dataset",
            "method",
            "m1_exclusivity",
            "m2_contrast_strength",
            "m3_macro_f1",
            "graph_density",
            "runtime_total",
            "m10_precision_recovered_patterns",
            "m11_recall_recovered_patterns",
            "m12_mean_rank_planted_patterns",
            "constraint_level_explanation",
            "cross_variant_unified_view",
            "relevance_ranking",
            "temporal_perspective",
            "actionability",
            "num_output_artifacts",
            "num_explanations",
        ]
    ].sort_values(["dataset", "method"], kind="stable")
    _write_table(competitor_table, args.output_dir / "competitor_table.csv")

    settings_table = _event_log_settings_table()
    _write_table(settings_table, args.output_dir / "event_log_settings.csv")

    contrastive_aggregation_table = contrastive_aggregation.sort_values(
        ["dataset", "aggregation"], kind="stable"
    )
    _write_table(
        contrastive_aggregation_table,
        args.output_dir / "contrastive_aggregation_table.csv",
    )

    print(f"[OK] Wrote {args.output_dir / 'benchmark_main_table.csv'}")
    print(f"[OK] Wrote {args.output_dir / 'benchmark_main_pivot.csv'}")
    print(f"[OK] Wrote {args.output_dir / 'candidate_family_table.csv'}")
    print(f"[OK] Wrote {args.output_dir / 'candidate_family_top3.csv'}")
    print(f"[OK] Wrote {args.output_dir / 'competitor_table.csv'}")
    print(f"[OK] Wrote {args.output_dir / 'event_log_settings.csv'}")
    print(f"[OK] Wrote {args.output_dir / 'contrastive_aggregation_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
