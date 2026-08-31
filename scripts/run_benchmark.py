#!/usr/bin/env python3
"""Run scorer benchmarks across the current ProVEx example datasets."""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from provex.evaluation import BenchmarkDatasetSpec, run_scorer_benchmark
from provex.partitioning import (
    partition_by_attribute,
    partition_by_exact_variant_with_cutoff,
    partition_by_trace_clustering,
)

BENCHMARK_CACHE_ROOT = REPO_ROOT / "data" / "processed" / "candidate_cache"

DATASET_SPECS = {
    "toy_pipeline": BenchmarkDatasetSpec(
        name="toy_pipeline",
        kind="rules",
        source_path=REPO_ROOT / "data" / "toy_rules.csv",
        process_details="Toy case-handling rule baseline",
    ),
    "loan_application": BenchmarkDatasetSpec(
        name="loan_application",
        kind="rules",
        source_path=REPO_ROOT / "data" / "loan_application_rules.csv",
        process_details="Loan application rule baseline",
    ),
    "expense_claim": BenchmarkDatasetSpec(
        name="expense_claim",
        kind="rules",
        source_path=REPO_ROOT / "data" / "expense_claim_rules.csv",
        process_details="Expense claim rule baseline",
    ),
    "bpi_2017": BenchmarkDatasetSpec(
        name="bpi_2017",
        kind="event",
        source_path=REPO_ROOT / "data" / "interim" / "bpi_2017" / "bpi_2017_events.csv",
        process_details="BPI 2017 exact trace variants with benchmark cutoff",
        trace_attribute_cols=("outcome",),
        partition_builder=lambda traces: partition_by_exact_variant_with_cutoff(
            traces,
            top_k=6,
            min_cases=250,
            other_label="Other Variants",
            include_other=False,
        ),
        templates=("Init", "End", "Response", "Precedence", "Chain Response", "Chain Precedence"),
        min_support=0.6,
        candidate_cache_dir=BENCHMARK_CACHE_ROOT / "bpi_2017",
        candidate_backend="declare4py",
        declare_backend_kwargs={"itemsets_support": 0.85, "silence_discovery_output": True, "n_jobs": 4},
    ),
    "sepsis": BenchmarkDatasetSpec(
        name="sepsis",
        kind="event",
        source_path=REPO_ROOT / "data" / "interim" / "sepsis" / "sepsis_events.csv",
        process_details="Sepsis care-path outcome groups",
        trace_attribute_cols=("outcome_group",),
        partition_builder=lambda traces: partition_by_attribute(traces, attribute="outcome_group"),
        templates=("Init", "End", "Existence", "Response", "Precedence", "Chain Response"),
        structural_templates=("Directly Follows", "Repeated Activity"),
        min_support=0.6,
        candidate_families=("declare", "structural"),
        candidate_cache_dir=BENCHMARK_CACHE_ROOT / "sepsis",
        candidate_backend="declare4py",
        declare_backend_kwargs={"itemsets_support": 0.8, "silence_discovery_output": True, "n_jobs": 3},
    ),
    "sepsis_clustered": BenchmarkDatasetSpec(
        name="sepsis_clustered",
        kind="event",
        source_path=REPO_ROOT / "data" / "interim" / "sepsis" / "sepsis_events.csv",
        process_details="Sepsis clustered trace groups",
        trace_attribute_cols=("outcome_group",),
        partition_builder=lambda traces: partition_by_trace_clustering(traces, n_clusters=3),
        templates=("Init", "End", "Existence", "Response", "Precedence"),
        structural_templates=("Directly Follows", "Repeated Activity"),
        min_support=0.6,
        candidate_families=("declare", "structural"),
        candidate_cache_dir=BENCHMARK_CACHE_ROOT / "sepsis_clustered",
        candidate_backend="declare4py",
        declare_backend_kwargs={"itemsets_support": 0.8, "silence_discovery_output": True, "n_jobs": 3},
    ),
    "request_for_payment": BenchmarkDatasetSpec(
        name="request_for_payment",
        kind="event",
        source_path=(
            REPO_ROOT
            / "data"
            / "interim"
            / "bpi_challenge_2020_request_for_payment"
            / "request_for_payment_events.csv"
        ),
        process_details="BPI 2020 Request for Payment decision outcomes",
        trace_attribute_cols=("decision_outcome", "AMOUNT_REQ"),
        partition_builder=lambda traces: partition_by_attribute(traces, attribute="decision_outcome"),
        templates=("Init", "End", "Existence", "Response", "Precedence", "Chain Response"),
        structural_templates=("Directly Follows", "Repeated Activity"),
        temporal_templates=(
            "Long Case Duration",
            "Short Case Duration",
            "Long Mean Inter-Event Time",
            "Short Mean Inter-Event Time",
            "Long Directly-Follows Delay",
        ),
        attribute_templates=("High Attribute", "Low Attribute"),
        attribute_columns=("AMOUNT_REQ",),
        min_support=0.6,
        candidate_families=("declare", "structural", "temporal", "attributes"),
        candidate_cache_dir=BENCHMARK_CACHE_ROOT / "request_for_payment",
        candidate_backend="declare4py",
        declare_backend_kwargs={"itemsets_support": 0.85, "silence_discovery_output": True, "n_jobs": 4},
    ),
    "road_fines": BenchmarkDatasetSpec(
        name="road_fines",
        kind="event",
        source_path=REPO_ROOT / "data" / "interim" / "road_fines" / "road_fines_events.csv",
        process_details="Road fines outcome groups",
        trace_attribute_cols=(
            "outcome_group",
            "amount",
            "totalPaymentAmount",
            "points",
            "vehicleClass",
            "dismissal",
            "notificationType",
        ),
        partition_builder=lambda traces: partition_by_attribute(traces, attribute="outcome_group"),
        templates=("Init", "End", "Existence", "Response", "Precedence", "Chain Response"),
        structural_templates=("Directly Follows", "Repeated Activity"),
        temporal_templates=(
            "Long Case Duration",
            "Short Case Duration",
            "Long Mean Inter-Event Time",
            "Long Directly-Follows Delay",
        ),
        attribute_templates=("Attribute Equals", "High Attribute", "Low Attribute"),
        attribute_columns=("amount", "totalPaymentAmount", "points", "vehicleClass", "dismissal", "notificationType"),
        min_support=0.65,
        candidate_families=("declare", "structural", "temporal", "attributes"),
        candidate_cache_dir=BENCHMARK_CACHE_ROOT / "road_fines",
        candidate_backend="declare4py",
        declare_backend_kwargs={"itemsets_support": 0.9, "silence_discovery_output": True, "n_jobs": 4},
        start_activities=("Create Fine",),
        end_activities=("Payment", "Send Appeal to Prefecture", "Send for Credit Collection"),
    ),
    "synthetic_log": BenchmarkDatasetSpec(
        name="synthetic_log",
        kind="event",
        source_path=REPO_ROOT / "data" / "synthetic" / "planted_patterns" / "synthetic_log.xes",
        process_details="Synthetic planted patterns",
        trace_attribute_cols=("group_label",),
        partition_builder=lambda traces: partition_by_attribute(traces, attribute="group_label"),
        templates=("Init", "End", "Absence", "Response", "Precedence", "Chain Response"),
        structural_templates=("Directly Follows", "Repeated Activity"),
        temporal_templates=("Long Directly-Follows Delay",),
        min_support=0.6,
        candidate_families=("declare", "structural", "temporal"),
        candidate_cache_dir=BENCHMARK_CACHE_ROOT / "synthetic_log",
        candidate_backend="declare4py",
        declare_backend_kwargs={"itemsets_support": 0.8, "silence_discovery_output": True, "n_jobs": 3},
        ground_truth_path=REPO_ROOT / "data" / "synthetic" / "planted_patterns" / "ground_truth.csv",
        start_activities=("Case Opened",),
        end_activities=("Case Closed",),
    ),
    "temporal_synthetic_log": BenchmarkDatasetSpec(
        name="temporal_synthetic_log",
        kind="event",
        source_path=REPO_ROOT / "data" / "synthetic" / "temporal_patterns" / "temporal_synthetic_log.xes",
        process_details="Synthetic temporal patterns",
        trace_attribute_cols=("group_label",),
        partition_builder=lambda traces: partition_by_attribute(traces, attribute="group_label"),
        templates=("Init", "End", "Existence", "Response", "Precedence", "Chain Response"),
        structural_templates=("Directly Follows", "Repeated Activity"),
        temporal_templates=(
            "Long Case Duration",
            "Short Case Duration",
            "Long Mean Inter-Event Time",
            "Short Mean Inter-Event Time",
            "Long Directly-Follows Delay",
            "Short Directly-Follows Delay",
        ),
        min_support=0.6,
        candidate_families=("declare", "structural", "temporal"),
        candidate_cache_dir=BENCHMARK_CACHE_ROOT / "temporal_synthetic_log",
        candidate_backend="declare4py",
        declare_backend_kwargs={"itemsets_support": 0.8, "silence_discovery_output": True, "n_jobs": 3},
        ground_truth_path=REPO_ROOT / "data" / "synthetic" / "temporal_patterns" / "ground_truth.csv",
        start_activities=("Request Received",),
        end_activities=("Case Closed",),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["all", *DATASET_SPECS.keys()],
        default="all",
        help="Dataset subset to benchmark.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "benchmark",
        help="Directory where benchmark outputs will be written.",
    )
    parser.add_argument(
        "--stability-resamples",
        type=int,
        default=None,
        help="Optional override for stability resamples (M7-M9). Use 0 for the fast path.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = list(DATASET_SPECS) if args.dataset == "all" else [args.dataset]

    all_metrics: list[pd.DataFrame] = []
    for dataset_name in selected:
        spec = DATASET_SPECS[dataset_name]
        if args.stability_resamples is not None:
            spec = replace(spec, stability_resamples=args.stability_resamples)
        metrics = run_scorer_benchmark(spec, output_root=args.output_dir)
        all_metrics.append(metrics)
        print(f"[OK] Benchmarked {dataset_name}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(all_metrics, ignore_index=True)
    summary_path = args.output_dir / "benchmark_summary.csv"
    if summary_path.exists() and args.dataset != "all":
        existing = pd.read_csv(summary_path)
        existing = existing[~existing["dataset"].isin(selected)]
        combined = pd.concat([existing, combined], ignore_index=True)
    combined = combined.sort_values(["dataset", "scorer"], kind="stable").reset_index(drop=True)
    combined.to_csv(summary_path, index=False)

    pivot_metrics = [
        metric
        for metric in [
            "m1_exclusivity",
            "m2_contrast_strength",
            "m3_macro_f1",
            "m3_balanced_accuracy",
            "m6_redundancy",
            "m7_top_k_stability",
            "m8_rank_stability",
            "m9_score_variance",
            "graph_density",
            "runtime_mine_candidates",
            "runtime_total",
            "m18_peak_memory_mb",
            "m10_precision_recovered_patterns",
            "m11_recall_recovered_patterns",
            "m12_mean_rank_planted_patterns",
        ]
        if metric in combined.columns
    ]
    pivot = combined.pivot_table(
        index="dataset",
        columns="scorer",
        values=pivot_metrics,
        aggfunc="first",
    )
    pivot.to_csv(args.output_dir / "benchmark_pivot.csv")

    print(f"[OK] Wrote {summary_path}")
    print(f"[OK] Wrote {args.output_dir / 'benchmark_pivot.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
