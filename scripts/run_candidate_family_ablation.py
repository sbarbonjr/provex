#!/usr/bin/env python3
"""Run candidate-family ablations for the contrastive ProVEx pipeline."""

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
from provex.partitioning import partition_by_attribute, partition_by_exact_variant_with_cutoff, partition_by_trace_clustering


ABLATION_ROOT = REPO_ROOT / "data" / "processed" / "candidate_family_ablation"
CACHE_ROOT = REPO_ROOT / "data" / "processed" / "candidate_cache"

DATASET_SPECS = {
    "bpi_2017": BenchmarkDatasetSpec(
        name="bpi_2017",
        kind="event",
        source_path=REPO_ROOT / "data" / "interim" / "bpi_2017" / "bpi_2017_events.csv",
        top_k=3,
        process_details="BPI 2017 exact trace variants",
        trace_attribute_cols=("outcome", "LoanGoal", "ApplicationType", "RequestedAmount", "CreditScore", "Accepted"),
        partition_builder=lambda traces: partition_by_exact_variant_with_cutoff(
            traces,
            top_k=6,
            min_cases=250,
            other_label="Other Variants",
            include_other=False,
        ),
        templates=("Init", "End", "Response", "Precedence", "Chain Response", "Chain Precedence"),
        structural_templates=("Directly Follows", "Repeated Activity"),
        temporal_templates=("Long Case Duration", "Short Case Duration", "Long Directly-Follows Delay"),
        attribute_templates=("Attribute Equals", "High Attribute", "Low Attribute"),
        attribute_columns=("LoanGoal", "ApplicationType", "RequestedAmount", "CreditScore", "Accepted"),
        min_support=0.6,
        candidate_backend="declare4py",
        candidate_cache_dir=CACHE_ROOT / "bpi_2017_ablation",
        declare_backend_kwargs={"itemsets_support": 0.85, "silence_discovery_output": True, "n_jobs": 4},
    ),
    "sepsis": BenchmarkDatasetSpec(
        name="sepsis",
        kind="event",
        source_path=REPO_ROOT / "data" / "interim" / "sepsis" / "sepsis_events.csv",
        top_k=3,
        process_details="Sepsis outcome groups",
        trace_attribute_cols=(
            "outcome_group",
            "Age",
            "Diagnose",
            "org:group",
            "InfectionSuspected",
            "SIRSCriteria2OrMore",
        ),
        partition_builder=lambda traces: partition_by_attribute(traces, attribute="outcome_group"),
        templates=("Init", "End", "Existence", "Response", "Precedence", "Chain Response"),
        structural_templates=("Directly Follows", "Repeated Activity"),
        temporal_templates=("Long Case Duration", "Short Case Duration", "Long Directly-Follows Delay"),
        attribute_templates=("Attribute Equals", "High Attribute", "Low Attribute"),
        attribute_columns=("Age", "Diagnose", "org:group", "InfectionSuspected", "SIRSCriteria2OrMore"),
        min_support=0.6,
        candidate_backend="declare4py",
        candidate_cache_dir=CACHE_ROOT / "sepsis_ablation",
        declare_backend_kwargs={"itemsets_support": 0.8, "silence_discovery_output": True, "n_jobs": 3},
    ),
    "sepsis_clustered": BenchmarkDatasetSpec(
        name="sepsis_clustered",
        kind="event",
        source_path=REPO_ROOT / "data" / "interim" / "sepsis" / "sepsis_events.csv",
        top_k=3,
        process_details="Sepsis clustered groups",
        trace_attribute_cols=(
            "outcome_group",
            "Age",
            "Diagnose",
            "org:group",
            "InfectionSuspected",
            "SIRSCriteria2OrMore",
        ),
        partition_builder=lambda traces: partition_by_trace_clustering(traces, n_clusters=3),
        templates=("Init", "End", "Existence", "Response", "Precedence"),
        structural_templates=("Directly Follows", "Repeated Activity"),
        temporal_templates=("Long Case Duration", "Short Case Duration", "Long Directly-Follows Delay"),
        attribute_templates=("Attribute Equals", "High Attribute", "Low Attribute"),
        attribute_columns=("Age", "Diagnose", "org:group", "InfectionSuspected", "SIRSCriteria2OrMore"),
        min_support=0.6,
        candidate_backend="declare4py",
        candidate_cache_dir=CACHE_ROOT / "sepsis_clustered_ablation",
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
        top_k=3,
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
        candidate_backend="declare4py",
        candidate_cache_dir=CACHE_ROOT / "request_for_payment_ablation",
        declare_backend_kwargs={"itemsets_support": 0.85, "silence_discovery_output": True, "n_jobs": 4},
    ),
    "road_fines": BenchmarkDatasetSpec(
        name="road_fines",
        kind="event",
        source_path=REPO_ROOT / "data" / "interim" / "road_fines" / "road_fines_events.csv",
        top_k=3,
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
        temporal_templates=("Long Case Duration", "Short Case Duration", "Long Mean Inter-Event Time"),
        attribute_templates=("Attribute Equals", "High Attribute", "Low Attribute"),
        attribute_columns=("amount", "totalPaymentAmount", "points", "vehicleClass", "dismissal", "notificationType"),
        min_support=0.65,
        candidate_backend="declare4py",
        candidate_cache_dir=CACHE_ROOT / "road_fines_ablation",
        declare_backend_kwargs={"itemsets_support": 0.9, "silence_discovery_output": True, "n_jobs": 4},
    ),
    "temporal_synthetic_log": BenchmarkDatasetSpec(
        name="temporal_synthetic_log",
        kind="event",
        source_path=REPO_ROOT / "data" / "synthetic" / "temporal_patterns" / "temporal_synthetic_log.xes",
        top_k=3,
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
        candidate_backend="declare4py",
        candidate_cache_dir=CACHE_ROOT / "temporal_synthetic_log_ablation",
        declare_backend_kwargs={"itemsets_support": 0.8, "silence_discovery_output": True, "n_jobs": 3},
        ground_truth_path=REPO_ROOT / "data" / "synthetic" / "temporal_patterns" / "ground_truth.csv",
    ),
}

FAMILY_CONFIGS = {
    "declare_only": ("declare",),
    "structural_only": ("structural",),
    "temporal_only": ("temporal",),
    "attributes_only": ("attributes",),
    "declare_structural": ("declare", "structural"),
    "declare_temporal": ("declare", "temporal"),
    "declare_attributes": ("declare", "attributes"),
    "full": ("declare", "structural", "temporal", "attributes"),
}


def _supported_family_configs(base_spec: BenchmarkDatasetSpec) -> dict[str, tuple[str, ...]]:
    configs = dict(FAMILY_CONFIGS)

    if not base_spec.temporal_templates:
        configs.pop("temporal_only", None)
        configs.pop("declare_temporal", None)
        if "full" in configs:
            configs["full"] = tuple(family for family in configs["full"] if family != "temporal")

    if not base_spec.attribute_columns:
        configs.pop("attributes_only", None)
        configs.pop("declare_attributes", None)
        if "full" in configs:
            configs["full"] = tuple(family for family in configs["full"] if family != "attributes")

    return configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["all", *DATASET_SPECS.keys()],
        default="all",
        help="Dataset subset to run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ABLATION_ROOT,
        help="Directory where ablation outputs are written.",
    )
    parser.add_argument(
        "--family",
        choices=["all", *FAMILY_CONFIGS.keys()],
        default="all",
        help="Optional family subset to run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = list(DATASET_SPECS) if args.dataset == "all" else [args.dataset]

    all_rows: list[pd.DataFrame] = []
    for dataset_name in selected:
        base_spec = DATASET_SPECS[dataset_name]
        supported_families = _supported_family_configs(base_spec)
        if args.family == "all":
            selected_families = supported_families
        else:
            if args.family not in supported_families:
                print(f"[SKIP] {dataset_name} does not support family '{args.family}'")
                continue
            selected_families = {args.family: supported_families[args.family]}

        for family_name, families in selected_families.items():
            spec = replace(
                base_spec,
                name=f"{dataset_name}__{family_name}",
                candidate_families=families,
            )
            metrics = run_scorer_benchmark(
                spec,
                output_root=args.output_dir,
                scorers=("contrastive",),
            )
            metrics["base_dataset"] = dataset_name
            metrics["family_config"] = family_name
            all_rows.append(metrics)
            print(f"[OK] Ablation {dataset_name} / {family_name}")

        dataset_rows = [frame for frame in all_rows if frame["base_dataset"].iloc[0] == dataset_name]
        if dataset_rows:
            dataset_dir = args.output_dir / dataset_name
            dataset_dir.mkdir(parents=True, exist_ok=True)
            dataset_combined = pd.concat(dataset_rows, ignore_index=True)
            dataset_combined.to_csv(dataset_dir / "candidate_family_ablation_summary.csv", index=False)
            dataset_pivot = dataset_combined.pivot_table(
                index=["base_dataset", "family_config"],
                columns="scorer",
                values=[
                    "m1_exclusivity",
                    "m2_contrast_strength",
                    "m3_macro_f1",
                    "m3_balanced_accuracy",
                    "m6_redundancy",
                    "graph_density",
                    "runtime_mine_candidates",
                    "m10_precision_recovered_patterns",
                    "m11_recall_recovered_patterns",
                    "m12_mean_rank_planted_patterns",
                ],
                aggfunc="first",
            )
            dataset_pivot.to_csv(dataset_dir / "candidate_family_ablation_pivot.csv")
            print(f"[OK] Wrote {dataset_dir / 'candidate_family_ablation_summary.csv'}")
            print(f"[OK] Wrote {dataset_dir / 'candidate_family_ablation_pivot.csv'}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(all_rows, ignore_index=True)
    summary_path = args.output_dir / "candidate_family_ablation_summary.csv"
    if summary_path.exists() and args.dataset != "all":
        existing = pd.read_csv(summary_path)
        existing = existing[~existing["base_dataset"].isin(selected)]
        combined = pd.concat([existing, combined], ignore_index=True)
    combined = combined.sort_values(["base_dataset", "family_config"], kind="stable").reset_index(drop=True)
    combined.to_csv(summary_path, index=False)
    pivot = combined.pivot_table(
        index=["base_dataset", "family_config"],
        columns="scorer",
        values=[
            "m1_exclusivity",
            "m2_contrast_strength",
            "m3_macro_f1",
            "m3_balanced_accuracy",
            "m6_redundancy",
            "graph_density",
            "runtime_mine_candidates",
            "m10_precision_recovered_patterns",
            "m11_recall_recovered_patterns",
            "m12_mean_rank_planted_patterns",
        ],
        aggfunc="first",
    )
    pivot.to_csv(args.output_dir / "candidate_family_ablation_pivot.csv")
    print(f"[OK] Wrote {summary_path}")
    print(f"[OK] Wrote {args.output_dir / 'candidate_family_ablation_pivot.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
