"""Evaluation helpers for ProVEx benchmarking."""

from provex.evaluation.benchmark import BenchmarkDatasetSpec, run_scorer_benchmark
from provex.evaluation.metrics import (
    compute_graph_metrics,
    compute_ground_truth_recovery,
    compute_selection_metrics,
    compute_stability_metrics,
    enrich_explanations_with_reference,
    parse_rule,
)

__all__ = [
    "BenchmarkDatasetSpec",
    "compute_graph_metrics",
    "compute_ground_truth_recovery",
    "compute_selection_metrics",
    "compute_stability_metrics",
    "enrich_explanations_with_reference",
    "parse_rule",
    "run_scorer_benchmark",
]
