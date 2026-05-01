"""Partitioning utilities for defining process groups."""

from provex.partitioning.base import Partition
from provex.partitioning.clustering import build_trace_feature_table, partition_by_trace_clustering
from provex.partitioning.cohorts import partition_by_attribute, partition_by_outcome
from provex.partitioning.extraction import (
    ExactVariantExtraction,
    extract_exact_variants_from_event_csv,
    extract_exact_variants_from_traces,
    extract_exact_variants_from_xes,
)
from provex.partitioning.predefined import partition_from_column
from provex.partitioning.variants import (
    partition_by_exact_variant,
    partition_by_exact_variant_with_cutoff,
)

__all__ = [
    "build_trace_feature_table",
    "ExactVariantExtraction",
    "Partition",
    "extract_exact_variants_from_event_csv",
    "extract_exact_variants_from_traces",
    "extract_exact_variants_from_xes",
    "partition_by_attribute",
    "partition_by_trace_clustering",
    "partition_by_exact_variant",
    "partition_by_exact_variant_with_cutoff",
    "partition_by_outcome",
    "partition_from_column",
]
