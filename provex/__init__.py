"""ProVEx core package."""

from provex.candidates import (
    build_candidate_cache_key,
    candidates_to_rule_occurrences,
    mine_attribute_candidates,
    mine_candidates,
    mine_declare_candidates,
    mine_structural_candidates,
    mine_temporal_candidates,
)
from provex.data.logs import build_trace_table, load_xes_event_log
from provex.data.rules import load_rule_occurrences, read_constraints_csv
from provex.evaluation import BenchmarkDatasetSpec, run_scorer_benchmark
from provex.explanation.workflow import (
    ProvexRunResult,
    build_plot_title,
    build_provex_run,
    build_provex_run_from_candidates,
    build_provex_run_from_traces,
    build_provex_run_from_xes,
    summarize_graph,
    write_provex_artifacts,
    write_vexg_artifacts,
)
from provex.graph.builder import (
    build_graph_data_from_explanations,
    build_nx_from_graph_data,
    compute_activity_frequency_by_variant,
)
from provex.partitioning import (
    build_trace_feature_table,
    ExactVariantExtraction,
    Partition,
    extract_exact_variants_from_event_csv,
    extract_exact_variants_from_traces,
    extract_exact_variants_from_xes,
    partition_by_attribute,
    partition_by_trace_clustering,
    partition_by_exact_variant,
    partition_by_exact_variant_with_cutoff,
    partition_by_outcome,
    partition_from_column,
)
from provex.reporting.summaries import summarize_explanations_markdown
from provex.reporting.tables import export_ranked_explanations_csv, format_ranked_explanations_table
from provex.scoring.rules import explain_variants_by_rules, score_and_explain_variants
from provex.scoring.contrastive import (
    explain_variants_contrastively,
    score_candidates_contrastively,
    score_contrastively,
    score_rules_contrastively,
)
from provex.visualization.plotly_graph import (
    aggregate_activity_frequency,
    compute_quantitative_layout,
    plot_compact_axes_provex,
    plot_compact_provex,
    plot_quantitative_provex,
)
from provex.visualization.matplotlib_graph import (
    plot_provex_swimlane,
    plot_vexg_swimlane,
    save_provex_figure,
    save_vexg_figure,
)

__all__ = [
    "aggregate_activity_frequency",
    "BenchmarkDatasetSpec",
    "build_candidate_cache_key",
    "build_graph_data_from_explanations",
    "build_plot_title",
    "build_trace_table",
    "build_trace_feature_table",
    "build_provex_run",
    "build_provex_run_from_candidates",
    "build_provex_run_from_traces",
    "build_provex_run_from_xes",
    "candidates_to_rule_occurrences",
    "build_nx_from_graph_data",
    "compute_quantitative_layout",
    "compute_activity_frequency_by_variant",
    "explain_variants_contrastively",
    "explain_variants_by_rules",
    "extract_exact_variants_from_event_csv",
    "extract_exact_variants_from_traces",
    "extract_exact_variants_from_xes",
    "ExactVariantExtraction",
    "export_ranked_explanations_csv",
    "format_ranked_explanations_table",
    "load_rule_occurrences",
    "load_xes_event_log",
    "mine_attribute_candidates",
    "mine_candidates",
    "mine_declare_candidates",
    "mine_structural_candidates",
    "mine_temporal_candidates",
    "Partition",
    "partition_by_attribute",
    "partition_by_trace_clustering",
    "partition_by_exact_variant",
    "partition_by_exact_variant_with_cutoff",
    "partition_by_outcome",
    "partition_from_column",
    "plot_compact_axes_provex",
    "plot_compact_provex",
    "plot_quantitative_provex",
    "plot_provex_swimlane",
    "plot_vexg_swimlane",
    "read_constraints_csv",
    "run_scorer_benchmark",
    "save_provex_figure",
    "save_vexg_figure",
    "score_candidates_contrastively",
    "score_contrastively",
    "score_and_explain_variants",
    "score_rules_contrastively",
    "summarize_graph",
    "summarize_explanations_markdown",
    "ProvexRunResult",
    "write_provex_artifacts",
    "write_vexg_artifacts",
]
