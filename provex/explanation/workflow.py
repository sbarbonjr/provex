"""Current end-to-end explanation workflow for the extracted ProVEx pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import networkx as nx
import pandas as pd

from provex.candidates import candidates_to_rule_occurrences, mine_candidates
from provex.data.logs import build_trace_table, load_xes_event_log
from provex.graph.builder import (
    build_graph_data_from_explanations,
    build_nx_from_graph_data,
    compute_activity_frequency_by_variant,
)
from provex.partitioning import Partition
from provex.reporting.summaries import summarize_explanations_markdown
from provex.reporting.tables import export_ranked_explanations_csv
from provex.scoring.contrastive import explain_variants_contrastively
from provex.scoring.association import (
    explain_variants_by_mutual_information,
    explain_variants_by_odds_ratio,
)
from provex.scoring.rules import score_and_explain_variants
from provex.visualization.matplotlib_graph import (
    plot_provex_swimlane,
    plot_vexg_swimlane,
    save_provex_figure,
    save_vexg_figure,
)
from provex.visualization.plotly_graph import (
    aggregate_activity_frequency,
    plot_compact_axes_provex,
    plot_compact_provex,
    plot_quantitative_provex,
)


@dataclass
class ProvexRunResult:
    """Container for the current extracted ProVEx pipeline outputs."""

    source_path: Path
    scorer: str
    top_k: int
    explanations: pd.DataFrame
    graph_data: dict
    graph: nx.DiGraph
    activity_frequency_by_variant: dict


def _normalize_ranked_explanations(explanations: pd.DataFrame) -> pd.DataFrame:
    """Map candidate-style rankings to the rule-style explanation schema."""

    normalized = explanations.copy()

    if "community_id" not in normalized.columns and "group_id" in normalized.columns:
        normalized["community_id"] = normalized["group_id"]

    if "rule" not in normalized.columns:
        if {"template", "activities"}.issubset(normalized.columns):
            normalized["rule"] = normalized.apply(
                lambda row: f"{row['template']} | {list(row['activities'])!r}",
                axis=1,
            )
        else:
            raise ValueError(
                "Unable to normalize explanations without either a `rule` column or "
                "`template` + `activities` columns."
            )

    if "count" not in normalized.columns:
        if "satisfied_cases" in normalized.columns:
            normalized["count"] = normalized["satisfied_cases"]
        elif "support" in normalized.columns and "total_cases" in normalized.columns:
            normalized["count"] = normalized["support"] * normalized["total_cases"]

    return normalized


def build_provex_run(
    input_path: str | Path,
    top_k: int = 5,
    scorer: str = "tfidf",
    constraints: list[str] | None = None,
) -> ProvexRunResult:
    """Build the current ProVEx explanation workflow outputs from a rules CSV."""

    source_path = Path(input_path)
    explanations = score_and_explain_variants(source_path, top_k=top_k, scorer=scorer)
    explanations = _normalize_ranked_explanations(explanations)
    graph_data = build_graph_data_from_explanations(explanations)
    graph = build_nx_from_graph_data(graph_data, list_constraints=constraints)
    activity_frequency_by_variant = compute_activity_frequency_by_variant(explanations)
    return ProvexRunResult(
        source_path=source_path,
        scorer=scorer,
        top_k=top_k,
        explanations=explanations,
        graph_data=graph_data,
        graph=graph,
        activity_frequency_by_variant=activity_frequency_by_variant,
    )


def build_provex_run_from_candidates(
    candidate_data: pd.DataFrame | str | Path,
    *,
    top_k: int = 5,
    scorer: str = "contrastive",
    constraints: list[str] | None = None,
    source_path: str | Path = "<candidates>",
) -> ProvexRunResult:
    """Build a ProVEx run from mined explanation candidates."""

    if scorer == "contrastive":
        ranked = explain_variants_contrastively(candidate_data, top_k=top_k)
    elif scorer == "contrastive_mean":
        ranked = explain_variants_contrastively(
            candidate_data,
            top_k=top_k,
            comparison_aggregation="mean",
        )
    elif scorer == "mutual_information":
        ranked = explain_variants_by_mutual_information(candidate_data, top_k=top_k)
    elif scorer == "odds_ratio":
        ranked = explain_variants_by_odds_ratio(candidate_data, top_k=top_k)
    elif scorer in {"tfidf", "frequency"}:
        rule_occurrences = candidates_to_rule_occurrences(candidate_data)
        ranked = score_and_explain_variants(rule_occurrences, top_k=top_k, scorer=scorer)
    else:
        raise ValueError(
            "Unknown scorer "
            f"'{scorer}'. Available scorers: ['contrastive', 'contrastive_mean', "
            "'frequency', 'mutual_information', 'odds_ratio', 'tfidf']"
        )

    explanations = _normalize_ranked_explanations(ranked)
    graph_data = build_graph_data_from_explanations(explanations)
    graph = build_nx_from_graph_data(graph_data, list_constraints=constraints)
    activity_frequency_by_variant = compute_activity_frequency_by_variant(explanations)
    return ProvexRunResult(
        source_path=Path(source_path),
        scorer=scorer,
        top_k=top_k,
        explanations=explanations,
        graph_data=graph_data,
        graph=graph,
        activity_frequency_by_variant=activity_frequency_by_variant,
    )


def build_provex_run_from_traces(
    traces: pd.DataFrame,
    partition: Partition,
    *,
    top_k: int = 5,
    scorer: str = "contrastive",
    constraints: list[str] | None = None,
    templates: list[str] | tuple[str, ...] | None = None,
    structural_templates: list[str] | tuple[str, ...] | None = None,
    temporal_templates: list[str] | tuple[str, ...] | None = None,
    attribute_templates: list[str] | tuple[str, ...] | None = None,
    attribute_columns: list[str] | tuple[str, ...] | None = None,
    min_support: float = 0.5,
    candidate_families: tuple[str, ...] | list[str] = ("declare",),
    candidate_backend: str = "internal",
    candidate_cache_dir: str | Path | None = None,
    candidate_cache_key: str | None = None,
    declare_backend_kwargs: dict[str, object] | None = None,
    source_path: str | Path = "<trace-table>",
) -> ProvexRunResult:
    """Mine explanation candidates from traces, then build a ranked ProVEx run."""

    candidates = mine_candidates(
        traces,
        partition,
        candidate_families=tuple(candidate_families),
        templates=templates,
        structural_templates=structural_templates,
        temporal_templates=temporal_templates,
        attribute_templates=attribute_templates,
        attribute_columns=attribute_columns,
        min_support=min_support,
        declare_backend=candidate_backend,
        declare_kwargs=declare_backend_kwargs,
        cache_dir=candidate_cache_dir,
        cache_key=candidate_cache_key,
    )
    return build_provex_run_from_candidates(
        candidates,
        top_k=top_k,
        scorer=scorer,
        constraints=constraints,
        source_path=source_path,
    )


def build_provex_run_from_xes(
    xes_path: str | Path,
    partition_builder: Callable[[pd.DataFrame], Partition],
    *,
    top_k: int = 5,
    scorer: str = "contrastive",
    constraints: list[str] | None = None,
    templates: list[str] | tuple[str, ...] | None = None,
    structural_templates: list[str] | tuple[str, ...] | None = None,
    temporal_templates: list[str] | tuple[str, ...] | None = None,
    attribute_templates: list[str] | tuple[str, ...] | None = None,
    attribute_columns: list[str] | tuple[str, ...] | None = None,
    min_support: float = 0.5,
    candidate_families: tuple[str, ...] | list[str] = ("declare",),
    candidate_backend: str = "internal",
    candidate_cache_dir: str | Path | None = None,
    candidate_cache_key: str | None = None,
    declare_backend_kwargs: dict[str, object] | None = None,
    case_id_col: str | None = None,
    activity_col: str | None = None,
    timestamp_col: str | None = None,
    trace_attribute_cols: list[str] | None = None,
) -> ProvexRunResult:
    """Load an XES log, build traces and a partition, then run ProVEx."""

    events = load_xes_event_log(xes_path)
    traces = build_trace_table(
        events,
        case_id_col=case_id_col,
        activity_col=activity_col,
        timestamp_col=timestamp_col,
        trace_attribute_cols=trace_attribute_cols,
    )
    partition = partition_builder(traces)
    return build_provex_run_from_traces(
        traces,
        partition,
        top_k=top_k,
        scorer=scorer,
        constraints=constraints,
        templates=templates,
        structural_templates=structural_templates,
        temporal_templates=temporal_templates,
        attribute_templates=attribute_templates,
        attribute_columns=attribute_columns,
        min_support=min_support,
        candidate_families=candidate_families,
        candidate_backend=candidate_backend,
        candidate_cache_dir=candidate_cache_dir,
        candidate_cache_key=candidate_cache_key,
        declare_backend_kwargs=declare_backend_kwargs,
        source_path=xes_path,
    )


def summarize_graph(graph: nx.DiGraph) -> dict[str, int]:
    """Return a compact graph summary for reporting and CLI output."""

    activity_count = sum(
        1 for _, attrs in graph.nodes(data=True) if attrs.get("node_type") == "activity"
    )
    constraint_count = sum(
        1 for _, attrs in graph.nodes(data=True) if attrs.get("node_type") == "constraint"
    )
    return {
        "activities": activity_count,
        "constraints": constraint_count,
        "edges": graph.number_of_edges(),
    }


def build_plot_title(
    run: ProvexRunResult,
    title: str = "ProVEx",
    process_details: str | None = None,
) -> str:
    """Build a plot title with a compact subtitle for the current run."""

    variant_count = int(run.explanations["community_id"].nunique())

    if process_details is None:
        process_details = run.source_path.stem.replace("_", " ")

    subtitle = f"{variant_count} variants | {process_details}"
    return f"{title}<br><sup>{subtitle}</sup>"


def write_provex_artifacts(
    run: ProvexRunResult,
    output_dir: str | Path,
    title: str = "ProVEx",
    include_plot: bool = True,
    plot_view: str = "quantitative",
    process_details: str | None = None,
    start_activities: list[str] | set[str] | None = None,
    end_activities: list[str] | set[str] | None = None,
) -> dict[str, Path]:
    """Write the currently supported report artifacts for a ProVEx run."""

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    csv_path = export_ranked_explanations_csv(
        run.explanations,
        output_root / "ranked_explanations.csv",
    )

    markdown = summarize_explanations_markdown(
        run.explanations,
        scorer=run.scorer,
        top_k=run.top_k,
        source_path=run.source_path,
    )
    md_path = output_root / "summary.md"
    md_path.write_text(markdown, encoding="utf-8")

    outputs = {
        "csv": csv_path,
        "markdown": md_path,
    }

    if include_plot:
        full_title = build_plot_title(run, title=title, process_details=process_details)
        if plot_view == "quantitative":
            figure = plot_quantitative_provex(
                run.graph,
                activity_freq=run.activity_frequency_by_variant,
                title=full_title,
                start_activities=start_activities,
                end_activities=end_activities,
            )
        elif plot_view == "compact":
            figure = plot_compact_provex(
                run.graph,
                activity_freq=run.activity_frequency_by_variant,
                title=full_title,
                start_activities=start_activities,
                end_activities=end_activities,
            )
        elif plot_view == "compact-axes":
            figure = plot_compact_axes_provex(
                run.graph,
                activity_freq=run.activity_frequency_by_variant,
                title=full_title,
                start_activities=start_activities,
                end_activities=end_activities,
            )
        elif plot_view == "figure":
            variant_count = int(run.explanations["community_id"].nunique())
            event_log_name = (
                process_details
                if process_details
                else run.source_path.stem.replace("_", " ").title()
            )
            plain_title = f"{title} - {variant_count} variants ({event_log_name})"
            mpl_fig = plot_vexg_swimlane(
                run.graph,
                activity_freq=run.activity_frequency_by_variant,
                start_activities=start_activities,
                end_activities=end_activities,
                title=plain_title,
            )
            svg_path = output_root / "vexg.svg"
            save_vexg_figure(mpl_fig, svg_path, fmt="svg")
            png_path = output_root / "vexg.png"
            save_vexg_figure(mpl_fig, png_path, dpi=150, fmt="png")
            svg_path = output_root / "provex.svg"
            save_provex_figure(mpl_fig, svg_path, fmt="svg")
            png_path = output_root / "provex.png"
            save_provex_figure(mpl_fig, png_path, dpi=150, fmt="png")
            outputs["svg"] = output_root / "vexg.svg"
            outputs["png"] = output_root / "vexg.png"
            outputs["svg_legacy"] = output_root / "provex.svg"
            outputs["png_legacy"] = output_root / "provex.png"
            return outputs
        else:
            raise ValueError(
                "Unknown plot view "
                f"'{plot_view}'. Available views: ['compact', 'compact-axes', 'figure', 'quantitative']"
            )
        html_path = output_root / "vexg.html"
        figure.write_html(html_path)
        outputs["html"] = html_path
        legacy_html_path = output_root / "provex.html"
        figure.write_html(legacy_html_path)
        outputs["html_legacy"] = legacy_html_path

    return outputs


def write_vexg_artifacts(*args, **kwargs) -> dict[str, Path]:
    """Compatibility alias for the intended VExG public API."""

    return write_provex_artifacts(*args, **kwargs)
