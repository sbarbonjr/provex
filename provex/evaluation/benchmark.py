"""Benchmark orchestration for scorer comparisons."""

from __future__ import annotations

from dataclasses import dataclass
import time
import tracemalloc
from pathlib import Path
from typing import Callable

import pandas as pd

from provex.candidates import build_candidate_cache_key, candidates_to_rule_occurrences, mine_candidates
from provex.data.logs import build_trace_table, load_xes_event_log
from provex.data.rules import load_rule_occurrences
from provex.evaluation.metrics import (
    compute_ground_truth_recovery,
    compute_selection_metrics,
    compute_stability_metrics,
    compute_trace_level_metrics,
    enrich_explanations_with_reference,
)
from provex.explanation.workflow import (
    ProvexRunResult,
    build_provex_run,
    build_provex_run_from_candidates,
    build_provex_run_from_traces,
    write_provex_artifacts,
)
from provex.partitioning import Partition
from provex.reporting.tables import export_ranked_explanations_csv
from provex.scoring.base import rank_scored_rules
from provex.scoring.association import (
    score_by_mutual_information,
    score_by_odds_ratio,
)
from provex.scoring.contrastive import score_candidates_contrastively, score_rules_contrastively
from provex.scoring.frequency import score_by_frequency
from provex.scoring.tfidf import score_by_tfidf


SCORERS = ("frequency", "tfidf", "contrastive", "mutual_information", "odds_ratio")

SCORE_COLUMNS = {
    "frequency": "frequency_score",
    "tfidf": "tfidf_score",
    "contrastive": "contrastive_score",
    "contrastive_mean": "contrastive_score",
    "mutual_information": "mutual_information_score",
    "odds_ratio": "odds_ratio_score",
}


@dataclass(frozen=True)
class BenchmarkDatasetSpec:
    name: str
    kind: str
    source_path: Path
    top_k: int = 3
    process_details: str | None = None
    plot_view: str = "compact-axes"
    trace_attribute_cols: tuple[str, ...] = ()
    partition_builder: Callable[[pd.DataFrame], Partition] | None = None
    templates: tuple[str, ...] = ()
    structural_templates: tuple[str, ...] = ()
    temporal_templates: tuple[str, ...] = ()
    attribute_templates: tuple[str, ...] = ()
    attribute_columns: tuple[str, ...] = ()
    min_support: float = 0.5
    candidate_families: tuple[str, ...] = ("declare",)
    candidate_backend: str = "internal"
    candidate_cache_dir: Path | None = None
    declare_backend_kwargs: dict[str, object] | None = None
    stability_resamples: int = 0
    ground_truth_path: Path | None = None
    start_activities: tuple[str, ...] = ()
    end_activities: tuple[str, ...] = ()


@dataclass
class BenchmarkContext:
    spec: BenchmarkDatasetSpec
    rule_occurrences: pd.DataFrame
    reference_frame: pd.DataFrame
    traces: pd.DataFrame | None = None
    partition: Partition | None = None
    candidates: pd.DataFrame | None = None
    runtime_seconds: dict[str, float] | None = None
    memory_megabytes: dict[str, float] | None = None


def _normalize_scored_reference(scored: pd.DataFrame, *, group_label_map: pd.DataFrame | None = None) -> pd.DataFrame:
    reference = scored.copy()
    if "community_id" not in reference.columns and "group_id" in reference.columns:
        reference["community_id"] = reference["group_id"].astype(int)
    if "rule" not in reference.columns and {"template", "activities"}.issubset(reference.columns):
        reference["rule"] = reference.apply(
            lambda row: f"{row['template']} | {list(row['activities'])!r}",
            axis=1,
        )
    if group_label_map is not None and "group_label" not in reference.columns:
        reference = reference.merge(group_label_map, on="community_id", how="left")
    return reference


def _contrastive_aggregation_for_scorer(scorer: str) -> str | None:
    if scorer == "contrastive":
        return "max"
    if scorer == "contrastive_mean":
        return "mean"
    return None


def _measure_stage(func: Callable[[], object]) -> tuple[object, float, float]:
    """Measure wall time and peak traced memory for a benchmark stage."""

    tracemalloc.start()
    start = time.perf_counter()
    result = func()
    elapsed = time.perf_counter() - start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak_bytes / (1024 * 1024)


def _resample_partitioned_traces(
    traces: pd.DataFrame,
    partition: Partition,
    *,
    random_state: int,
) -> tuple[pd.DataFrame, Partition]:
    """Bootstrap traces within each partition group for stability evaluation."""

    merged = partition.to_frame().merge(traces, on="case_id", how="inner")
    sampled_groups: list[pd.DataFrame] = []
    sampled_assignments: list[pd.DataFrame] = []

    for _, group_frame in merged.groupby(["group_id", "group_label"], sort=True, dropna=False):
        sampled = group_frame.sample(
            n=len(group_frame),
            replace=True,
            random_state=random_state,
        ).reset_index(drop=True)
        sampled["case_id"] = [
            f"{case_id}__rs{random_state}_{index}"
            for index, case_id in enumerate(sampled["case_id"])
        ]
        sampled_groups.append(sampled.drop(columns=["group_id", "group_label"]))
        sampled_assignments.append(sampled[["case_id", "group_id", "group_label"]])

    sampled_traces = pd.concat(sampled_groups, ignore_index=True)
    sampled_partition = Partition(
        assignments=pd.concat(sampled_assignments, ignore_index=True),
        strategy=partition.strategy,
        parameters={**partition.parameters, "resampled": True, "random_state": random_state},
        metadata=partition.metadata,
    )
    return sampled_traces, sampled_partition


def build_benchmark_context(spec: BenchmarkDatasetSpec) -> BenchmarkContext:
    if spec.kind == "rules":
        rule_occurrences = load_rule_occurrences(spec.source_path)
        reference = _normalize_scored_reference(score_rules_contrastively(rule_occurrences))
        return BenchmarkContext(
            spec=spec,
            rule_occurrences=rule_occurrences,
            reference_frame=reference,
        )

    if spec.kind != "event":
        raise ValueError(f"Unknown dataset kind '{spec.kind}'.")
    if spec.partition_builder is None:
        raise ValueError(f"Event dataset '{spec.name}' requires a partition builder.")

    runtime_seconds: dict[str, float] = {}
    memory_megabytes: dict[str, float] = {}

    if spec.source_path.suffix.lower() == ".csv":
        events, runtime_seconds["load_events"], memory_megabytes["load_events"] = _measure_stage(
            lambda: pd.read_csv(spec.source_path)
        )
    else:
        events, runtime_seconds["load_events"], memory_megabytes["load_events"] = _measure_stage(
            lambda: load_xes_event_log(spec.source_path)
        )

    traces, runtime_seconds["build_trace_table"], memory_megabytes["build_trace_table"] = _measure_stage(
        lambda: build_trace_table(
            events,
            trace_attribute_cols=list(spec.trace_attribute_cols) or None,
        )
    )

    partition, runtime_seconds["partition"], memory_megabytes["partition"] = _measure_stage(
        lambda: spec.partition_builder(traces)
    )

    candidate_cache_key = build_candidate_cache_key(
        traces,
        partition,
        activities_col="activities",
        case_id_col="case_id",
        candidate_families=spec.candidate_families,
        templates=spec.templates or None,
        structural_templates=spec.structural_templates or None,
        temporal_templates=spec.temporal_templates or None,
        attribute_templates=spec.attribute_templates or None,
        attribute_columns=spec.attribute_columns or None,
        min_support=spec.min_support,
        declare_backend=spec.candidate_backend,
        declare_kwargs=spec.declare_backend_kwargs,
    )
    candidates, runtime_seconds["mine_candidates"], memory_megabytes["mine_candidates"] = _measure_stage(
        lambda: mine_candidates(
            traces,
            partition,
            candidate_families=spec.candidate_families,
            templates=list(spec.templates) or None,
            structural_templates=list(spec.structural_templates) or None,
            temporal_templates=list(spec.temporal_templates) or None,
            attribute_templates=list(spec.attribute_templates) or None,
            attribute_columns=list(spec.attribute_columns) or None,
            min_support=spec.min_support,
            declare_backend=spec.candidate_backend,
            declare_kwargs=spec.declare_backend_kwargs,
            cache_dir=spec.candidate_cache_dir,
            cache_key=candidate_cache_key,
        )
    )
    rule_occurrences = candidates_to_rule_occurrences(candidates)
    group_label_map = (
        candidates[["group_id", "group_label"]]
        .drop_duplicates()
        .rename(columns={"group_id": "community_id"})
    )
    reference = _normalize_scored_reference(
        score_candidates_contrastively(candidates),
        group_label_map=group_label_map,
    )
    return BenchmarkContext(
        spec=spec,
        rule_occurrences=rule_occurrences,
        reference_frame=reference,
        traces=traces,
        partition=partition,
        candidates=candidates,
        runtime_seconds=runtime_seconds,
        memory_megabytes=memory_megabytes,
    )


def _reference_frame_for_scorer(context: BenchmarkContext, scorer: str) -> pd.DataFrame:
    aggregation = _contrastive_aggregation_for_scorer(scorer)
    if aggregation is None:
        return context.reference_frame

    if context.spec.kind == "event":
        return _normalize_scored_reference(
            score_candidates_contrastively(
                context.candidates,
                comparison_aggregation=aggregation,
            ),
            group_label_map=context.reference_frame[["community_id", "group_label"]].drop_duplicates(),
        )
    return _normalize_scored_reference(
        score_rules_contrastively(
            context.rule_occurrences,
            comparison_aggregation=aggregation,
        )
    )


def _full_scored_for_scorer(context: BenchmarkContext, scorer: str) -> pd.DataFrame:
    aggregation = _contrastive_aggregation_for_scorer(scorer)
    if aggregation is not None:
        return _reference_frame_for_scorer(context, scorer)
    if scorer == "tfidf":
        scored = score_by_tfidf(context.rule_occurrences)
    elif scorer == "frequency":
        scored = score_by_frequency(context.rule_occurrences)
    elif scorer == "mutual_information":
        source = context.candidates if context.spec.kind == "event" else context.rule_occurrences
        scored = score_by_mutual_information(source)
    elif scorer == "odds_ratio":
        source = context.candidates if context.spec.kind == "event" else context.rule_occurrences
        scored = score_by_odds_ratio(source)
    else:
        raise ValueError(f"Unknown scorer '{scorer}'.")

    if "community_id" not in scored.columns and "group_id" in scored.columns:
        scored["community_id"] = scored["group_id"].astype(int)
    if "rule" not in scored.columns and {"template", "activities"}.issubset(scored.columns):
        scored["rule"] = scored.apply(
            lambda row: f"{row['template']} | {list(row['activities'])!r}",
            axis=1,
        )
    if "count" not in scored.columns and "satisfied_cases" in scored.columns:
        scored["count"] = scored["satisfied_cases"].astype(float)
    if "group_label" not in scored.columns and "group_label" in context.reference_frame.columns:
        scored = scored.merge(
            context.reference_frame[["community_id", "group_label"]].drop_duplicates(),
            on="community_id",
            how="left",
        )
    return scored


def _build_run_for_scorer(context: BenchmarkContext, scorer: str) -> ProvexRunResult:
    spec = context.spec
    if spec.kind == "rules":
        return build_provex_run(spec.source_path, top_k=spec.top_k, scorer=scorer)
    return build_provex_run_from_candidates(
        context.candidates,
        top_k=spec.top_k,
        scorer=scorer,
        source_path=spec.source_path,
    )


def run_scorer_benchmark(
    spec: BenchmarkDatasetSpec,
    *,
    output_root: str | Path,
    scorers: tuple[str, ...] = SCORERS,
) -> pd.DataFrame:
    """Run scorer comparisons for one dataset and write artifacts."""

    context = build_benchmark_context(spec)
    dataset_root = Path(output_root) / spec.name
    dataset_root.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict[str, object]] = []
    for scorer in scorers:
        run = _build_run_for_scorer(context, scorer)
        reference_frame = _reference_frame_for_scorer(context, scorer)
        full_scored = _full_scored_for_scorer(context, scorer)
        full_scored = rank_scored_rules(
            full_scored,
            SCORE_COLUMNS[scorer],
            top_k=len(full_scored),
        )
        enriched = enrich_explanations_with_reference(run.explanations, reference_frame)

        scorer_dir = dataset_root / scorer
        outputs = write_provex_artifacts(
            ProvexRunResult(
                source_path=run.source_path,
                scorer=scorer,
                top_k=run.top_k,
                explanations=enriched,
                graph_data=run.graph_data,
                graph=run.graph,
                activity_frequency_by_variant=run.activity_frequency_by_variant,
            ),
            scorer_dir,
            title="ProVEx",
            include_plot=False,
            plot_view=spec.plot_view,
            process_details=spec.process_details,
            start_activities=list(spec.start_activities) or None,
            end_activities=list(spec.end_activities) or None,
        )

        metrics = {
            "dataset": spec.name,
            "scorer": scorer,
            "source": str(spec.source_path),
            "csv_path": str(outputs["csv"]),
            "summary_path": str(outputs["markdown"]),
        }
        if context.runtime_seconds:
            metrics.update({f"runtime_{key}": value for key, value in context.runtime_seconds.items()})
            metrics["runtime_total"] = float(sum(context.runtime_seconds.values()))
        if context.memory_megabytes:
            metrics.update({f"memory_mb_{key}": value for key, value in context.memory_megabytes.items()})
            metrics["m18_peak_memory_mb"] = float(max(context.memory_megabytes.values()))
        metrics.update(compute_selection_metrics(enriched, run.graph))
        metrics.update(
            compute_trace_level_metrics(
                enriched,
                context.traces,
                context.partition.to_frame() if context.partition is not None else None,
            )
        )
        metrics.update(
            compute_ground_truth_recovery(
                enriched,
                full_scored,
                spec.ground_truth_path,
            )
        )
        if spec.stability_resamples > 1 and context.traces is not None and context.partition is not None:
            selected_runs = [enriched[["community_id", "rule"]].copy()]
            scored_runs = [full_scored.copy()]
            score_column = SCORE_COLUMNS[scorer]
            for resample_index in range(spec.stability_resamples):
                sampled_traces, sampled_partition = _resample_partitioned_traces(
                    context.traces,
                    context.partition,
                    random_state=42 + resample_index,
                )
                sampled_candidates = mine_candidates(
                    sampled_traces,
                    sampled_partition,
                    candidate_families=spec.candidate_families,
                    templates=list(spec.templates) or None,
                    structural_templates=list(spec.structural_templates) or None,
                    temporal_templates=list(spec.temporal_templates) or None,
                    attribute_templates=list(spec.attribute_templates) or None,
                    attribute_columns=list(spec.attribute_columns) or None,
                    min_support=spec.min_support,
                    declare_backend=spec.candidate_backend,
                    declare_kwargs=spec.declare_backend_kwargs,
                    cache_dir=None,
                )
                sampled_run = build_provex_run_from_candidates(
                    sampled_candidates,
                    top_k=spec.top_k,
                    scorer=scorer,
                    source_path=spec.source_path,
                )
                sampled_rule_occurrences = candidates_to_rule_occurrences(sampled_candidates)
                sampled_context = BenchmarkContext(
                    spec=spec,
                    rule_occurrences=sampled_rule_occurrences,
                    reference_frame=_normalize_scored_reference(
                        score_candidates_contrastively(sampled_candidates),
                        group_label_map=(
                            sampled_candidates[["group_id", "group_label"]]
                            .drop_duplicates()
                            .rename(columns={"group_id": "community_id"})
                        ),
                    ),
                    traces=sampled_traces,
                    partition=sampled_partition,
                    candidates=sampled_candidates,
                )
                sampled_full_scored = _full_scored_for_scorer(sampled_context, scorer)
                sampled_full_scored = rank_scored_rules(
                    sampled_full_scored,
                    SCORE_COLUMNS[scorer],
                    top_k=len(sampled_full_scored),
                )
                selected_runs.append(sampled_run.explanations[["community_id", "rule"]].copy())
                scored_runs.append(sampled_full_scored)
            metrics.update(
                compute_stability_metrics(
                    selected_runs,
                    scored_runs,
                    score_column=score_column,
                    top_k=spec.top_k,
                )
            )
        else:
            metrics.update(
                {
                    "m7_top_k_stability": float("nan"),
                    "m8_rank_stability": float("nan"),
                    "m9_score_variance": float("nan"),
                }
            )
        metric_rows.append(metrics)

    metrics_df = pd.DataFrame(metric_rows)
    export_ranked_explanations_csv(
        metrics_df,
        dataset_root / "scorer_comparison.csv",
        columns=list(metrics_df.columns),
    )
    return metrics_df
