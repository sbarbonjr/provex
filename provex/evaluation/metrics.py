"""Evaluation metrics for ProVEx benchmark runs."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold


def parse_rule(rule: str) -> tuple[str, tuple[str, ...]]:
    """Parse a `Template | ['A', 'B']` rule string into structured fields."""

    template, _, activities_text = rule.partition("|")
    template = template.strip()
    activities_text = activities_text.strip()

    if not activities_text:
        return template, ()

    try:
        activities = ast.literal_eval(activities_text)
    except (SyntaxError, ValueError):
        activities = re.findall(r"'([^']+)'", activities_text)

    if isinstance(activities, str):
        activities = [activities]

    return template, tuple(activities)


def enrich_explanations_with_reference(
    explanations: pd.DataFrame,
    reference_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Attach support/exclusivity breakdown columns to selected explanations."""

    if explanations.empty:
        return explanations.copy()

    enriched = explanations.copy()
    reference = reference_frame.copy()

    join_keys = ["community_id", "rule"]
    available_reference_columns = [
        column
        for column in [
            "community_id",
            "rule",
            "group_label",
            "comparison_aggregation",
            "support",
            "comparison_support",
            "support_gap",
            "exclusivity",
            "lift",
            "contrastive_score",
        ]
        if column in reference.columns
    ]
    reference = reference[available_reference_columns].drop_duplicates(join_keys)
    return enriched.merge(reference, on=join_keys, how="left", suffixes=("", "_reference"))


def compute_graph_metrics(graph: nx.DiGraph) -> dict[str, float]:
    """Compute graph-size metrics used in the benchmark output."""

    node_count = float(graph.number_of_nodes())
    edge_count = float(graph.number_of_edges())
    density = edge_count / node_count if node_count else 0.0

    activity_count = sum(
        1 for _, attrs in graph.nodes(data=True) if attrs.get("node_type") == "activity"
    )
    constraint_count = sum(
        1 for _, attrs in graph.nodes(data=True) if attrs.get("node_type") == "constraint"
    )

    return {
        "graph_nodes": node_count,
        "graph_edges": edge_count,
        "graph_density": density,
        "graph_activities": float(activity_count),
        "graph_constraints": float(constraint_count),
    }


def compute_selection_metrics(
    explanations: pd.DataFrame,
    graph: nx.DiGraph,
) -> dict[str, float]:
    """Compute scorer-comparison metrics for a selected explanation set."""

    exclusivity = explanations["exclusivity"].dropna() if "exclusivity" in explanations.columns else pd.Series(dtype=float)
    support_gap = explanations["support_gap"].dropna() if "support_gap" in explanations.columns else pd.Series(dtype=float)

    metrics = {
        "num_groups": float(explanations["community_id"].nunique()) if not explanations.empty else 0.0,
        "num_ranked_explanations": float(len(explanations)),
        "m1_exclusivity": float(exclusivity.mean()) if not exclusivity.empty else float("nan"),
        "m2_contrast_strength": float(support_gap.abs().mean()) if not support_gap.empty else float("nan"),
        "m4_top_k_compactness": float(len(explanations)),
        "m6_redundancy": float("nan"),
    }
    metrics.update(compute_graph_metrics(graph))
    return metrics


def _evaluate_rule_on_trace(template: str, activities: tuple[str, ...], trace: tuple[str, ...]) -> int:
    if template == "Existence":
        return int(activities[0] in trace)
    if template == "Absence":
        return int(activities[0] not in trace)
    if template == "Init":
        return int(bool(trace) and trace[0] == activities[0])
    if template == "End":
        return int(bool(trace) and trace[-1] == activities[0])
    if template == "Responded Existence":
        return int(activities[0] not in trace or activities[1] in trace)
    if template == "Response":
        target_positions = [index for index, activity in enumerate(trace) if activity == activities[1]]
        if not target_positions:
            return int(activities[0] not in trace)
        for index, activity in enumerate(trace):
            if activity == activities[0] and not any(target_index > index for target_index in target_positions):
                return 0
        return 1
    if template == "Precedence":
        source_positions = [index for index, activity in enumerate(trace) if activity == activities[0]]
        if not source_positions:
            return int(activities[1] not in trace)
        for index, activity in enumerate(trace):
            if activity == activities[1] and not any(source_index < index for source_index in source_positions):
                return 0
        return 1
    if template == "Chain Response":
        for index, activity in enumerate(trace):
            if activity == activities[0]:
                if index + 1 >= len(trace) or trace[index + 1] != activities[1]:
                    return 0
        return 1
    if template == "Chain Precedence":
        for index, activity in enumerate(trace):
            if activity == activities[1]:
                if index == 0 or trace[index - 1] != activities[0]:
                    return 0
        return 1
    if template == "Directly Follows":
        return int(any(trace[index] == activities[0] and trace[index + 1] == activities[1] for index in range(len(trace) - 1)))
    if template == "Eventually Follows":
        for index, activity in enumerate(trace[:-1]):
            if activity == activities[0] and activities[1] in trace[index + 1 :]:
                return 1
        return 0
    if template == "Repeated Activity":
        return int(sum(1 for activity in trace if activity == activities[0]) >= 2)
    return 0


def _temporal_thresholds(traces: pd.DataFrame) -> dict[str, object]:
    """Recreate the global thresholds used by temporal candidate mining."""

    thresholds: dict[str, object] = {}
    for column, prefix in (
        ("case_duration_seconds", "duration"),
        ("mean_inter_event_seconds", "mean_gap"),
    ):
        if column not in traces.columns:
            continue
        values = pd.to_numeric(traces[column], errors="coerce").dropna()
        if not values.empty:
            thresholds[f"{prefix}_low"] = float(values.quantile(0.25))
            thresholds[f"{prefix}_high"] = float(values.quantile(0.75))

    pair_observations: dict[tuple[str, str], list[float]] = {}
    if "event_timestamps" in traces.columns:
        for row in traces[["activities", "event_timestamps"]].itertuples(index=False):
            trace = tuple(row.activities)
            timestamps = tuple(row.event_timestamps)
            if len(trace) < 2 or len(trace) != len(timestamps):
                continue
            per_trace: dict[tuple[str, str], list[float]] = {}
            for index in range(len(trace) - 1):
                left_time, right_time = timestamps[index], timestamps[index + 1]
                if pd.isna(left_time) or pd.isna(right_time):
                    continue
                if hasattr(right_time, "to_pydatetime") or hasattr(left_time, "to_pydatetime"):
                    delay = float((right_time - left_time).total_seconds())
                else:
                    delay = float(right_time - left_time)
                per_trace.setdefault((trace[index], trace[index + 1]), []).append(delay)
            for pair, delays in per_trace.items():
                pair_observations.setdefault(pair, []).append(float(np.mean(delays)))

    pair_thresholds: dict[tuple[str, str], tuple[float, float]] = {}
    for pair, observations in pair_observations.items():
        if len(observations) < 5:
            continue
        values = pd.Series(observations, dtype=float)
        low, high = float(values.quantile(0.25)), float(values.quantile(0.75))
        if low != high:
            pair_thresholds[pair] = (low, high)
    thresholds["pair_thresholds"] = pair_thresholds
    return thresholds


def _evaluate_temporal_rule_on_trace(
    template: str,
    activities: tuple[str, ...],
    trace_row: object,
    thresholds: dict[str, object],
) -> int:
    if template == "Long Case Duration":
        value = getattr(trace_row, "case_duration_seconds", None)
        threshold = thresholds.get("duration_high")
        return int(threshold is not None and pd.notna(value) and float(value) >= float(threshold))
    if template == "Short Case Duration":
        value = getattr(trace_row, "case_duration_seconds", None)
        threshold = thresholds.get("duration_low")
        return int(threshold is not None and pd.notna(value) and float(value) <= float(threshold))
    if template == "Long Mean Inter-Event Time":
        value = getattr(trace_row, "mean_inter_event_seconds", None)
        threshold = thresholds.get("mean_gap_high")
        return int(threshold is not None and pd.notna(value) and float(value) >= float(threshold))
    if template == "Short Mean Inter-Event Time":
        value = getattr(trace_row, "mean_inter_event_seconds", None)
        threshold = thresholds.get("mean_gap_low")
        return int(threshold is not None and pd.notna(value) and float(value) <= float(threshold))
    if template not in {"Long Directly-Follows Delay", "Short Directly-Follows Delay"}:
        return 0

    pair = tuple(activities[:2])
    pair_thresholds = thresholds.get("pair_thresholds", {})
    if pair not in pair_thresholds:
        return 0
    trace = tuple(getattr(trace_row, "activities"))
    timestamps = tuple(getattr(trace_row, "event_timestamps", ()))
    delays: list[float] = []
    for index in range(len(trace) - 1):
        if (trace[index], trace[index + 1]) != pair or len(timestamps) != len(trace):
            continue
        left_time, right_time = timestamps[index], timestamps[index + 1]
        if pd.isna(left_time) or pd.isna(right_time):
            continue
        if hasattr(right_time, "to_pydatetime") or hasattr(left_time, "to_pydatetime"):
            delays.append(float((right_time - left_time).total_seconds()))
        else:
            delays.append(float(right_time - left_time))
    if not delays:
        return 0
    low, high = pair_thresholds[pair]
    mean_delay = float(np.mean(delays))
    return int(mean_delay >= high) if template.startswith("Long") else int(mean_delay <= low)


def _build_trace_feature_matrix(
    traces: pd.DataFrame,
    partition: pd.DataFrame,
    explanations: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    scored = explanations.copy()
    scored["parsed"] = scored["rule"].apply(parse_rule)
    scored["template"] = scored["parsed"].apply(lambda item: item[0])
    scored["activities"] = scored["parsed"].apply(lambda item: item[1])

    trace_columns = [
        column
        for column in [
            "case_id",
            "activities",
            "event_timestamps",
            "case_duration_seconds",
            "mean_inter_event_seconds",
        ]
        if column in traces.columns
    ]
    merged = partition.merge(traces[trace_columns], on="case_id", how="inner")
    temporal_templates = {
        "Long Case Duration",
        "Short Case Duration",
        "Long Mean Inter-Event Time",
        "Short Mean Inter-Event Time",
        "Long Directly-Follows Delay",
        "Short Directly-Follows Delay",
    }
    selected_has_temporal = any(template in temporal_templates for template in scored["template"])
    if selected_has_temporal:
        temporal_thresholds = traces.attrs.get("_provex_temporal_thresholds")
        if temporal_thresholds is None:
            temporal_thresholds = _temporal_thresholds(traces)
            traces.attrs["_provex_temporal_thresholds"] = temporal_thresholds
    else:
        temporal_thresholds = {}
    feature_cache = traces.attrs.setdefault("_provex_rule_feature_cache", {})
    feature_columns: dict[str, list[int]] = {}
    for row in scored.itertuples(index=False):
        rule_id = getattr(row, "rule")
        template = getattr(row, "template")
        activities = getattr(row, "activities")
        if rule_id in feature_cache:
            feature_columns[rule_id] = feature_cache[rule_id]
        elif template in temporal_templates:
            feature_columns[rule_id] = [
                _evaluate_temporal_rule_on_trace(template, activities, trace_row, temporal_thresholds)
                for trace_row in merged.itertuples(index=False)
            ]
        else:
            feature_columns[rule_id] = [
                _evaluate_rule_on_trace(template, activities, tuple(trace))
                for trace in merged["activities"]
            ]
        feature_cache[rule_id] = feature_columns[rule_id]

    X = pd.DataFrame(feature_columns)
    y = merged["group_label"].astype(str)
    return X, y


def compute_trace_level_metrics(
    explanations: pd.DataFrame,
    traces: pd.DataFrame | None,
    partition_frame: pd.DataFrame | None,
) -> dict[str, float]:
    """Compute trace-level discrimination and redundancy when trace data is available."""

    if traces is None or partition_frame is None or explanations.empty:
        return {
            "m3_macro_f1": float("nan"),
            "m3_balanced_accuracy": float("nan"),
            "m6_redundancy": float("nan"),
        }

    X, y = _build_trace_feature_matrix(traces, partition_frame, explanations)
    if X.empty or y.nunique() < 2:
        return {
            "m3_macro_f1": float("nan"),
            "m3_balanced_accuracy": float("nan"),
            "m6_redundancy": float("nan"),
        }

    min_class_size = int(y.value_counts().min())
    if min_class_size < 2:
        macro_f1 = float("nan")
        balanced = float("nan")
    else:
        n_splits = min(3, min_class_size)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        macro_scores: list[float] = []
        balanced_scores: list[float] = []
        for train_index, test_index in cv.split(X, y):
            model = LogisticRegression(max_iter=1000)
            model.fit(X.iloc[train_index], y.iloc[train_index])
            predictions = model.predict(X.iloc[test_index])
            macro_scores.append(f1_score(y.iloc[test_index], predictions, average="macro"))
            balanced_scores.append(balanced_accuracy_score(y.iloc[test_index], predictions))
        macro_f1 = float(sum(macro_scores) / len(macro_scores))
        balanced = float(sum(balanced_scores) / len(balanced_scores))

    if X.shape[1] <= 1:
        redundancy = 0.0
    else:
        similarities: list[float] = []
        columns = list(X.columns)
        for index, left in enumerate(columns[:-1]):
            left_cases = set(X.index[X[left] > 0].tolist())
            for right in columns[index + 1 :]:
                right_cases = set(X.index[X[right] > 0].tolist())
                union = left_cases | right_cases
                if not union:
                    similarities.append(0.0)
                else:
                    similarities.append(len(left_cases & right_cases) / len(union))
        redundancy = float(sum(similarities) / len(similarities)) if similarities else 0.0

    return {
        "m3_macro_f1": macro_f1,
        "m3_balanced_accuracy": balanced,
        "m6_redundancy": redundancy,
    }


def compute_stability_metrics(
    selected_runs: list[pd.DataFrame],
    scored_runs: list[pd.DataFrame],
    *,
    score_column: str,
    top_k: int,
) -> dict[str, float]:
    """Compute top-k and score stability metrics across repeated runs."""

    if len(selected_runs) < 2 or len(scored_runs) < 2:
        return {
            "m7_top_k_stability": float("nan"),
            "m8_rank_stability": float("nan"),
            "m9_score_variance": float("nan"),
        }

    top_sets: list[set[tuple[int, str]]] = []
    for frame in selected_runs:
        top_sets.append(set(zip(frame["community_id"], frame["rule"])))

    jaccard_scores: list[float] = []
    for index, left in enumerate(top_sets[:-1]):
        for right in top_sets[index + 1 :]:
            union = left | right
            if not union:
                jaccard_scores.append(1.0)
            else:
                jaccard_scores.append(len(left & right) / len(union))

    rank_correlations: list[float] = []
    score_tables: list[pd.DataFrame] = []
    for frame in scored_runs:
        ranked = frame.copy().reset_index(drop=True)
        ranked["rank_position"] = range(1, len(ranked) + 1)
        score_tables.append(
            ranked[["community_id", "rule", "rank_position", score_column]].rename(
                columns={
                    "rank_position": "rank",
                    score_column: "score",
                }
            )
        )

    for index, left in enumerate(score_tables[:-1]):
        for right in score_tables[index + 1 :]:
            merged = left.merge(
                right,
                on=["community_id", "rule"],
                how="outer",
                suffixes=("_left", "_right"),
            )
            max_rank = max(len(left), len(right), top_k) + 1
            merged["rank_left"] = merged["rank_left"].fillna(max_rank)
            merged["rank_right"] = merged["rank_right"].fillna(max_rank)
            correlation = merged["rank_left"].corr(merged["rank_right"], method="spearman")
            if pd.notna(correlation):
                rank_correlations.append(float(correlation))

    all_rule_keys = sorted(
        {
            (int(row.community_id), str(row.rule))
            for frame in score_tables
            for row in frame.itertuples(index=False)
        }
    )
    score_matrix_rows: list[list[float]] = []
    for frame in score_tables:
        lookup = {
            (int(row.community_id), str(row.rule)): float(row.score)
            for row in frame.itertuples(index=False)
        }
        score_matrix_rows.append([lookup.get(key, 0.0) for key in all_rule_keys])

    if score_matrix_rows and all_rule_keys:
        score_matrix = np.asarray(score_matrix_rows, dtype=float)
        mean_score_variance = float(np.var(score_matrix, axis=0).mean())
    else:
        mean_score_variance = float("nan")

    return {
        "m7_top_k_stability": float(sum(jaccard_scores) / len(jaccard_scores))
        if jaccard_scores
        else float("nan"),
        "m8_rank_stability": float(sum(rank_correlations) / len(rank_correlations))
        if rank_correlations
        else float("nan"),
        "m9_score_variance": mean_score_variance,
    }


def _normalize_ground_truth(ground_truth: pd.DataFrame) -> pd.DataFrame:
    normalized = ground_truth.copy()
    normalized["activities"] = normalized["activities"].apply(
        lambda value: tuple(ast.literal_eval(value)) if isinstance(value, str) else tuple(value)
    )
    if "benchmark_template" in normalized.columns:
        normalized["benchmark_template"] = normalized["benchmark_template"].fillna(normalized["template"])
    else:
        normalized["benchmark_template"] = normalized["template"]
    if "benchmark_activities" in normalized.columns:
        normalized["benchmark_activities"] = normalized["benchmark_activities"].apply(
            lambda value: tuple(ast.literal_eval(value)) if isinstance(value, str) else tuple(value)
        )
    else:
        normalized["benchmark_activities"] = normalized["activities"]
    return normalized


def _conceptual_ground_truth_matches(
    ranked: pd.DataFrame,
    ground_truth_df: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    scored_rows = ranked.to_dict(orient="records")

    for gt in ground_truth_df.to_dict(orient="records"):
        group_label = gt["group_label"]
        benchmark_template = gt["benchmark_template"]
        benchmark_activities = tuple(gt["benchmark_activities"])

        for row in scored_rows:
            if row.get("group_label") != group_label:
                continue

            template = row.get("template")
            activities = tuple(row.get("activities", ()))
            if template == benchmark_template and activities == benchmark_activities:
                merged = dict(row)
                merged.update(gt)
                rows.append(merged)
                continue

            # Conceptual temporal buckets map to the case-duration proxy candidates.
            if benchmark_template in {"Short Case Duration", "Long Case Duration"}:
                if template == benchmark_template and activities == ("case_duration_seconds",):
                    merged = dict(row)
                    merged.update(gt)
                    rows.append(merged)
                    continue

            # Loop-like planted patterns can be recovered via directly-follows links
            # between the same activities in either cycle direction.
            if benchmark_template == "Directly Follows" and len(benchmark_activities) == 2:
                if template == "Directly Follows" and set(activities) == set(benchmark_activities):
                    merged = dict(row)
                    merged.update(gt)
                    rows.append(merged)
                    continue

    if not rows:
        return pd.DataFrame(columns=["group_label", "template", "activities", "rank"])
    return pd.DataFrame(rows)


def _score_column_for_frame(scored: pd.DataFrame) -> str:
    for candidate in (
        "contrastive_score",
        "mutual_information_score",
        "odds_ratio_score",
        "tfidf_score",
        "frequency_score",
        "support",
    ):
        if candidate in scored.columns:
            return candidate
    raise ValueError(f"Unable to determine score column from {list(scored.columns)}")


def compute_ground_truth_recovery(
    selected_explanations: pd.DataFrame,
    full_scored: pd.DataFrame,
    ground_truth: pd.DataFrame | str | Path | None,
) -> dict[str, float]:
    """Compute synthetic planted-pattern recovery metrics M10-M12."""

    if ground_truth is None:
        return {
            "m10_precision_recovered_patterns": float("nan"),
            "m11_recall_recovered_patterns": float("nan"),
            "m12_mean_rank_planted_patterns": float("nan"),
        }

    if isinstance(ground_truth, (str, Path)):
        ground_truth_df = pd.read_csv(ground_truth)
    else:
        ground_truth_df = ground_truth.copy()

    ground_truth_df = _normalize_ground_truth(ground_truth_df)

    selected = selected_explanations.copy()
    selected["parsed"] = selected["rule"].apply(parse_rule)
    selected["template"] = selected["parsed"].apply(lambda item: item[0])
    selected["activities"] = selected["parsed"].apply(lambda item: item[1])

    matched_selected = _conceptual_ground_truth_matches(selected, ground_truth_df)

    precision = len(matched_selected) / len(selected) if len(selected) else 0.0
    recall = (
        matched_selected[["group_label", "template", "activities"]].drop_duplicates().shape[0]
        / ground_truth_df[["group_label", "template", "activities"]].drop_duplicates().shape[0]
        if len(ground_truth_df)
        else 0.0
    )

    ranked = full_scored.copy()
    score_column = _score_column_for_frame(ranked)
    ranked["parsed"] = ranked["rule"].apply(parse_rule)
    ranked["template"] = ranked["parsed"].apply(lambda item: item[0])
    ranked["activities"] = ranked["parsed"].apply(lambda item: item[1])
    ranked = ranked.sort_values(
        ["community_id", score_column, "count" if "count" in ranked.columns else score_column],
        ascending=[True, False, False],
        kind="stable",
    ).reset_index(drop=True)
    ranked["rank"] = ranked.groupby("community_id").cumcount() + 1

    planted_ranks = _conceptual_ground_truth_matches(ranked, ground_truth_df)["rank"] if not ranked.empty else pd.Series(dtype=float)
    mean_rank = float(planted_ranks.mean()) if not planted_ranks.empty else float("nan")

    return {
        "m10_precision_recovered_patterns": float(precision),
        "m11_recall_recovered_patterns": float(recall),
        "m12_mean_rank_planted_patterns": mean_rank,
    }
