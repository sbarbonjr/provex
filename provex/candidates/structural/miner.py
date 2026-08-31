"""Structural candidate mining over traces and partitions."""

from __future__ import annotations

from collections import Counter

import pandas as pd

from provex.partitioning import Partition

from provex.candidates.support import complete_candidate_supports


def _normalize_trace(trace: object) -> tuple[str, ...]:
    if isinstance(trace, tuple):
        return trace
    if isinstance(trace, list):
        return tuple(trace)
    raise TypeError(f"Expected trace activities as list/tuple, got {type(trace)!r}.")


def _directly_follows_pairs(trace: tuple[str, ...]) -> set[tuple[str, str]]:
    return {(trace[index], trace[index + 1]) for index in range(len(trace) - 1)}


def _eventually_follows_pairs(trace: tuple[str, ...]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for index, source in enumerate(trace[:-1]):
        for target in trace[index + 1 :]:
            if source != target:
                pairs.add((source, target))
    return pairs


def _repeated_activities(trace: tuple[str, ...]) -> set[str]:
    counts = Counter(trace)
    return {activity for activity, count in counts.items() if count >= 2}


def mine_structural_candidates(
    traces: pd.DataFrame,
    partition: Partition,
    *,
    activities_col: str = "activities",
    case_id_col: str = "case_id",
    templates: list[str] | tuple[str, ...] | None = None,
    min_support: float = 0.5,
) -> pd.DataFrame:
    """Mine a first structural candidate family from partitioned traces."""

    supported_templates = (
        "Directly Follows",
        "Eventually Follows",
        "Repeated Activity",
    )
    selected_templates = tuple(templates or supported_templates)
    invalid_templates = sorted(set(selected_templates) - set(supported_templates))
    if invalid_templates:
        raise ValueError(
            f"Unsupported structural templates: {invalid_templates}. "
            f"Supported templates: {list(supported_templates)}"
        )

    if activities_col not in traces.columns:
        raise ValueError(f"Missing activities column '{activities_col}' in trace dataframe.")
    if case_id_col not in traces.columns:
        raise ValueError(f"Missing case id column '{case_id_col}' in trace dataframe.")
    if not 0.0 <= min_support <= 1.0:
        raise ValueError("`min_support` must be between 0.0 and 1.0.")

    trace_table = traces[[case_id_col, activities_col]].copy()
    trace_table[activities_col] = trace_table[activities_col].apply(_normalize_trace)
    merged = partition.to_frame().merge(
        trace_table.rename(columns={case_id_col: "case_id"}),
        on="case_id",
        how="inner",
    )

    rows: list[dict[str, object]] = []
    for (group_id, group_label), group_df in merged.groupby(
        ["group_id", "group_label"],
        sort=True,
        dropna=False,
    ):
        group_traces = group_df[activities_col].tolist()
        total_cases = len(group_traces)
        if total_cases == 0:
            continue

        if "Directly Follows" in selected_templates:
            pair_counter = Counter()
            for trace in group_traces:
                pair_counter.update(_directly_follows_pairs(trace))
            for pair, satisfied_cases in pair_counter.items():
                support = satisfied_cases / total_cases
                if support >= min_support:
                    rows.append(
                        {
                            "group_id": int(group_id),
                            "group_label": group_label,
                            "template": "Directly Follows",
                            "activities": pair,
                            "support": support,
                            "satisfied_cases": satisfied_cases,
                            "total_cases": total_cases,
                            "candidate_family": "structural",
                        }
                    )

        if "Eventually Follows" in selected_templates:
            pair_counter = Counter()
            for trace in group_traces:
                pair_counter.update(_eventually_follows_pairs(trace))
            for pair, satisfied_cases in pair_counter.items():
                support = satisfied_cases / total_cases
                if support >= min_support:
                    rows.append(
                        {
                            "group_id": int(group_id),
                            "group_label": group_label,
                            "template": "Eventually Follows",
                            "activities": pair,
                            "support": support,
                            "satisfied_cases": satisfied_cases,
                            "total_cases": total_cases,
                            "candidate_family": "structural",
                        }
                    )

        if "Repeated Activity" in selected_templates:
            activity_counter = Counter()
            for trace in group_traces:
                activity_counter.update(_repeated_activities(trace))
            for activity, satisfied_cases in activity_counter.items():
                support = satisfied_cases / total_cases
                if support >= min_support:
                    rows.append(
                        {
                            "group_id": int(group_id),
                            "group_label": group_label,
                            "template": "Repeated Activity",
                            "activities": (activity,),
                            "support": support,
                            "satisfied_cases": satisfied_cases,
                            "total_cases": total_cases,
                            "candidate_family": "structural",
                        }
                    )

    candidates = pd.DataFrame(rows)
    if candidates.empty:
        return pd.DataFrame(
            columns=[
                "group_id",
                "group_label",
                "template",
                "activities",
                "support",
                "satisfied_cases",
                "total_cases",
                "candidate_family",
            ]
        )

    candidates["activities"] = candidates["activities"].apply(tuple)
    candidates["activity_arity"] = candidates["activities"].apply(len)
    candidates["support_rank"] = (
        candidates.groupby("group_id")["support"].rank(method="dense", ascending=False).astype(int)
    )
    candidates["activity_signature"] = candidates["activities"].apply(lambda acts: " | ".join(acts))
    candidates = candidates.sort_values(
        ["group_id", "support", "template", "activity_signature"],
        ascending=[True, False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    return complete_candidate_supports(
        candidates,
        traces,
        partition,
        activities_col=activities_col,
        case_id_col=case_id_col,
        eligibility_threshold=min_support,
    )
