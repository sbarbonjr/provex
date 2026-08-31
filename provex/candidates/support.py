"""Complete and filter candidate-by-group support matrices."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable

import pandas as pd

from provex.partitioning import Partition

from .base import ensure_candidate_frame


CANDIDATE_ID_COLUMNS = ("candidate_family", "template", "activities")


def _normalize_trace(value: object) -> tuple[str, ...]:
    if isinstance(value, tuple):
        return tuple(str(item) for item in value)
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    raise TypeError(f"Expected trace activities as list/tuple, got {type(value)!r}.")


def _normalize_timestamps(value: object) -> tuple[object, ...]:
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return ()


def _pair_delays(
    trace: tuple[str, ...], timestamps: tuple[object, ...]
) -> dict[tuple[str, str], float]:
    if len(trace) < 2 or len(trace) != len(timestamps):
        return {}
    delays: dict[tuple[str, str], list[float]] = defaultdict(list)
    for index in range(len(trace) - 1):
        left_time = timestamps[index]
        right_time = timestamps[index + 1]
        if pd.isna(left_time) or pd.isna(right_time):
            continue
        if hasattr(right_time, "to_pydatetime") or hasattr(left_time, "to_pydatetime"):
            delay = float((right_time - left_time).total_seconds())
        else:
            delay = float(right_time - left_time)
        delays[(trace[index], trace[index + 1])].append(delay)
    return {
        pair: float(sum(values) / len(values))
        for pair, values in delays.items()
        if values
    }


def _declare_evaluator(template: str, activities: tuple[str, ...]) -> Callable[[tuple[str, ...]], bool]:
    if template == "Existence":
        return lambda trace: activities[0] in trace
    if template == "Absence":
        return lambda trace: activities[0] not in trace
    if template == "Init":
        return lambda trace: bool(trace) and trace[0] == activities[0]
    if template == "End":
        return lambda trace: bool(trace) and trace[-1] == activities[0]
    if template == "Responded Existence":
        return lambda trace: activities[0] not in trace or activities[1] in trace
    if template == "Response":
        def response(trace: tuple[str, ...]) -> bool:
            target_positions = [index for index, value in enumerate(trace) if value == activities[1]]
            return all(
                value != activities[0] or any(target > index for target in target_positions)
                for index, value in enumerate(trace)
            )
        return response
    if template == "Precedence":
        def precedence(trace: tuple[str, ...]) -> bool:
            source_positions = [index for index, value in enumerate(trace) if value == activities[0]]
            return all(
                value != activities[1] or any(source < index for source in source_positions)
                for index, value in enumerate(trace)
            )
        return precedence
    if template == "Chain Response":
        return lambda trace: all(
            value != activities[0]
            or (index + 1 < len(trace) and trace[index + 1] == activities[1])
            for index, value in enumerate(trace)
        )
    if template == "Chain Precedence":
        return lambda trace: all(
            value != activities[1]
            or (index > 0 and trace[index - 1] == activities[0])
            for index, value in enumerate(trace)
        )
    raise ValueError(f"Unsupported DECLARE template for support completion: {template}")


def _structural_evaluator(template: str, activities: tuple[str, ...]) -> Callable[[tuple[str, ...]], bool]:
    if template == "Directly Follows":
        return lambda trace: any(
            trace[index] == activities[0] and trace[index + 1] == activities[1]
            for index in range(len(trace) - 1)
        )
    if template == "Eventually Follows":
        return lambda trace: any(
            trace[left] == activities[0] and trace[right] == activities[1]
            for left in range(len(trace) - 1)
            for right in range(left + 1, len(trace))
        )
    if template == "Repeated Activity":
        return lambda trace: Counter(trace)[activities[0]] >= 2
    raise ValueError(f"Unsupported structural template for support completion: {template}")


def _candidate_identity(frame: pd.DataFrame) -> list[str]:
    return [column for column in CANDIDATE_ID_COLUMNS if column in frame.columns]


def filter_candidate_universe(
    candidate_data: pd.DataFrame,
    min_support: float,
) -> pd.DataFrame:
    """Keep complete rows for candidates meeting support in at least one group."""

    candidates = ensure_candidate_frame(candidate_data)
    if candidates.empty:
        return candidates
    if not 0.0 <= min_support <= 1.0:
        raise ValueError("`min_support` must be between 0.0 and 1.0.")
    identity = _candidate_identity(candidates)
    maximum = candidates.groupby(identity, dropna=False)["support"].transform("max")
    filtered = candidates.loc[maximum >= min_support].copy().reset_index(drop=True)
    filtered["eligible_for_group"] = filtered["support"] >= min_support
    return filtered


def has_complete_support_matrix(candidate_data: pd.DataFrame) -> bool:
    """Return whether every retained candidate has one row for every group."""

    candidates = ensure_candidate_frame(candidate_data)
    if candidates.empty:
        return True
    identity = _candidate_identity(candidates)
    group_count = candidates["group_id"].nunique()
    coverage = candidates.groupby(identity, dropna=False)["group_id"].nunique()
    return bool((coverage == group_count).all())


def complete_candidate_supports(
    candidate_data: pd.DataFrame,
    traces: pd.DataFrame,
    partition: Partition,
    *,
    activities_col: str = "activities",
    case_id_col: str = "case_id",
    timestamp_sequence_col: str = "event_timestamps",
    min_pair_observations: int = 5,
    eligibility_threshold: float | None = None,
) -> pd.DataFrame:
    """Re-evaluate each retained candidate in every partition group.

    Candidate discovery remains support-filtered: a constraint enters the universe
    when a miner discovers it in at least one group.  Once retained, however, its
    satisfied-case count and support are recomputed for every group, so a missing
    row is never interpreted as zero merely because it fell below the discovery
    threshold.
    """

    candidates = ensure_candidate_frame(candidate_data)
    if candidates.empty:
        return candidates
    if "candidate_family" not in candidates.columns:
        raise ValueError("Support completion requires a `candidate_family` column.")
    families = set(candidates["candidate_family"].astype(str))
    required_trace_columns = {case_id_col}
    if families & {"declare", "structural", "temporal"}:
        required_trace_columns.add(activities_col)
    missing = sorted(required_trace_columns - set(traces.columns))
    if missing:
        raise ValueError(f"Trace dataframe is missing required columns: {missing}")

    trace_table = traces.copy()
    trace_table = trace_table.drop(
        columns=[
            column
            for column in ("group_id", "group_label")
            if column in trace_table.columns and column != case_id_col
        ]
    )
    if activities_col in trace_table.columns:
        trace_table[activities_col] = trace_table[activities_col].apply(_normalize_trace)
    if timestamp_sequence_col in trace_table.columns:
        trace_table[timestamp_sequence_col] = trace_table[timestamp_sequence_col].apply(
            _normalize_timestamps
        )
        trace_table["_pair_delay_map"] = trace_table.apply(
            lambda row: _pair_delays(row[activities_col], row[timestamp_sequence_col]),
            axis=1,
        )

    merged = partition.to_frame().merge(
        trace_table.rename(columns={case_id_col: "case_id"}),
        on="case_id",
        how="inner",
    )
    missing_cases = set(partition.assignments["case_id"]) - set(merged["case_id"])
    if missing_cases:
        raise ValueError(
            "Partition contains case ids not present in the trace dataframe: "
            f"{sorted(missing_cases)}"
        )

    duration = (
        pd.to_numeric(merged["case_duration_seconds"], errors="coerce")
        if "case_duration_seconds" in merged.columns
        else pd.Series(index=merged.index, dtype=float)
    )
    mean_gap = (
        pd.to_numeric(merged["mean_inter_event_seconds"], errors="coerce")
        if "mean_inter_event_seconds" in merged.columns
        else pd.Series(index=merged.index, dtype=float)
    )
    duration_low = float(duration.quantile(0.25)) if duration.notna().any() else None
    duration_high = float(duration.quantile(0.75)) if duration.notna().any() else None
    gap_low = float(mean_gap.quantile(0.25)) if mean_gap.notna().any() else None
    gap_high = float(mean_gap.quantile(0.75)) if mean_gap.notna().any() else None

    pair_thresholds: dict[tuple[str, str], tuple[float, float]] = {}
    if "_pair_delay_map" in merged.columns:
        observations: dict[tuple[str, str], list[float]] = defaultdict(list)
        for delay_map in merged["_pair_delay_map"]:
            for pair, delay in delay_map.items():
                observations[pair].append(delay)
        for pair, values in observations.items():
            if len(values) < min_pair_observations:
                continue
            series = pd.Series(values, dtype=float)
            low = float(series.quantile(0.25))
            high = float(series.quantile(0.75))
            if low != high:
                pair_thresholds[pair] = (low, high)

    numeric_thresholds: dict[str, tuple[float, float]] = {}
    attribute_candidates = candidates[candidates["candidate_family"] == "attributes"]
    for activities in attribute_candidates["activities"]:
        column = activities[0]
        if column not in merged.columns or column in numeric_thresholds:
            continue
        numeric = pd.to_numeric(merged[column], errors="coerce")
        if numeric.notna().any():
            low = float(numeric.quantile(0.25))
            high = float(numeric.quantile(0.75))
            if low != high:
                numeric_thresholds[column] = (low, high)

    identity = _candidate_identity(candidates)
    universe = candidates.drop_duplicates(identity, keep="first").copy()
    existing_rows = {
        (
            str(row["candidate_family"]),
            str(row["template"]),
            tuple(str(value) for value in row["activities"]),
            int(row["group_id"]),
        ): row
        for row in candidates.to_dict(orient="records")
    }
    group_frames = list(merged.groupby(["group_id", "group_label"], sort=True, dropna=False))
    rows: list[dict[str, object]] = []

    group_specific = {
        "group_id", "group_label", "support", "satisfied_cases", "total_cases",
        "support_rank", "activity_signature", "activity_arity",
    }
    for candidate in universe.to_dict(orient="records"):
        family = str(candidate["candidate_family"])
        template = str(candidate["template"])
        activities = tuple(str(value) for value in candidate["activities"])
        metadata = {key: value for key, value in candidate.items() if key not in group_specific}

        for (group_id, group_label), group in group_frames:
            total_cases = len(group)
            existing = existing_rows.get(
                (family, template, activities, int(group_id))
            )
            if existing is not None:
                rows.append(
                    {
                        **{
                            key: value
                            for key, value in existing.items()
                            if key not in group_specific
                        },
                        "group_id": int(group_id),
                        "group_label": group_label,
                        "template": template,
                        "activities": activities,
                        "satisfied_cases": int(existing["satisfied_cases"]),
                        "total_cases": total_cases,
                        "support": float(existing["satisfied_cases"]) / total_cases
                        if total_cases
                        else 0.0,
                    }
                )
                continue
            if family == "declare":
                evaluator = _declare_evaluator(template, activities)
                satisfied = int(group[activities_col].apply(evaluator).sum())
            elif family == "structural":
                evaluator = _structural_evaluator(template, activities)
                satisfied = int(group[activities_col].apply(evaluator).sum())
            elif family == "temporal":
                if template == "Long Case Duration" and duration_high is not None:
                    satisfied = int((pd.to_numeric(group["case_duration_seconds"], errors="coerce") >= duration_high).sum())
                elif template == "Short Case Duration" and duration_low is not None:
                    satisfied = int((pd.to_numeric(group["case_duration_seconds"], errors="coerce") <= duration_low).sum())
                elif template == "Long Mean Inter-Event Time" and gap_high is not None:
                    satisfied = int((pd.to_numeric(group["mean_inter_event_seconds"], errors="coerce") >= gap_high).sum())
                elif template == "Short Mean Inter-Event Time" and gap_low is not None:
                    satisfied = int((pd.to_numeric(group["mean_inter_event_seconds"], errors="coerce") <= gap_low).sum())
                elif template in {"Long Directly-Follows Delay", "Short Directly-Follows Delay"}:
                    threshold = pair_thresholds.get((activities[0], activities[1]))
                    if threshold is None:
                        satisfied = 0
                    else:
                        index = 1 if template.startswith("Long") else 0
                        comparator = (lambda value: value >= threshold[index]) if index == 1 else (lambda value: value <= threshold[index])
                        satisfied = int(group["_pair_delay_map"].apply(
                            lambda delays: (activities[0], activities[1]) in delays
                            and comparator(delays[(activities[0], activities[1])])
                        ).sum())
                else:
                    raise ValueError(f"Unsupported temporal template for support completion: {template}")
            elif family == "attributes":
                column = activities[0]
                if template == "Attribute Equals":
                    satisfied = int((group[column].notna() & (group[column].astype(str) == activities[1])).sum())
                elif template == "Attribute Missing":
                    satisfied = int(group[column].isna().sum())
                elif template in {"High Attribute", "Low Attribute"}:
                    threshold = numeric_thresholds.get(column)
                    if threshold is None:
                        satisfied = 0
                    else:
                        values = pd.to_numeric(group[column], errors="coerce")
                        satisfied = int(
                            (values >= threshold[1]).sum()
                            if template == "High Attribute"
                            else (values <= threshold[0]).sum()
                        )
                else:
                    raise ValueError(f"Unsupported attribute template for support completion: {template}")
            else:
                raise ValueError(f"Unsupported candidate family for support completion: {family}")

            rows.append(
                {
                    **metadata,
                    "group_id": int(group_id),
                    "group_label": group_label,
                    "template": template,
                    "activities": activities,
                    "satisfied_cases": satisfied,
                    "total_cases": total_cases,
                    "support": satisfied / total_cases if total_cases else 0.0,
                }
            )

    completed = pd.DataFrame(rows)
    completed["activity_arity"] = completed["activities"].apply(len)
    completed["activity_signature"] = completed["activities"].apply(
        lambda values: " | ".join(map(str, values))
    )
    completed["support_rank"] = (
        completed.groupby("group_id")["support"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    if eligibility_threshold is not None:
        completed["eligible_for_group"] = (
            completed["support"] >= eligibility_threshold
        )
    elif "eligible_for_group" not in completed.columns:
        completed["eligible_for_group"] = True
    return completed.sort_values(
        ["group_id", "support", "template", "activity_signature"],
        ascending=[True, False, True, True],
        kind="stable",
    ).reset_index(drop=True)
