"""Temporal candidate mining over partitioned traces."""

from __future__ import annotations

from collections import Counter, defaultdict

import pandas as pd

from provex.partitioning import Partition

from provex.candidates.support import complete_candidate_supports


SUPPORTED_TEMPORAL_TEMPLATES = (
    "Long Case Duration",
    "Short Case Duration",
    "Long Mean Inter-Event Time",
    "Short Mean Inter-Event Time",
    "Long Directly-Follows Delay",
    "Short Directly-Follows Delay",
)


def _normalize_trace(trace: object) -> tuple[str, ...]:
    if isinstance(trace, tuple):
        return trace
    if isinstance(trace, list):
        return tuple(trace)
    raise TypeError(f"Expected trace activities as list/tuple, got {type(trace)!r}.")


def _normalize_timestamps(values: object) -> tuple[object, ...]:
    if isinstance(values, tuple):
        return values
    if isinstance(values, list):
        return tuple(values)
    return ()


def _valid_numeric(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    numeric = numeric[numeric.notna()]
    return numeric


def _pair_delays(trace: tuple[str, ...], timestamps: tuple[object, ...]) -> dict[tuple[str, str], float]:
    if len(trace) < 2 or len(trace) != len(timestamps):
        return {}

    delays: dict[tuple[str, str], list[float]] = defaultdict(list)
    for index in range(len(trace) - 1):
        left_time = timestamps[index]
        right_time = timestamps[index + 1]
        if pd.isna(left_time) or pd.isna(right_time):
            continue
        if hasattr(right_time, "to_pydatetime") or hasattr(left_time, "to_pydatetime"):
            delta = float((right_time - left_time).total_seconds())
        else:
            delta = float(right_time - left_time)
        pair = (trace[index], trace[index + 1])
        delays[pair].append(delta)
    return {
        pair: float(sum(delay_values) / len(delay_values))
        for pair, delay_values in delays.items()
        if delay_values
    }


def mine_temporal_candidates(
    traces: pd.DataFrame,
    partition: Partition,
    *,
    activities_col: str = "activities",
    case_id_col: str = "case_id",
    timestamp_sequence_col: str = "event_timestamps",
    templates: list[str] | tuple[str, ...] | None = None,
    min_support: float = 0.5,
    min_pair_observations: int = 5,
) -> pd.DataFrame:
    """Mine timing-oriented explanation candidates from partitioned traces."""

    selected_templates = tuple(templates or SUPPORTED_TEMPORAL_TEMPLATES)
    invalid_templates = sorted(set(selected_templates) - set(SUPPORTED_TEMPORAL_TEMPLATES))
    if invalid_templates:
        raise ValueError(
            f"Unsupported temporal templates: {invalid_templates}. "
            f"Supported templates: {list(SUPPORTED_TEMPORAL_TEMPLATES)}"
        )

    required_columns = {case_id_col, activities_col, timestamp_sequence_col}
    missing_columns = sorted(required_columns - set(traces.columns))
    if missing_columns:
        raise ValueError(
            f"Temporal mining requires trace columns {sorted(required_columns)}; "
            f"missing {missing_columns}."
        )
    if not 0.0 <= min_support <= 1.0:
        raise ValueError("`min_support` must be between 0.0 and 1.0.")

    trace_table = traces[[case_id_col, activities_col, timestamp_sequence_col]].copy()
    trace_table[activities_col] = trace_table[activities_col].apply(_normalize_trace)
    trace_table[timestamp_sequence_col] = trace_table[timestamp_sequence_col].apply(_normalize_timestamps)
    trace_table["case_duration_seconds"] = pd.to_numeric(
        traces.get("case_duration_seconds"),
        errors="coerce",
    )
    trace_table["mean_inter_event_seconds"] = pd.to_numeric(
        traces.get("mean_inter_event_seconds"),
        errors="coerce",
    )
    trace_table["pair_delay_map"] = trace_table.apply(
        lambda row: _pair_delays(row[activities_col], row[timestamp_sequence_col]),
        axis=1,
    )

    merged = partition.to_frame().merge(
        trace_table.rename(columns={case_id_col: "case_id"}),
        on="case_id",
        how="inner",
    )

    global_duration = _valid_numeric(merged["case_duration_seconds"])
    global_mean_gap = _valid_numeric(merged["mean_inter_event_seconds"])
    duration_low = float(global_duration.quantile(0.25)) if not global_duration.empty else None
    duration_high = float(global_duration.quantile(0.75)) if not global_duration.empty else None
    gap_low = float(global_mean_gap.quantile(0.25)) if not global_mean_gap.empty else None
    gap_high = float(global_mean_gap.quantile(0.75)) if not global_mean_gap.empty else None

    pair_observations: dict[tuple[str, str], list[float]] = defaultdict(list)
    for delay_map in merged["pair_delay_map"]:
        for pair, delay in delay_map.items():
            pair_observations[pair].append(delay)

    pair_thresholds: dict[tuple[str, str], tuple[float, float]] = {}
    for pair, values in pair_observations.items():
        if len(values) < min_pair_observations:
            continue
        series = pd.Series(values, dtype=float)
        low = float(series.quantile(0.25))
        high = float(series.quantile(0.75))
        if low == high:
            continue
        pair_thresholds[pair] = (low, high)

    rows: list[dict[str, object]] = []
    for (group_id, group_label), group_df in merged.groupby(
        ["group_id", "group_label"],
        sort=True,
        dropna=False,
    ):
        total_cases = len(group_df)
        if total_cases == 0:
            continue

        if "Long Case Duration" in selected_templates and duration_high is not None:
            satisfied_cases = int((group_df["case_duration_seconds"] >= duration_high).sum())
            support = satisfied_cases / total_cases
            if support >= min_support:
                rows.append(
                    {
                        "group_id": int(group_id),
                        "group_label": group_label,
                        "template": "Long Case Duration",
                        "activities": ("case_duration_seconds",),
                        "support": support,
                        "satisfied_cases": satisfied_cases,
                        "total_cases": total_cases,
                        "candidate_family": "temporal",
                    }
                )

        if "Short Case Duration" in selected_templates and duration_low is not None:
            satisfied_cases = int((group_df["case_duration_seconds"] <= duration_low).sum())
            support = satisfied_cases / total_cases
            if support >= min_support:
                rows.append(
                    {
                        "group_id": int(group_id),
                        "group_label": group_label,
                        "template": "Short Case Duration",
                        "activities": ("case_duration_seconds",),
                        "support": support,
                        "satisfied_cases": satisfied_cases,
                        "total_cases": total_cases,
                        "candidate_family": "temporal",
                    }
                )

        if "Long Mean Inter-Event Time" in selected_templates and gap_high is not None:
            satisfied_cases = int((group_df["mean_inter_event_seconds"] >= gap_high).sum())
            support = satisfied_cases / total_cases
            if support >= min_support:
                rows.append(
                    {
                        "group_id": int(group_id),
                        "group_label": group_label,
                        "template": "Long Mean Inter-Event Time",
                        "activities": ("mean_inter_event_seconds",),
                        "support": support,
                        "satisfied_cases": satisfied_cases,
                        "total_cases": total_cases,
                        "candidate_family": "temporal",
                    }
                )

        if "Short Mean Inter-Event Time" in selected_templates and gap_low is not None:
            satisfied_cases = int((group_df["mean_inter_event_seconds"] <= gap_low).sum())
            support = satisfied_cases / total_cases
            if support >= min_support:
                rows.append(
                    {
                        "group_id": int(group_id),
                        "group_label": group_label,
                        "template": "Short Mean Inter-Event Time",
                        "activities": ("mean_inter_event_seconds",),
                        "support": support,
                        "satisfied_cases": satisfied_cases,
                        "total_cases": total_cases,
                        "candidate_family": "temporal",
                    }
                )

        if {
            "Long Directly-Follows Delay",
            "Short Directly-Follows Delay",
        } & set(selected_templates):
            long_pair_counter: Counter[tuple[str, str]] = Counter()
            short_pair_counter: Counter[tuple[str, str]] = Counter()
            for delay_map in group_df["pair_delay_map"]:
                for pair, delay in delay_map.items():
                    if pair not in pair_thresholds:
                        continue
                    low, high = pair_thresholds[pair]
                    if "Long Directly-Follows Delay" in selected_templates and delay >= high:
                        long_pair_counter[pair] += 1
                    if "Short Directly-Follows Delay" in selected_templates and delay <= low:
                        short_pair_counter[pair] += 1

            if "Long Directly-Follows Delay" in selected_templates:
                for pair, satisfied_cases in long_pair_counter.items():
                    support = satisfied_cases / total_cases
                    if support >= min_support:
                        rows.append(
                            {
                                "group_id": int(group_id),
                                "group_label": group_label,
                                "template": "Long Directly-Follows Delay",
                                "activities": pair,
                                "support": support,
                                "satisfied_cases": satisfied_cases,
                                "total_cases": total_cases,
                                "candidate_family": "temporal",
                            }
                        )

            if "Short Directly-Follows Delay" in selected_templates:
                for pair, satisfied_cases in short_pair_counter.items():
                    support = satisfied_cases / total_cases
                    if support >= min_support:
                        rows.append(
                            {
                                "group_id": int(group_id),
                                "group_label": group_label,
                                "template": "Short Directly-Follows Delay",
                                "activities": pair,
                                "support": support,
                                "satisfied_cases": satisfied_cases,
                                "total_cases": total_cases,
                                "candidate_family": "temporal",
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
    candidates["activity_signature"] = candidates["activities"].apply(lambda acts: " | ".join(map(str, acts)))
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
        timestamp_sequence_col=timestamp_sequence_col,
        min_pair_observations=min_pair_observations,
        eligibility_threshold=min_support,
    )
