"""Internal DECLARE candidate mining over traces and partitions."""

from __future__ import annotations

from collections import Counter
from typing import Callable

import pandas as pd

from provex.partitioning import Partition

from provex.candidates.support import complete_candidate_supports

from .schema import BINARY_TEMPLATES, SUPPORTED_DECLARE_TEMPLATES, UNARY_TEMPLATES
from .declare4py_adapter import mine_declare4py_candidates


def _normalize_trace(trace: object) -> tuple[str, ...]:
    if isinstance(trace, tuple):
        return trace
    if isinstance(trace, list):
        return tuple(trace)
    raise TypeError(f"Expected trace activities as list/tuple, got {type(trace)!r}.")


def _satisfies_existence(trace: tuple[str, ...], activity: str) -> bool:
    return activity in trace


def _satisfies_absence(trace: tuple[str, ...], activity: str) -> bool:
    return activity not in trace


def _satisfies_init(trace: tuple[str, ...], activity: str) -> bool:
    return bool(trace) and trace[0] == activity


def _satisfies_end(trace: tuple[str, ...], activity: str) -> bool:
    return bool(trace) and trace[-1] == activity


def _satisfies_responded_existence(trace: tuple[str, ...], source: str, target: str) -> bool:
    return source not in trace or target in trace


def _satisfies_response(trace: tuple[str, ...], source: str, target: str) -> bool:
    target_positions = [index for index, activity in enumerate(trace) if activity == target]
    if not target_positions:
        return source not in trace
    for index, activity in enumerate(trace):
        if activity == source and not any(target_index > index for target_index in target_positions):
            return False
    return True


def _satisfies_precedence(trace: tuple[str, ...], source: str, target: str) -> bool:
    source_positions = [index for index, activity in enumerate(trace) if activity == source]
    if not source_positions:
        return target not in trace
    for index, activity in enumerate(trace):
        if activity == target and not any(source_index < index for source_index in source_positions):
            return False
    return True


def _satisfies_chain_response(trace: tuple[str, ...], source: str, target: str) -> bool:
    for index, activity in enumerate(trace):
        if activity == source:
            if index + 1 >= len(trace) or trace[index + 1] != target:
                return False
    return True


def _satisfies_chain_precedence(trace: tuple[str, ...], source: str, target: str) -> bool:
    for index, activity in enumerate(trace):
        if activity == target:
            if index == 0 or trace[index - 1] != source:
                return False
    return True


UNARY_EVALUATORS: dict[str, Callable[[tuple[str, ...], str], bool]] = {
    "Existence": _satisfies_existence,
    "Absence": _satisfies_absence,
    "Init": _satisfies_init,
    "End": _satisfies_end,
}

BINARY_EVALUATORS: dict[str, Callable[[tuple[str, ...], str, str], bool]] = {
    "Responded Existence": _satisfies_responded_existence,
    "Response": _satisfies_response,
    "Precedence": _satisfies_precedence,
    "Chain Response": _satisfies_chain_response,
    "Chain Precedence": _satisfies_chain_precedence,
}


def _candidate_rows_for_group(
    traces: list[tuple[str, ...]],
    *,
    group_id: int,
    group_label: object,
    templates: tuple[str, ...],
    min_support: float,
) -> list[dict[str, object]]:
    total_cases = len(traces)
    activities = sorted({activity for trace in traces for activity in trace})
    rows: list[dict[str, object]] = []

    for template in templates:
        if template in UNARY_TEMPLATES:
            evaluator = UNARY_EVALUATORS[template]
            for activity in activities:
                satisfied_cases = sum(1 for trace in traces if evaluator(trace, activity))
                support = satisfied_cases / total_cases if total_cases else 0.0
                if support >= min_support:
                    rows.append(
                        {
                            "group_id": int(group_id),
                            "group_label": group_label,
                            "template": template,
                            "activities": (activity,),
                            "support": support,
                            "satisfied_cases": satisfied_cases,
                            "total_cases": total_cases,
                            "candidate_family": "declare",
                        }
                    )
        elif template in BINARY_TEMPLATES:
            evaluator = BINARY_EVALUATORS[template]
            for source in activities:
                for target in activities:
                    if source == target:
                        continue
                    satisfied_cases = sum(
                        1 for trace in traces if evaluator(trace, source, target)
                    )
                    support = satisfied_cases / total_cases if total_cases else 0.0
                    if support >= min_support:
                        rows.append(
                            {
                                "group_id": int(group_id),
                                "group_label": group_label,
                                "template": template,
                                "activities": (source, target),
                                "support": support,
                                "satisfied_cases": satisfied_cases,
                                "total_cases": total_cases,
                                "candidate_family": "declare",
                            }
                        )
        else:
            raise ValueError(
                f"Unsupported DECLARE template '{template}'. "
                f"Supported templates: {list(SUPPORTED_DECLARE_TEMPLATES)}"
            )

    return rows


def mine_declare_candidates(
    traces: pd.DataFrame,
    partition: Partition,
    *,
    activities_col: str = "activities",
    case_id_col: str = "case_id",
    templates: list[str] | tuple[str, ...] | None = None,
    min_support: float = 0.5,
    backend: str = "internal",
    **backend_kwargs,
) -> pd.DataFrame:
    """Mine a focused subset of DECLARE candidates from partitioned traces."""

    if backend == "declare4py":
        return mine_declare4py_candidates(
            traces,
            partition,
            activities_col=activities_col,
            case_id_col=case_id_col,
            templates=templates,
            min_support=min_support,
            **backend_kwargs,
        )
    if backend != "internal":
        raise ValueError("Unknown DECLARE backend. Available backends: ['internal', 'declare4py']")

    if activities_col not in traces.columns:
        raise ValueError(f"Missing activities column '{activities_col}' in trace dataframe.")
    if case_id_col not in traces.columns:
        raise ValueError(f"Missing case id column '{case_id_col}' in trace dataframe.")
    if not 0.0 <= min_support <= 1.0:
        raise ValueError("`min_support` must be between 0.0 and 1.0.")

    selected_templates = tuple(templates or SUPPORTED_DECLARE_TEMPLATES)
    invalid_templates = sorted(set(selected_templates) - set(SUPPORTED_DECLARE_TEMPLATES))
    if invalid_templates:
        raise ValueError(
            f"Unsupported DECLARE templates: {invalid_templates}. "
            f"Supported templates: {list(SUPPORTED_DECLARE_TEMPLATES)}"
        )

    trace_table = traces[[case_id_col, activities_col]].copy()
    trace_table[activities_col] = trace_table[activities_col].apply(_normalize_trace)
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

    rows: list[dict[str, object]] = []
    for (group_id, group_label), group_df in merged.groupby(
        ["group_id", "group_label"],
        sort=True,
        dropna=False,
    ):
        group_traces = group_df[activities_col].tolist()
        rows.extend(
            _candidate_rows_for_group(
                group_traces,
                group_id=int(group_id),
                group_label=group_label,
                templates=selected_templates,
                min_support=min_support,
            )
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
