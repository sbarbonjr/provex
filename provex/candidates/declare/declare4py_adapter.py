"""Optional DECLARE candidate mining via Declare4Py."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from typing import Any

import pandas as pd

from provex.partitioning import Partition

from provex.candidates.support import complete_candidate_supports

from .schema import SUPPORTED_DECLARE_TEMPLATES


def _normalize_trace(trace: object) -> tuple[str, ...]:
    if isinstance(trace, tuple):
        return trace
    if isinstance(trace, list):
        return tuple(trace)
    raise TypeError(f"Expected trace activities as list/tuple, got {type(trace)!r}.")


def _load_declare4py():
    try:
        from Declare4Py.D4PyEventLog import D4PyEventLog
        from Declare4Py.ProcessMiningTasks.Discovery.DeclareMiner import DeclareMiner
        from pm4py.objects.log.obj import Event, EventLog, Trace
    except ImportError as exc:
        raise ImportError(
            "Declare4Py backend requires `Declare4Py`. Install it with "
            "`.venv/bin/python -m pip install Declare4Py`."
        ) from exc

    return {
        "D4PyEventLog": D4PyEventLog,
        "DeclareMiner": DeclareMiner,
        "Event": Event,
        "EventLog": EventLog,
        "Trace": Trace,
    }


def _build_event_log(group_df: pd.DataFrame, *, case_id_col: str, activities_col: str):
    modules = _load_declare4py()
    EventLog = modules["EventLog"]
    Trace = modules["Trace"]
    Event = modules["Event"]

    log = EventLog()
    log._properties["pm4py:param:activity_key"] = "concept:name"
    log._properties["pm4py:param:timestamp_key"] = "time:timestamp"

    base_time = pd.Timestamp("2024-01-01T00:00:00+00:00")
    for row in group_df.itertuples(index=False):
        case_id = getattr(row, case_id_col)
        activities = getattr(row, activities_col)
        trace = Trace(attributes={"concept:name": str(case_id)})
        for index, activity in enumerate(activities):
            trace.append(
                Event(
                    {
                        "concept:name": activity,
                        "time:timestamp": base_time + timedelta(minutes=index),
                    }
                )
            )
        log.append(trace)
    return log


def _declare_template_name(template: Any) -> str:
    if hasattr(template, "templ_str"):
        return str(template.templ_str)
    return str(template)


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


def _count_satisfied_cases_for_template(
    traces: list[tuple[str, ...]],
    *,
    template: str,
    activities: tuple[str, ...],
) -> int:
    if template == "Existence":
        return sum(1 for trace in traces if _satisfies_existence(trace, activities[0]))
    if template == "Absence":
        return sum(1 for trace in traces if _satisfies_absence(trace, activities[0]))
    if template == "Init":
        return sum(1 for trace in traces if _satisfies_init(trace, activities[0]))
    if template == "End":
        return sum(1 for trace in traces if _satisfies_end(trace, activities[0]))
    if template == "Responded Existence":
        return sum(1 for trace in traces if _satisfies_responded_existence(trace, activities[0], activities[1]))
    if template == "Response":
        return sum(1 for trace in traces if _satisfies_response(trace, activities[0], activities[1]))
    if template == "Precedence":
        return sum(1 for trace in traces if _satisfies_precedence(trace, activities[0], activities[1]))
    if template == "Chain Response":
        return sum(1 for trace in traces if _satisfies_chain_response(trace, activities[0], activities[1]))
    if template == "Chain Precedence":
        return sum(1 for trace in traces if _satisfies_chain_precedence(trace, activities[0], activities[1]))
    raise ValueError(f"Unsupported template for support counting: {template}")


def _mine_group_candidates(payload: dict[str, object]) -> list[dict[str, object]]:
    modules = _load_declare4py()
    D4PyEventLog = modules["D4PyEventLog"]
    DeclareMiner = modules["DeclareMiner"]

    group_id = int(payload["group_id"])
    group_label = payload["group_label"]
    activities_col = str(payload["activities_col"])
    selected_templates = tuple(payload["selected_templates"])
    min_support = float(payload["min_support"])
    consider_vacuity = bool(payload["consider_vacuity"])
    itemsets_support = payload["itemsets_support"]
    max_declare_cardinality = int(payload["max_declare_cardinality"])
    silence_discovery_output = bool(payload["silence_discovery_output"])

    group_df = pd.DataFrame(payload["group_records"])
    group_df[activities_col] = group_df[activities_col].apply(_normalize_trace)

    event_log = _build_event_log(group_df, case_id_col="case_id", activities_col=activities_col)
    d4py_log = D4PyEventLog(log=event_log)
    miner = DeclareMiner(
        d4py_log,
        consider_vacuity=consider_vacuity,
        min_support=min_support,
        itemsets_support=itemsets_support if itemsets_support is not None else min_support,
        max_declare_cardinality=max_declare_cardinality,
    )
    if silence_discovery_output:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            model = miner.run()
    else:
        model = miner.run()

    total_cases = d4py_log.get_length()
    group_traces = group_df[activities_col].tolist()
    rows: list[dict[str, object]] = []
    for constraint in model.constraints:
        template_name = _declare_template_name(constraint["template"])
        if template_name not in selected_templates:
            continue
        if int(constraint.get("n", 1)) != 1:
            continue

        activities = tuple(str(activity) for activity in constraint["activities"])
        satisfied_cases = _count_satisfied_cases_for_template(
            group_traces,
            template=template_name,
            activities=activities,
        )
        support = satisfied_cases / total_cases if total_cases else 0.0
        if support < min_support:
            continue

        rows.append(
            {
                "group_id": group_id,
                "group_label": group_label,
                "template": template_name,
                "activities": activities,
                "support": support,
                "satisfied_cases": satisfied_cases,
                "total_cases": total_cases,
                # Keep family semantics stable across backends; provenance can be
                # tracked separately without breaking downstream DECLARE filters.
                "candidate_family": "declare",
                "mining_backend": "declare4py",
            }
        )
    return rows


def mine_declare4py_candidates(
    traces: pd.DataFrame,
    partition: Partition,
    *,
    activities_col: str = "activities",
    case_id_col: str = "case_id",
    templates: list[str] | tuple[str, ...] | None = None,
    min_support: float = 0.5,
    consider_vacuity: bool = True,
    itemsets_support: float | None = None,
    max_declare_cardinality: int = 1,
    silence_discovery_output: bool = True,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Mine DECLARE candidates from partitioned traces using Declare4Py."""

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

    group_payloads: list[dict[str, object]] = []
    for (group_id, group_label), group_df in merged.groupby(
        ["group_id", "group_label"],
        sort=True,
        dropna=False,
    ):
        group_payloads.append(
            {
                "group_id": int(group_id),
                "group_label": group_label,
                "group_records": group_df[["case_id", activities_col]].to_dict(orient="records"),
                "selected_templates": selected_templates,
                "min_support": min_support,
                "consider_vacuity": consider_vacuity,
                "itemsets_support": itemsets_support,
                "max_declare_cardinality": max_declare_cardinality,
                "silence_discovery_output": silence_discovery_output,
                "activities_col": activities_col,
            }
        )

    if n_jobs > 1 and len(group_payloads) > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            grouped_rows = list(executor.map(_mine_group_candidates, group_payloads))
    else:
        grouped_rows = [_mine_group_candidates(payload) for payload in group_payloads]

    rows: list[dict[str, object]] = [row for group_rows in grouped_rows for row in group_rows]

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

    candidates = candidates.drop_duplicates(
        subset=["group_id", "group_label", "template", "activities"],
        keep="first",
    ).reset_index(drop=True)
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
