"""Shared candidate-table utilities."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd


REQUIRED_CANDIDATE_COLUMNS = {
    "group_id",
    "group_label",
    "template",
    "activities",
    "support",
    "satisfied_cases",
    "total_cases",
}


def ensure_candidate_frame(candidate_data: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Return a normalized candidate dataframe."""

    if isinstance(candidate_data, pd.DataFrame):
        df = candidate_data.copy()
    else:
        df = pd.read_csv(candidate_data)

    df.columns = df.columns.str.strip().str.lower()

    missing = REQUIRED_CANDIDATE_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            "Candidate dataframe is missing required columns: "
            f"{sorted(missing)}"
        )

    if "candidate_family" in df.columns:
        df["candidate_family"] = (
            df["candidate_family"]
            .astype(str)
            .replace({"declare4py": "declare"})
        )

    if "activities" in df.columns:
        def _normalize_activities(value: object) -> tuple[str, ...]:
            if isinstance(value, tuple):
                return tuple(str(item) for item in value)
            if isinstance(value, list):
                return tuple(str(item) for item in value)
            if isinstance(value, str):
                try:
                    parsed = ast.literal_eval(value)
                except (SyntaxError, ValueError):
                    parsed = value
                if isinstance(parsed, tuple):
                    return tuple(str(item) for item in parsed)
                if isinstance(parsed, list):
                    return tuple(str(item) for item in parsed)
                return (str(parsed),)
            return (str(value),)

        df["activities"] = df["activities"].apply(_normalize_activities)

    if "eligible_for_group" in df.columns:
        if df["eligible_for_group"].dtype == object:
            df["eligible_for_group"] = (
                df["eligible_for_group"].astype(str).str.lower().map(
                    {"true": True, "false": False}
                )
            )
        df["eligible_for_group"] = df["eligible_for_group"].fillna(False).astype(bool)

    return df


def candidates_to_rule_occurrences(
    candidate_data: str | Path | pd.DataFrame,
    *,
    repeats_column: str = "satisfied_cases",
) -> pd.DataFrame:
    """Convert aggregated candidate supports to the current rule-occurrence schema."""

    df = ensure_candidate_frame(candidate_data)
    if "eligible_for_group" in df.columns:
        df = df[df["eligible_for_group"]].copy()
    if repeats_column not in df.columns:
        raise ValueError(f"Missing repeats column '{repeats_column}' in candidate dataframe.")

    rows: list[dict[str, object]] = []
    for row in df.itertuples(index=False):
        repeat_count = int(getattr(row, repeats_column))
        activities = getattr(row, "activities")
        if isinstance(activities, str):
            try:
                activities = ast.literal_eval(activities)
            except (SyntaxError, ValueError):
                activities = [activities]

        serialized_activities = repr(list(activities))
        for _ in range(max(repeat_count, 0)):
            rows.append(
                {
                    "community_id": int(getattr(row, "group_id")),
                    "template": getattr(row, "template"),
                    "activities": serialized_activities,
                }
            )

    return pd.DataFrame(rows, columns=["community_id", "template", "activities"])
