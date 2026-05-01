"""Rule-loading helpers extracted from the prototype notebooks."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


REQUIRED_RULE_COLUMNS = {"community_id", "template", "activities"}


def _normalize_rule_frame(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = normalized.columns.str.strip().str.lower()

    missing = REQUIRED_RULE_COLUMNS - set(normalized.columns)
    if missing:
        raise ValueError(
            "CSV must contain columns: "
            f"{sorted(REQUIRED_RULE_COLUMNS)}. Missing: {sorted(missing)}"
        )

    return normalized


def load_rule_occurrences(file_path: str | Path) -> pd.DataFrame:
    """Load a rule-occurrence CSV and normalize its schema."""

    df = pd.read_csv(file_path)
    return _normalize_rule_frame(df)


def read_constraints_csv(
    filepath: str | Path,
    exclude_global: bool = True,
    support: float = 0.5,
) -> Tuple[Dict[str, Dict[str, list]], Dict[str, int]]:
    """Read and aggregate DECLARE constraints from a CSV file.

    This preserves the notebook behavior:
    - group identical `(template, activities)` pairs
    - use the number of unique communities as the rule score
    - optionally exclude rules that appear in every community
    - build a nested graph mapping plus activity frequencies
    """

    df = load_rule_occurrences(filepath)
    df["activities"] = df["activities"].apply(lambda value: tuple(ast.literal_eval(value)))

    total_communities = df["community_id"].nunique()

    grouped = (
        df.groupby(["template", "activities"])["community_id"]
        .nunique()
        .reset_index(name="score")
    )

    if not grouped.empty:
        grouped = grouped[grouped["score"] <= int(grouped["score"].max()) * support]

    if exclude_global:
        grouped = grouped[grouped["score"] < total_communities]

    graph_data = defaultdict(lambda: defaultdict(list))
    activity_counter: Counter[str] = Counter()

    for _, row in grouped.iterrows():
        constraint = row["template"]
        activities = row["activities"]
        score = int(row["score"])
        time_value = None

        for activity in activities:
            activity_counter[activity] += score

        if len(activities) == 2:
            src, tgt = activities
            graph_data[src][tgt].append(
                {"constraint": constraint, "score": score, "time": time_value}
            )
        elif len(activities) == 1:
            src = activities[0]
            graph_data[src][""].append(
                {"constraint": constraint, "score": score, "time": time_value}
            )
        else:
            raise ValueError(f"Invalid activities list: {activities}")

    return {
        src: dict(targets) for src, targets in graph_data.items()
    }, dict(activity_counter)
