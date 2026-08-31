"""Shared scoring utilities for rule-ranking strategies."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from provex.data.rules import load_rule_occurrences
from provex.scoring.selection import select_redundancy_aware


def ensure_rule_frame(rule_data: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Return a normalized rule-occurrence dataframe."""

    if isinstance(rule_data, pd.DataFrame):
        df = rule_data.copy()
        df.columns = df.columns.str.strip().str.lower()
        required = {"community_id", "template", "activities"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                "Rule dataframe is missing required columns: "
                f"{sorted(missing)}"
            )
        return df

    return load_rule_occurrences(rule_data)


def prepare_rule_counts(rule_data: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw rule occurrences per community and rule."""

    df = ensure_rule_frame(rule_data)
    df["rule"] = df["template"] + " | " + df["activities"]

    counts = df.groupby(["community_id", "rule"]).size().reset_index(name="count")
    counts["community_total"] = counts.groupby("community_id")["count"].transform("sum")
    counts["tf"] = counts["count"] / counts["community_total"]
    counts["num_communities"] = df["community_id"].nunique()
    counts["rule_document_frequency"] = counts.groupby("rule")["community_id"].transform(
        "nunique"
    )
    return counts


def rank_scored_rules(
    scored_counts: pd.DataFrame,
    score_column: str,
    top_k: int = 5,
) -> pd.DataFrame:
    """Rank scored rules per community and keep the top-k rows."""

    if score_column not in scored_counts.columns:
        raise ValueError(f"Missing score column: {score_column}")

    if "support" in scored_counts.columns:
        support_column = "support"
    elif "tf" in scored_counts.columns:
        support_column = "tf"
    else:
        support_column = "count"
    return select_redundancy_aware(
        scored_counts,
        score_column,
        top_k,
        group_column="community_id",
        support_column=support_column,
    )
