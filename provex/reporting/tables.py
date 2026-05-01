"""Tabular reporting helpers for ranked ProVEx explanations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_TABLE_COLUMNS = [
    "community_id",
    "rule",
    "count",
    "tf",
    "idf",
    "tfidf_score",
    "frequency_score",
]


def _visible_columns(df: pd.DataFrame, columns: list[str] | None = None) -> list[str]:
    wanted = columns or DEFAULT_TABLE_COLUMNS
    return [column for column in wanted if column in df.columns]


def format_ranked_explanations_table(
    explanations: pd.DataFrame,
    columns: list[str] | None = None,
    sort_by: list[str] | None = None,
) -> pd.DataFrame:
    """Return a clean table view of ranked explanations."""

    table = explanations.copy()
    if sort_by:
        ascending = [True] + [False] * (len(sort_by) - 1)
        table = table.sort_values(sort_by, ascending=ascending)
    return table.loc[:, _visible_columns(table, columns)].reset_index(drop=True)


def export_ranked_explanations_csv(
    explanations: pd.DataFrame,
    output_path: str | Path,
    columns: list[str] | None = None,
) -> Path:
    """Export the ranked explanations table as CSV."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = format_ranked_explanations_table(explanations, columns=columns)
    table.to_csv(path, index=False)
    return path
