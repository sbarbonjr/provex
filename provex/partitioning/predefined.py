"""Partition builders for explicit trace-group assignments."""

from __future__ import annotations

import pandas as pd

from provex.partitioning.base import Partition


def partition_from_column(
    traces: pd.DataFrame,
    *,
    column: str,
    case_id_col: str = "case_id",
    sort_groups: bool = True,
) -> Partition:
    """Treat an existing trace-level column as the group definition."""

    if case_id_col not in traces.columns:
        raise ValueError(f"Missing case id column '{case_id_col}' in trace dataframe.")
    if column not in traces.columns:
        raise ValueError(f"Missing grouping column '{column}' in trace dataframe.")

    assignments = traces[[case_id_col, column]].copy()
    assignments = assignments.rename(columns={case_id_col: "case_id", column: "group_label"})

    if sort_groups:
        unique_labels = sorted(assignments["group_label"].drop_duplicates().tolist())
    else:
        unique_labels = assignments["group_label"].drop_duplicates().tolist()

    label_to_id = {label: index for index, label in enumerate(unique_labels)}
    assignments["group_id"] = assignments["group_label"].map(label_to_id)
    assignments = assignments[["case_id", "group_id", "group_label"]]

    return Partition(
        assignments=assignments,
        strategy="predefined",
        parameters={"column": column, "sort_groups": sort_groups},
    )
