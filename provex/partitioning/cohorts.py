"""Partition builders for attribute and outcome cohorts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from provex.partitioning.base import Partition
from provex.partitioning.predefined import partition_from_column


def partition_by_attribute(
    traces: pd.DataFrame,
    *,
    attribute: str,
    case_id_col: str = "case_id",
    fill_value: str | None = None,
    sort_groups: bool = True,
) -> Partition:
    """Group traces by a trace-level attribute."""

    if attribute not in traces.columns:
        raise ValueError(f"Missing attribute column '{attribute}' in trace dataframe.")

    normalized = traces.copy()
    if fill_value is not None:
        normalized[attribute] = normalized[attribute].fillna(fill_value)

    partition = partition_from_column(
        normalized,
        column=attribute,
        case_id_col=case_id_col,
        sort_groups=sort_groups,
    )
    return Partition(
        assignments=partition.assignments,
        strategy="attribute",
        parameters={
            "attribute": attribute,
            "fill_value": fill_value,
            "sort_groups": sort_groups,
        },
    )


def partition_by_outcome(
    traces: pd.DataFrame,
    *,
    case_id_col: str = "case_id",
    outcome_col: str | None = None,
    outcome_fn: Callable[[pd.Series], Any] | None = None,
    positive_label: str = "positive",
    negative_label: str = "negative",
) -> Partition:
    """Build a binary outcome partition from a column or row-wise callable."""

    if (outcome_col is None) == (outcome_fn is None):
        raise ValueError("Provide exactly one of `outcome_col` or `outcome_fn`.")

    normalized = traces.copy()
    if outcome_col is not None:
        if outcome_col not in normalized.columns:
            raise ValueError(f"Missing outcome column '{outcome_col}' in trace dataframe.")
        raw_outcome = normalized[outcome_col]
    else:
        raw_outcome = normalized.apply(outcome_fn, axis=1)

    bool_outcome = raw_outcome.astype(bool)
    assignments = pd.DataFrame(
        {
            "case_id": normalized[case_id_col],
            "group_id": bool_outcome.astype(int),
            "group_label": bool_outcome.map(
                {False: negative_label, True: positive_label}
            ),
        }
    )

    return Partition(
        assignments=assignments,
        strategy="outcome",
        parameters={
            "outcome_col": outcome_col,
            "positive_label": positive_label,
            "negative_label": negative_label,
        },
    )
