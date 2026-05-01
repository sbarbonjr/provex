"""Exact trace-variant partitioning."""

from __future__ import annotations

from collections import Counter

import pandas as pd

from provex.partitioning.base import Partition


def partition_by_exact_variant(
    traces: pd.DataFrame,
    *,
    case_id_col: str = "case_id",
    activities_col: str = "activities",
) -> Partition:
    """Group traces by their exact activity sequence."""

    if case_id_col not in traces.columns:
        raise ValueError(f"Missing case id column '{case_id_col}' in trace dataframe.")
    if activities_col not in traces.columns:
        raise ValueError(f"Missing activities column '{activities_col}' in trace dataframe.")

    normalized = traces[[case_id_col, activities_col]].copy()
    normalized[activities_col] = normalized[activities_col].apply(tuple)

    variant_keys = normalized[activities_col].drop_duplicates().tolist()
    key_to_id = {key: index for index, key in enumerate(variant_keys)}

    assignments = pd.DataFrame(
        {
            "case_id": normalized[case_id_col],
            "group_label": normalized[activities_col].map(
                lambda activities: " > ".join(activities) if activities else "(empty trace)"
            ),
            "group_id": normalized[activities_col].map(key_to_id),
            "variant_key": normalized[activities_col],
        }
    )

    return Partition(
        assignments=assignments,
        strategy="exact_variant",
        parameters={"activities_col": activities_col},
        metadata={"num_unique_variants": len(variant_keys)},
    )


def partition_by_exact_variant_with_cutoff(
    traces: pd.DataFrame,
    *,
    case_id_col: str = "case_id",
    activities_col: str = "activities",
    top_k: int | None = None,
    min_cases: int | None = None,
    other_label: str = "OTHER",
    include_other: bool = True,
) -> Partition:
    """Group traces by exact variants while collapsing infrequent ones into `OTHER`.

    This mirrors the common process-mining practice of focusing on the most
    frequent exact trace variants when the long tail is too large to analyze
    directly.
    """

    if case_id_col not in traces.columns:
        raise ValueError(f"Missing case id column '{case_id_col}' in trace dataframe.")
    if activities_col not in traces.columns:
        raise ValueError(f"Missing activities column '{activities_col}' in trace dataframe.")
    if top_k is not None and top_k <= 0:
        raise ValueError("`top_k` must be positive when provided.")
    if min_cases is not None and min_cases <= 0:
        raise ValueError("`min_cases` must be positive when provided.")

    normalized = traces[[case_id_col, activities_col]].copy()
    normalized[activities_col] = normalized[activities_col].apply(tuple)

    counts = Counter(normalized[activities_col])
    ordered_variants = sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0]),
    )

    kept_variants = ordered_variants
    if min_cases is not None:
        kept_variants = [item for item in kept_variants if item[1] >= min_cases]
    if top_k is not None:
        kept_variants = kept_variants[:top_k]

    kept_keys = [variant_key for variant_key, _ in kept_variants]
    key_to_id = {key: index for index, key in enumerate(kept_keys)}
    other_group_id = len(kept_keys)

    def label_for_variant(activities: tuple[str, ...]) -> str:
        if activities in key_to_id:
            return " > ".join(activities) if activities else "(empty trace)"
        return other_label

    def id_for_variant(activities: tuple[str, ...]) -> int:
        if activities in key_to_id:
            return key_to_id[activities]
        return other_group_id

    assignments = pd.DataFrame(
        {
            "case_id": normalized[case_id_col],
            "group_label": normalized[activities_col].map(label_for_variant),
            "group_id": normalized[activities_col].map(id_for_variant),
            "variant_key": normalized[activities_col],
        }
    )

    if not include_other:
        assignments = assignments[assignments["group_label"] != other_label].reset_index(drop=True)

    metadata = {
        "num_unique_variants": len(counts),
        "num_kept_variants": len(kept_keys),
        "other_cases": int((assignments["group_label"] == other_label).sum()),
        "include_other": include_other,
    }

    return Partition(
        assignments=assignments,
        strategy="exact_variant_cutoff",
        parameters={
            "activities_col": activities_col,
            "top_k": top_k,
            "min_cases": min_cases,
            "other_label": other_label,
            "include_other": include_other,
        },
        metadata=metadata,
    )
