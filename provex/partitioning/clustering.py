"""Trace clustering partitions for Setting B."""

from __future__ import annotations

from collections import Counter

import pandas as pd
from sklearn.cluster import KMeans

from provex.partitioning.base import Partition


def _normalize_trace(trace: object) -> tuple[str, ...]:
    if isinstance(trace, tuple):
        return trace
    if isinstance(trace, list):
        return tuple(trace)
    raise TypeError(f"Expected trace activities as list/tuple, got {type(trace)!r}.")


def build_trace_feature_table(
    traces: pd.DataFrame,
    *,
    case_id_col: str = "case_id",
    activities_col: str = "activities",
    normalize: bool = False,
) -> pd.DataFrame:
    """Build a simple activity-count feature table per trace."""

    if case_id_col not in traces.columns:
        raise ValueError(f"Missing case id column '{case_id_col}' in trace dataframe.")
    if activities_col not in traces.columns:
        raise ValueError(f"Missing activities column '{activities_col}' in trace dataframe.")

    normalized = traces[[case_id_col, activities_col]].copy()
    normalized[activities_col] = normalized[activities_col].apply(_normalize_trace)

    feature_rows: list[dict[str, object]] = []
    for row in normalized.itertuples(index=False):
        counts = Counter(getattr(row, activities_col))
        feature_row: dict[str, object] = {"case_id": getattr(row, case_id_col)}
        feature_row.update({f"act::{activity}": count for activity, count in counts.items()})
        feature_rows.append(feature_row)

    features = pd.DataFrame(feature_rows)
    feature_columns = [column for column in features.columns if column != "case_id"]
    if feature_columns:
        features[feature_columns] = features[feature_columns].fillna(0.0)
    if normalize and feature_columns:
        row_sums = features[feature_columns].sum(axis=1).replace(0, 1.0)
        features[feature_columns] = features[feature_columns].div(row_sums, axis=0)
    return features


def partition_by_trace_clustering(
    traces: pd.DataFrame,
    *,
    n_clusters: int = 3,
    case_id_col: str = "case_id",
    activities_col: str = "activities",
    random_state: int = 42,
    normalize_features: bool = True,
) -> Partition:
    """Cluster traces by simple activity-count profiles."""

    if n_clusters <= 0:
        raise ValueError("`n_clusters` must be positive.")

    features = build_trace_feature_table(
        traces,
        case_id_col=case_id_col,
        activities_col=activities_col,
        normalize=normalize_features,
    )
    feature_columns = [column for column in features.columns if column != "case_id"]
    if not feature_columns:
        raise ValueError("Unable to cluster traces without activity features.")
    if n_clusters > len(features):
        raise ValueError("`n_clusters` cannot exceed the number of traces.")

    model = KMeans(n_clusters=n_clusters, n_init="auto", random_state=random_state)
    labels = model.fit_predict(features[feature_columns])

    assignments = pd.DataFrame(
        {
            "case_id": features["case_id"],
            "group_id": labels.astype(int),
        }
    )
    assignments["group_label"] = assignments["group_id"].map(lambda value: f"Cluster {value + 1}")
    return Partition(
        assignments=assignments,
        strategy="trace_clustering",
        parameters={
            "n_clusters": n_clusters,
            "activities_col": activities_col,
            "normalize_features": normalize_features,
            "random_state": random_state,
        },
        metadata={
            "feature_type": "activity_count_profile",
            "num_features": len(feature_columns),
        },
    )
