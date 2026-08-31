"""Attribute-conditioned candidate mining over partitioned traces."""

from __future__ import annotations

from collections import Counter

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from provex.partitioning import Partition

from provex.candidates.support import complete_candidate_supports


SUPPORTED_ATTRIBUTE_TEMPLATES = (
    "Attribute Equals",
    "Attribute Missing",
    "High Attribute",
    "Low Attribute",
)

CORE_TRACE_COLUMNS = {
    "case_id",
    "activities",
    "trace_length",
    "event_timestamps",
    "case_duration_seconds",
    "mean_inter_event_seconds",
}


def mine_attribute_candidates(
    traces: pd.DataFrame,
    partition: Partition,
    *,
    case_id_col: str = "case_id",
    attribute_columns: list[str] | tuple[str, ...] | None = None,
    templates: list[str] | tuple[str, ...] | None = None,
    min_support: float = 0.5,
    max_categorical_values: int = 8,
) -> pd.DataFrame:
    """Mine attribute-conditioned explanation candidates from trace attributes."""

    selected_templates = tuple(templates or SUPPORTED_ATTRIBUTE_TEMPLATES)
    invalid_templates = sorted(set(selected_templates) - set(SUPPORTED_ATTRIBUTE_TEMPLATES))
    if invalid_templates:
        raise ValueError(
            f"Unsupported attribute templates: {invalid_templates}. "
            f"Supported templates: {list(SUPPORTED_ATTRIBUTE_TEMPLATES)}"
        )
    if case_id_col not in traces.columns:
        raise ValueError(f"Missing case id column '{case_id_col}' in trace dataframe.")
    if not 0.0 <= min_support <= 1.0:
        raise ValueError("`min_support` must be between 0.0 and 1.0.")

    if attribute_columns is None:
        candidate_columns = [
            column for column in traces.columns
            if column not in CORE_TRACE_COLUMNS and column != case_id_col
        ]
    else:
        candidate_columns = list(attribute_columns)
        missing = sorted(set(candidate_columns) - set(traces.columns))
        if missing:
            raise ValueError(f"Missing attribute columns in trace dataframe: {missing}")

    merged = partition.to_frame().merge(
        traces[[case_id_col, *candidate_columns]].rename(columns={case_id_col: "case_id"}),
        on="case_id",
        how="inner",
    )

    rows: list[dict[str, object]] = []
    for column in candidate_columns:
        series = merged[column]
        non_null = series.dropna()
        if non_null.empty or non_null.nunique(dropna=True) <= 1:
            continue

        if is_numeric_dtype(series) and not is_bool_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
            low = numeric.quantile(0.25)
            high = numeric.quantile(0.75)
            if pd.notna(low) and pd.notna(high) and low != high:
                for (group_id, group_label), group_df in merged.groupby(
                    ["group_id", "group_label"],
                    sort=True,
                    dropna=False,
                ):
                    total_cases = len(group_df)
                    if total_cases == 0:
                        continue

                    if "High Attribute" in selected_templates:
                        satisfied_cases = int((pd.to_numeric(group_df[column], errors="coerce") >= high).sum())
                        support = satisfied_cases / total_cases
                        if support >= min_support:
                            rows.append(
                                {
                                    "group_id": int(group_id),
                                    "group_label": group_label,
                                    "template": "High Attribute",
                                    "activities": (column,),
                                    "support": support,
                                    "satisfied_cases": satisfied_cases,
                                    "total_cases": total_cases,
                                    "candidate_family": "attributes",
                                }
                            )

                    if "Low Attribute" in selected_templates:
                        satisfied_cases = int((pd.to_numeric(group_df[column], errors="coerce") <= low).sum())
                        support = satisfied_cases / total_cases
                        if support >= min_support:
                            rows.append(
                                {
                                    "group_id": int(group_id),
                                    "group_label": group_label,
                                    "template": "Low Attribute",
                                    "activities": (column,),
                                    "support": support,
                                    "satisfied_cases": satisfied_cases,
                                    "total_cases": total_cases,
                                    "candidate_family": "attributes",
                                }
                            )
            continue

        categorical = series.astype("object")
        unique_values = categorical.dropna().astype(str).unique().tolist()
        if len(unique_values) > max_categorical_values:
            continue

        if "Attribute Equals" in selected_templates:
            for (group_id, group_label), group_df in merged.groupby(
                ["group_id", "group_label"],
                sort=True,
                dropna=False,
            ):
                total_cases = len(group_df)
                if total_cases == 0:
                    continue
                value_counter = Counter(group_df[column].dropna().astype(str))
                for value, satisfied_cases in value_counter.items():
                    support = satisfied_cases / total_cases
                    if support >= min_support:
                        rows.append(
                            {
                                "group_id": int(group_id),
                                "group_label": group_label,
                                "template": "Attribute Equals",
                                "activities": (column, value),
                                "support": support,
                                "satisfied_cases": satisfied_cases,
                                "total_cases": total_cases,
                                "candidate_family": "attributes",
                            }
                        )

        if "Attribute Missing" in selected_templates:
            for (group_id, group_label), group_df in merged.groupby(
                ["group_id", "group_label"],
                sort=True,
                dropna=False,
            ):
                total_cases = len(group_df)
                if total_cases == 0:
                    continue
                satisfied_cases = int(group_df[column].isna().sum())
                support = satisfied_cases / total_cases
                if support >= min_support:
                    rows.append(
                        {
                            "group_id": int(group_id),
                            "group_label": group_label,
                            "template": "Attribute Missing",
                            "activities": (column,),
                            "support": support,
                            "satisfied_cases": satisfied_cases,
                            "total_cases": total_cases,
                            "candidate_family": "attributes",
                        }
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

    candidates = candidates.drop_duplicates(
        subset=["group_id", "group_label", "template", "activities"],
        keep="first",
    ).reset_index(drop=True)
    candidates["activities"] = candidates["activities"].apply(tuple)
    candidates["activity_arity"] = candidates["activities"].apply(len)
    candidates["support_rank"] = (
        candidates.groupby("group_id")["support"].rank(method="dense", ascending=False).astype(int)
    )
    candidates["activity_signature"] = candidates["activities"].apply(lambda acts: " | ".join(map(str, acts)))
    candidates = candidates.sort_values(
        ["group_id", "support", "template", "activity_signature"],
        ascending=[True, False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    return complete_candidate_supports(
        candidates,
        traces,
        partition,
        case_id_col=case_id_col,
        eligibility_threshold=min_support,
    )
