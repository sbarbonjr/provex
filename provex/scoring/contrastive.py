"""Contrastive scoring for ProVEx explanation candidates."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from provex.candidates.base import ensure_candidate_frame
from provex.candidates.support import has_complete_support_matrix
from provex.scoring.base import prepare_rule_counts, rank_scored_rules
from provex.scoring.selection import select_redundancy_aware


EPSILON = 1e-9
VALID_COMPARISON_AGGREGATIONS = ("max", "mean")


def _prepare_rule_contrastive_frame(
    rule_data: str | Path | pd.DataFrame,
) -> pd.DataFrame:
    scored = prepare_rule_counts(rule_data)
    scored["group_id"] = scored["community_id"].astype(int)
    scored["group_label"] = scored["group_id"].astype(str)
    scored["support"] = scored["tf"]
    scored["satisfied_cases"] = scored["count"]
    scored["total_cases"] = scored["community_total"]
    scored["candidate_key"] = scored["rule"]
    return scored


def _prepare_candidate_contrastive_frame(
    candidate_data: str | Path | pd.DataFrame,
) -> pd.DataFrame:
    candidates = ensure_candidate_frame(candidate_data).copy()
    candidates["group_id"] = candidates["group_id"].astype(int)
    candidates["group_label"] = candidates["group_label"].astype(str)
    candidates["activities"] = candidates["activities"].apply(
        lambda value: tuple(value) if isinstance(value, (list, tuple)) else value
    )
    candidates["candidate_key"] = candidates.apply(
        lambda row: f"{row['template']} | {row['activities']}",
        axis=1,
    )
    return candidates


def _validate_comparison_aggregation(comparison_aggregation: str) -> str:
    aggregation = comparison_aggregation.strip().lower()
    if aggregation not in VALID_COMPARISON_AGGREGATIONS:
        raise ValueError(
            "Unknown comparison aggregation "
            f"'{comparison_aggregation}'. Available values: {list(VALID_COMPARISON_AGGREGATIONS)}"
        )
    return aggregation


def _compute_comparison_support(
    frame: pd.DataFrame,
    *,
    comparison_aggregation: str,
) -> pd.Series:
    aggregation = _validate_comparison_aggregation(comparison_aggregation)
    num_groups = int(frame["group_id"].nunique())

    if num_groups <= 1:
        return pd.Series(0.0, index=frame.index, dtype=float)

    if aggregation == "mean":
        support_sums = frame.groupby("candidate_key", dropna=False)["support"].transform("sum")
        comparison_support = (support_sums - frame["support"]) / float(num_groups - 1)
        return comparison_support.clip(lower=0.0)

    comparison_support = pd.Series(0.0, index=frame.index, dtype=float)
    for _, candidate_rows in frame.groupby("candidate_key", sort=False, dropna=False):
        supports = candidate_rows["support"].astype(float)
        if len(supports) <= 1:
            continue

        max_support = float(supports.max())
        max_count = int((supports == max_support).sum())
        lower_supports = supports[supports < max_support]
        second_support = float(lower_supports.max()) if not lower_supports.empty else 0.0

        per_row_support = []
        for support in supports:
            if support == max_support and max_count == 1:
                per_row_support.append(second_support)
            else:
                per_row_support.append(max_support)

        comparison_support.loc[candidate_rows.index] = per_row_support

    return comparison_support


def _contrastive_score_from_frame(
    frame: pd.DataFrame,
    *,
    comparison_aggregation: str = "max",
) -> pd.DataFrame:
    scored = frame.copy()
    total_population = float(
        scored[["group_id", "total_cases"]]
        .drop_duplicates("group_id")["total_cases"]
        .sum()
    )
    aggregation = _validate_comparison_aggregation(comparison_aggregation)

    candidate_totals = (
        scored.groupby("candidate_key", dropna=False)
        .agg(
            global_satisfied_cases=("satisfied_cases", "sum"),
            global_total_cases=("total_cases", "sum"),
        )
        .reset_index()
    )
    candidate_totals["global_support"] = (
        candidate_totals["global_satisfied_cases"] / candidate_totals["global_total_cases"]
    )

    scored = scored.merge(candidate_totals, on="candidate_key", how="left")
    scored["comparison_support"] = _compute_comparison_support(
        scored,
        comparison_aggregation=aggregation,
    )

    scored["support_gap"] = scored["support"] - scored["comparison_support"]
    scored["exclusivity"] = scored["support"] / (
        scored["support"] + scored["comparison_support"] + EPSILON
    )
    scored["lift"] = (scored["support"] + EPSILON) / (
        scored["comparison_support"] + EPSILON
    )
    scored["group_weight"] = scored["total_cases"] / max(total_population, 1.0)
    scored["contrastive_score"] = (
        scored["support"]
        * scored["exclusivity"]
        * scored["support_gap"].clip(lower=0.0)
    )
    scored["comparison_aggregation"] = aggregation
    return scored


def score_candidates_contrastively(
    candidate_data: str | Path | pd.DataFrame,
    *,
    comparison_aggregation: str = "max",
) -> pd.DataFrame:
    """Score mined explanation candidates with a group-vs-rest contrastive model."""

    prepared = _prepare_candidate_contrastive_frame(candidate_data)
    if not has_complete_support_matrix(prepared):
        raise ValueError(
            "Contrastive candidate scoring requires one support row per retained "
            "candidate and group. Complete the matrix during candidate mining."
        )
    return _contrastive_score_from_frame(
        prepared,
        comparison_aggregation=comparison_aggregation,
    )


def score_rules_contrastively(
    rule_data: str | Path | pd.DataFrame,
    *,
    comparison_aggregation: str = "max",
) -> pd.DataFrame:
    """Score rule-occurrence data with the same contrastive decomposition."""

    prepared = _prepare_rule_contrastive_frame(rule_data)
    return _contrastive_score_from_frame(
        prepared,
        comparison_aggregation=comparison_aggregation,
    )


def score_contrastively(
    explanation_data: str | Path | pd.DataFrame,
    *,
    comparison_aggregation: str = "max",
) -> pd.DataFrame:
    """Score either rule-occurrence rows or mined candidates contrastively."""

    if isinstance(explanation_data, pd.DataFrame):
        columns = set(explanation_data.columns.str.strip().str.lower())
    else:
        sample = pd.read_csv(explanation_data, nrows=1)
        columns = set(sample.columns.str.strip().str.lower())

    if {"group_id", "group_label", "template", "activities", "support"}.issubset(columns):
        return score_candidates_contrastively(
            explanation_data,
            comparison_aggregation=comparison_aggregation,
        )
    if {"community_id", "template", "activities"}.issubset(columns):
        return score_rules_contrastively(
            explanation_data,
            comparison_aggregation=comparison_aggregation,
        )

    raise ValueError(
        "Contrastive scoring expects either a candidate table with "
        "['group_id', 'group_label', 'template', 'activities', 'support'] or a "
        "rule-occurrence table with ['community_id', 'template', 'activities']."
    )


def explain_variants_contrastively(
    explanation_data: str | Path | pd.DataFrame,
    top_k: int = 5,
    *,
    comparison_aggregation: str = "max",
) -> pd.DataFrame:
    """Return the top-k contrastively ranked explanations per group."""

    scored = score_contrastively(
        explanation_data,
        comparison_aggregation=comparison_aggregation,
    )

    if "community_id" in scored.columns:
        return rank_scored_rules(scored, "contrastive_score", top_k)

    ranked = select_redundancy_aware(
        scored,
        "contrastive_score",
        top_k,
        group_column="group_id",
        support_column="support",
    )
    return ranked
