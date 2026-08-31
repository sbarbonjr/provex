"""Group-versus-rest association scorers for explanation candidates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from provex.candidates.base import ensure_candidate_frame
from provex.candidates.support import has_complete_support_matrix
from provex.scoring.base import prepare_rule_counts, rank_scored_rules
from provex.scoring.selection import select_redundancy_aware


HALDANE_CORRECTION = 0.5


def _association_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    """Add 2x2 group-versus-rest counts, MI, and corrected odds ratios."""

    scored = frame.copy()
    group_totals = (
        scored[["group_id", "group_total"]]
        .drop_duplicates("group_id")
        .set_index("group_id")["group_total"]
    )
    population_total = float(group_totals.sum())
    candidate_satisfied = scored.groupby("candidate_key")["satisfied"].transform("sum")

    scored["target_satisfied"] = scored["satisfied"].astype(float)
    scored["target_not_satisfied"] = (
        scored["group_total"].astype(float) - scored["target_satisfied"]
    ).clip(lower=0.0)
    scored["rest_satisfied"] = (candidate_satisfied - scored["target_satisfied"]).clip(lower=0.0)
    scored["rest_total"] = population_total - scored["group_total"].astype(float)
    scored["rest_not_satisfied"] = (
        scored["rest_total"] - scored["rest_satisfied"]
    ).clip(lower=0.0)

    cells = scored[
        [
            "target_satisfied",
            "target_not_satisfied",
            "rest_satisfied",
            "rest_not_satisfied",
        ]
    ].to_numpy(dtype=float)
    totals = cells.sum(axis=1)
    row_target = cells[:, 0] + cells[:, 1]
    row_rest = cells[:, 2] + cells[:, 3]
    col_present = cells[:, 0] + cells[:, 2]
    col_absent = cells[:, 1] + cells[:, 3]

    mi = np.zeros(len(scored), dtype=float)
    expected_parts = (
        row_target * col_present,
        row_target * col_absent,
        row_rest * col_present,
        row_rest * col_absent,
    )
    for index, (observed, expected_part) in enumerate(zip(cells.T, expected_parts)):
        valid = (observed > 0.0) & (expected_part > 0.0) & (totals > 0.0)
        mi[valid] += (observed[valid] / totals[valid]) * np.log(
            observed[valid] * totals[valid] / expected_part[valid]
        )
    scored["mutual_information_score"] = mi

    a = scored["target_satisfied"] + HALDANE_CORRECTION
    b = scored["target_not_satisfied"] + HALDANE_CORRECTION
    c = scored["rest_satisfied"] + HALDANE_CORRECTION
    d = scored["rest_not_satisfied"] + HALDANE_CORRECTION
    scored["odds_ratio_score"] = (a * d) / (b * c)
    scored["log_odds_ratio_score"] = np.log(scored["odds_ratio_score"])
    scored["association_correction"] = HALDANE_CORRECTION
    return scored


def score_candidates_by_association(
    candidate_data: str | Path | pd.DataFrame,
) -> pd.DataFrame:
    """Score candidate supports using group-versus-rest association tables."""

    candidates = ensure_candidate_frame(candidate_data).copy()
    if not has_complete_support_matrix(candidates):
        raise ValueError(
            "Association scoring requires one support row per retained candidate "
            "and group. Complete the matrix during candidate mining."
        )
    candidates["group_id"] = candidates["group_id"].astype(int)
    candidates["candidate_key"] = candidates.apply(
        lambda row: f"{row['template']} | {tuple(row['activities'])}", axis=1
    )
    candidates["satisfied"] = candidates["satisfied_cases"].astype(float)
    candidates["group_total"] = candidates["total_cases"].astype(float)
    return _association_statistics(candidates)


def score_rules_by_association(
    rule_data: str | Path | pd.DataFrame,
) -> pd.DataFrame:
    """Score rule-occurrence data using occurrence-based contingency tables."""

    rules = prepare_rule_counts(rule_data)
    rules["group_id"] = rules["community_id"].astype(int)
    rules["candidate_key"] = rules["rule"]
    rules["satisfied"] = rules["count"].astype(float)
    rules["group_total"] = rules["community_total"].astype(float)
    return _association_statistics(rules)


def score_by_mutual_information(
    explanation_data: str | Path | pd.DataFrame,
) -> pd.DataFrame:
    """Return association statistics containing mutual-information scores."""

    return _score_association_input(explanation_data)


def score_by_odds_ratio(
    explanation_data: str | Path | pd.DataFrame,
) -> pd.DataFrame:
    """Return association statistics containing corrected odds ratios."""

    return _score_association_input(explanation_data)


def _score_association_input(
    explanation_data: str | Path | pd.DataFrame,
) -> pd.DataFrame:
    if isinstance(explanation_data, pd.DataFrame):
        columns = set(explanation_data.columns.str.strip().str.lower())
    else:
        columns = set(pd.read_csv(explanation_data, nrows=1).columns.str.strip().str.lower())

    if {"group_id", "support", "satisfied_cases", "total_cases"}.issubset(columns):
        return score_candidates_by_association(explanation_data)
    if {"community_id", "template", "activities"}.issubset(columns):
        return score_rules_by_association(explanation_data)
    raise ValueError("Association scoring expects a candidate table or rule-occurrence table.")


def _rank_association(
    scored: pd.DataFrame,
    score_column: str,
    top_k: int,
) -> pd.DataFrame:
    if "community_id" in scored.columns:
        return rank_scored_rules(scored, score_column, top_k)
    return select_redundancy_aware(
        scored,
        score_column,
        top_k,
        group_column="group_id",
        support_column="support",
    )


def explain_variants_by_mutual_information(
    explanation_data: str | Path | pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Return top-k candidates ranked by group-versus-rest mutual information."""

    return _rank_association(
        score_by_mutual_information(explanation_data),
        "mutual_information_score",
        top_k,
    )


def explain_variants_by_odds_ratio(
    explanation_data: str | Path | pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Return top-k candidates ranked by the Haldane-corrected odds ratio."""

    return _rank_association(
        score_by_odds_ratio(explanation_data),
        "odds_ratio_score",
        top_k,
    )
