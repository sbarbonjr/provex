"""Redundancy-aware selection for ranked explanation candidates."""

from __future__ import annotations

import ast
import math

import numpy as np
import pandas as pd


DEFAULT_MMR_LAMBDA = 0.80


def _activities_from_row(row: pd.Series) -> frozenset[str]:
    if "activities" in row.index:
        value = row["activities"]
        if isinstance(value, (tuple, list)):
            return frozenset(str(item) for item in value)
        if isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                parsed = value
            if isinstance(parsed, (tuple, list)):
                return frozenset(str(item) for item in parsed)
            return frozenset((str(parsed),))
    rule = str(row.get("rule", ""))
    _, _, serialized = rule.partition("|")
    try:
        parsed = ast.literal_eval(serialized.strip())
    except (SyntaxError, ValueError):
        parsed = serialized.strip()
    if isinstance(parsed, (tuple, list)):
        return frozenset(str(item) for item in parsed)
    return frozenset((str(parsed),)) if str(parsed) else frozenset()


def _template_from_row(row: pd.Series) -> str:
    if "template" in row.index:
        return str(row["template"])
    return str(row.get("rule", "")).partition("|")[0].strip()


def _candidate_key_from_row(row: pd.Series) -> str:
    if "candidate_key" in row.index:
        return str(row["candidate_key"])
    if "rule" in row.index:
        return str(row["rule"])
    return f"{_template_from_row(row)} | {tuple(sorted(_activities_from_row(row)))}"


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def _candidate_similarity(
    left: pd.Series,
    right: pd.Series,
    support_profiles: dict[str, np.ndarray],
) -> float:
    left_activities = _activities_from_row(left)
    right_activities = _activities_from_row(right)
    union = left_activities | right_activities
    activity_similarity = (
        len(left_activities & right_activities) / len(union) if union else 0.0
    )
    template_similarity = float(_template_from_row(left) == _template_from_row(right))
    profile_similarity = _cosine(
        support_profiles[_candidate_key_from_row(left)],
        support_profiles[_candidate_key_from_row(right)],
    )
    return float(
        0.50 * profile_similarity
        + 0.35 * activity_similarity
        + 0.15 * template_similarity
    )


def _precompute_similarities(
    frame: pd.DataFrame,
    support_profiles: dict[str, np.ndarray],
) -> dict[tuple[str, str], float]:
    """Compute each symmetric candidate similarity exactly once."""

    representative_rows = {
        str(row["_selection_candidate_key"]): row
        for _, row in frame.drop_duplicates(
            "_selection_candidate_key", keep="first"
        ).iterrows()
    }
    keys = list(representative_rows)
    similarities: dict[tuple[str, str], float] = {}
    for left_position, left_key in enumerate(keys):
        similarities[(left_key, left_key)] = 1.0
        for right_key in keys[left_position + 1 :]:
            similarity = _candidate_similarity(
                representative_rows[left_key],
                representative_rows[right_key],
                support_profiles,
            )
            similarities[(left_key, right_key)] = similarity
            similarities[(right_key, left_key)] = similarity
    return similarities


def select_redundancy_aware(
    scored: pd.DataFrame,
    score_column: str,
    top_k: int = 5,
    *,
    group_column: str,
    support_column: str,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
) -> pd.DataFrame:
    """Select up to ``top_k`` explanations per group by greedy MMR.

    Relevance is the within-group min--max-normalised ranking score.  Redundancy
    combines cosine similarity between complete cross-group support profiles
    (weight 0.50), Jaccard overlap between referenced activities (0.35), and
    equality of the declarative template (0.15).  At each step the candidate
    maximising ``lambda * relevance - (1-lambda) * max_similarity`` is retained.
    """

    if score_column not in scored.columns:
        raise ValueError(f"Missing score column: {score_column}")
    if group_column not in scored.columns:
        raise ValueError(f"Missing group column: {group_column}")
    if support_column not in scored.columns:
        raise ValueError(f"Missing support column: {support_column}")
    if top_k < 0:
        raise ValueError("`top_k` must be non-negative.")
    if not 0.0 <= mmr_lambda <= 1.0:
        raise ValueError("`mmr_lambda` must be between 0.0 and 1.0.")
    if scored.empty or top_k == 0:
        return scored.head(0).copy()

    frame = scored.copy()
    frame["_selection_candidate_key"] = frame.apply(_candidate_key_from_row, axis=1)
    group_values = sorted(frame[group_column].drop_duplicates().tolist())
    group_positions = {value: index for index, value in enumerate(group_values)}
    support_profiles: dict[str, np.ndarray] = {}
    for candidate_key, rows in frame.groupby("_selection_candidate_key", sort=False):
        profile = np.zeros(len(group_values), dtype=float)
        for row in rows.itertuples(index=False):
            group_value = getattr(row, group_column)
            profile[group_positions[group_value]] = float(getattr(row, support_column))
        support_profiles[str(candidate_key)] = profile
    similarities = _precompute_similarities(frame, support_profiles)

    selected_groups: list[pd.DataFrame] = []
    for _, group in frame.groupby(group_column, sort=True, dropna=False):
        if "eligible_for_group" in group.columns:
            group = group[group["eligible_for_group"].fillna(False).astype(bool)]
        if group.empty:
            continue
        ordered = group.sort_values(
            [score_column, support_column, "_selection_candidate_key"],
            ascending=[False, False, True],
            kind="stable",
        ).drop_duplicates("_selection_candidate_key", keep="first")
        scores = pd.to_numeric(ordered[score_column], errors="coerce").fillna(-math.inf)
        finite = scores.replace([-math.inf, math.inf], np.nan).dropna()
        if finite.empty or float(finite.max()) == float(finite.min()):
            relevance = pd.Series(1.0, index=ordered.index)
        else:
            clipped = scores.clip(lower=float(finite.min()), upper=float(finite.max()))
            relevance = (clipped - float(finite.min())) / float(finite.max() - finite.min())

        remaining = list(ordered.index)
        chosen: list[int] = []
        chosen_keys: list[str] = []
        audit: dict[int, tuple[float, float, float]] = {}
        while remaining and len(chosen) < top_k:
            best_index: int | None = None
            best_tuple: tuple[float, float, float, int] | None = None
            for position, index in enumerate(remaining):
                row = ordered.loc[index]
                candidate_key = str(row["_selection_candidate_key"])
                maximum_similarity = max(
                    (
                        similarities[(candidate_key, selected_key)]
                        for selected_key in chosen_keys
                    ),
                    default=0.0,
                )
                rel = float(relevance.loc[index])
                utility = mmr_lambda * rel - (1.0 - mmr_lambda) * maximum_similarity
                tie_break = (utility, rel, float(row[support_column]), -position)
                if best_tuple is None or tie_break > best_tuple:
                    best_tuple = tie_break
                    best_index = index
                    audit[index] = (rel, maximum_similarity, utility)
            assert best_index is not None
            chosen.append(best_index)
            chosen_keys.append(str(ordered.loc[best_index, "_selection_candidate_key"]))
            remaining.remove(best_index)

        selected = ordered.loc[chosen].copy()
        selected["relevance_normalized"] = [audit[index][0] for index in chosen]
        selected["redundancy_penalty"] = [audit[index][1] for index in chosen]
        selected["selection_utility"] = [audit[index][2] for index in chosen]
        selected["selection_rank"] = range(1, len(selected) + 1)
        selected["selection_strategy"] = "mmr_support_semantic"
        selected["mmr_lambda"] = mmr_lambda
        selected_groups.append(selected)

    if not selected_groups:
        return frame.head(0).drop(columns=["_selection_candidate_key"])
    return pd.concat(selected_groups, ignore_index=True).drop(
        columns=["_selection_candidate_key"]
    )
