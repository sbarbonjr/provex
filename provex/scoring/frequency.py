"""Frequency-based baseline scoring for ProVEx rules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from provex.scoring.base import prepare_rule_counts, rank_scored_rules


def score_by_frequency(rule_data: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Score rules using raw within-community frequency."""

    scored = prepare_rule_counts(rule_data)
    scored["frequency_score"] = scored["count"]
    return scored


def explain_variants_by_frequency(
    rule_data: str | Path | pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Return the top-k frequency-ranked rules per community."""

    return rank_scored_rules(score_by_frequency(rule_data), "frequency_score", top_k)
