"""TF-IDF baseline scoring extracted from the ProVEx notebooks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from provex.scoring.base import prepare_rule_counts, rank_scored_rules


def score_by_tfidf(rule_data: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Score rules using the notebook TF-IDF formulation."""

    scored = prepare_rule_counts(rule_data)
    scored["idf"] = np.log(
        (scored["num_communities"] + 1) / (scored["rule_document_frequency"] + 1)
    ) + 1
    scored["tfidf_score"] = scored["tf"] * scored["idf"]
    return scored


def explain_variants_by_tfidf(
    rule_data: str | Path | pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Return the top-k TF-IDF-ranked rules per community."""

    return rank_scored_rules(score_by_tfidf(rule_data), "tfidf_score", top_k)
