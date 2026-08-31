"""Public scoring API for rule-ranking strategies."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from provex.scoring.association import (
    explain_variants_by_mutual_information,
    explain_variants_by_odds_ratio,
)
from provex.scoring.contrastive import explain_variants_contrastively
from provex.scoring.frequency import explain_variants_by_frequency
from provex.scoring.tfidf import explain_variants_by_tfidf


def score_and_explain_variants(
    rule_data: str | Path | pd.DataFrame,
    top_k: int = 5,
    scorer: str = "tfidf",
) -> pd.DataFrame:
    """Rank rules per community with a selectable baseline scorer."""

    scorers = {
        "contrastive": explain_variants_contrastively,
        "contrastive_mean": lambda data, top_k=top_k: explain_variants_contrastively(
            data,
            top_k=top_k,
            comparison_aggregation="mean",
        ),
        "tfidf": explain_variants_by_tfidf,
        "frequency": explain_variants_by_frequency,
        "mutual_information": explain_variants_by_mutual_information,
        "odds_ratio": explain_variants_by_odds_ratio,
    }

    try:
        scorer_fn = scorers[scorer]
    except KeyError as exc:
        raise ValueError(
            f"Unknown scorer '{scorer}'. Available scorers: {sorted(scorers)}"
        ) from exc

    return scorer_fn(rule_data, top_k=top_k)


def explain_variants_by_rules(
    file_path: str | Path | pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Backward-compatible TF-IDF ranking entry point from the notebooks."""

    return explain_variants_by_tfidf(file_path, top_k=top_k)
