"""Scoring helpers for ProVEx."""

from provex.scoring.association import (
    explain_variants_by_mutual_information,
    explain_variants_by_odds_ratio,
    score_by_mutual_information,
    score_by_odds_ratio,
    score_candidates_by_association,
    score_rules_by_association,
)
from provex.scoring.contrastive import (
    explain_variants_contrastively,
    score_candidates_contrastively,
    score_contrastively,
    score_rules_contrastively,
)
from provex.scoring.frequency import explain_variants_by_frequency, score_by_frequency
from provex.scoring.rules import explain_variants_by_rules, score_and_explain_variants
from provex.scoring.tfidf import explain_variants_by_tfidf, score_by_tfidf

__all__ = [
    "explain_variants_by_frequency",
    "explain_variants_by_mutual_information",
    "explain_variants_by_odds_ratio",
    "explain_variants_by_rules",
    "explain_variants_by_tfidf",
    "explain_variants_contrastively",
    "score_candidates_contrastively",
    "score_contrastively",
    "score_and_explain_variants",
    "score_by_frequency",
    "score_by_mutual_information",
    "score_by_odds_ratio",
    "score_candidates_by_association",
    "score_by_tfidf",
    "score_rules_contrastively",
    "score_rules_by_association",
]
