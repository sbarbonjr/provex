"""Candidate-generation utilities."""

from provex.candidates.attributes import mine_attribute_candidates
from provex.candidates.base import candidates_to_rule_occurrences, ensure_candidate_frame
from provex.candidates.declare import mine_declare4py_candidates, mine_declare_candidates
from provex.candidates.pipeline import build_candidate_cache_key, mine_candidates
from provex.candidates.structural import mine_structural_candidates
from provex.candidates.support import (
    complete_candidate_supports,
    filter_candidate_universe,
    has_complete_support_matrix,
)
from provex.candidates.temporal import mine_temporal_candidates

__all__ = [
    "build_candidate_cache_key",
    "candidates_to_rule_occurrences",
    "complete_candidate_supports",
    "ensure_candidate_frame",
    "filter_candidate_universe",
    "has_complete_support_matrix",
    "mine_attribute_candidates",
    "mine_candidates",
    "mine_declare4py_candidates",
    "mine_declare_candidates",
    "mine_structural_candidates",
    "mine_temporal_candidates",
]
