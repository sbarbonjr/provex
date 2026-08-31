import math
import unittest

import pandas as pd

from provex.scoring.association import (
    explain_variants_by_mutual_information,
    explain_variants_by_odds_ratio,
    score_candidates_by_association,
)
from provex.scoring.rules import score_and_explain_variants
from provex.explanation.workflow import build_provex_run_from_candidates


class AssociationScoringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = pd.DataFrame(
            [
                {"group_id": 0, "group_label": "target", "template": "End", "activities": ("A",), "support": 0.8, "satisfied_cases": 8, "total_cases": 10},
                {"group_id": 1, "group_label": "other", "template": "End", "activities": ("A",), "support": 0.2, "satisfied_cases": 2, "total_cases": 10},
                {"group_id": 0, "group_label": "target", "template": "Init", "activities": ("S",), "support": 1.0, "satisfied_cases": 10, "total_cases": 10},
                {"group_id": 1, "group_label": "other", "template": "Init", "activities": ("S",), "support": 1.0, "satisfied_cases": 10, "total_cases": 10},
            ]
        )

    def test_contingency_counts_and_odds_ratio_are_correct(self) -> None:
        scored = score_candidates_by_association(self.candidates)
        row = scored[(scored["group_id"] == 0) & (scored["template"] == "End")].iloc[0]

        self.assertEqual(float(row["target_satisfied"]), 8.0)
        self.assertEqual(float(row["target_not_satisfied"]), 2.0)
        self.assertEqual(float(row["rest_satisfied"]), 2.0)
        self.assertEqual(float(row["rest_not_satisfied"]), 8.0)
        self.assertAlmostEqual(float(row["odds_ratio_score"]), (8.5 * 8.5) / (2.5 * 2.5))
        self.assertAlmostEqual(float(row["log_odds_ratio_score"]), math.log((8.5 * 8.5) / (2.5 * 2.5)))

    def test_association_rankers_prefer_group_specific_candidate(self) -> None:
        ranked_mi = explain_variants_by_mutual_information(self.candidates, top_k=1)
        ranked_or = explain_variants_by_odds_ratio(self.candidates, top_k=1)

        self.assertEqual(set(ranked_mi["template"]), {"End"})
        target_odds = ranked_or[ranked_or["group_label"] == "target"]
        self.assertEqual(set(target_odds["template"]), {"End"})

    def test_rule_api_exposes_both_scorers(self) -> None:
        rules = pd.DataFrame(
            [
                {"community_id": 0, "template": "End", "activities": "['A']"},
                {"community_id": 0, "template": "End", "activities": "['A']"},
                {"community_id": 0, "template": "Init", "activities": "['S']"},
                {"community_id": 1, "template": "End", "activities": "['B']"},
                {"community_id": 1, "template": "Init", "activities": "['S']"},
            ]
        )

        for scorer in ("mutual_information", "odds_ratio"):
            ranked = score_and_explain_variants(rules, top_k=1, scorer=scorer)
            self.assertEqual(ranked["community_id"].nunique(), 2)

    def test_candidate_workflow_exposes_both_scorers(self) -> None:
        for scorer in ("mutual_information", "odds_ratio"):
            run = build_provex_run_from_candidates(
                self.candidates,
                top_k=1,
                scorer=scorer,
            )
            self.assertEqual(run.scorer, scorer)
            self.assertEqual(run.explanations["community_id"].nunique(), 2)
            self.assertEqual(len(run.explanations), 2)


if __name__ == "__main__":
    unittest.main()
