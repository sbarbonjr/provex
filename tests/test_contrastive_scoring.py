import unittest

import pandas as pd

from provex.candidates import mine_declare_candidates
from provex.data.logs import build_trace_table
from provex.partitioning import partition_from_column
from provex.scoring.contrastive import (
    explain_variants_contrastively,
    score_candidates_contrastively,
)


class ContrastiveScoringTests(unittest.TestCase):
    def setUp(self) -> None:
        events = pd.DataFrame(
            [
                {"case_id": "c1", "concept:name": "Start", "time:timestamp": 1, "outcome": "approved"},
                {"case_id": "c1", "concept:name": "Review", "time:timestamp": 2, "outcome": "approved"},
                {"case_id": "c1", "concept:name": "Approve", "time:timestamp": 3, "outcome": "approved"},
                {"case_id": "c2", "concept:name": "Start", "time:timestamp": 1, "outcome": "approved"},
                {"case_id": "c2", "concept:name": "Review", "time:timestamp": 2, "outcome": "approved"},
                {"case_id": "c2", "concept:name": "Approve", "time:timestamp": 3, "outcome": "approved"},
                {"case_id": "c3", "concept:name": "Start", "time:timestamp": 1, "outcome": "rejected"},
                {"case_id": "c3", "concept:name": "Review", "time:timestamp": 2, "outcome": "rejected"},
                {"case_id": "c3", "concept:name": "Reject", "time:timestamp": 3, "outcome": "rejected"},
            ]
        )
        traces = build_trace_table(events, trace_attribute_cols=["outcome"])
        partition = partition_from_column(traces, column="outcome")
        self.candidates = mine_declare_candidates(
            traces,
            partition,
            templates=["Init", "End", "Response"],
            min_support=1.0,
        )

    def test_score_candidates_contrastively_prefers_group_specific_patterns(self) -> None:
        scored = score_candidates_contrastively(self.candidates)

        approve_end = scored[
            (scored["group_label"] == "approved")
            & (scored["template"] == "End")
            & (scored["activities"] == ("Approve",))
        ]
        review_init = scored[
            (scored["template"] == "Init")
            & (scored["activities"] == ("Start",))
        ]

        self.assertEqual(len(approve_end), 1)
        self.assertEqual(float(approve_end["comparison_support"].iloc[0]), 0.0)
        self.assertGreater(
            float(approve_end["contrastive_score"].iloc[0]),
            float(review_init["contrastive_score"].max()),
        )

    def test_explain_variants_contrastively_keeps_top_k_per_group_for_candidates(self) -> None:
        ranked = explain_variants_contrastively(self.candidates, top_k=1)

        self.assertEqual(ranked["group_id"].nunique(), 2)
        self.assertEqual(len(ranked), 2)
        self.assertIn("contrastive_score", ranked.columns)

    def test_mean_and_max_aggregation_diverge_when_one_other_group_matches_strongly(self) -> None:
        candidates = pd.DataFrame(
            [
                {
                    "group_id": 0,
                    "group_label": "g0",
                    "template": "Response",
                    "activities": ("A", "B"),
                    "support": 1.0,
                    "satisfied_cases": 10,
                    "total_cases": 10,
                },
                {
                    "group_id": 1,
                    "group_label": "g1",
                    "template": "Response",
                    "activities": ("A", "B"),
                    "support": 0.8,
                    "satisfied_cases": 8,
                    "total_cases": 10,
                },
                {
                    "group_id": 2,
                    "group_label": "g2",
                    "template": "Response",
                    "activities": ("A", "B"),
                    "support": 0.0,
                    "satisfied_cases": 0,
                    "total_cases": 10,
                },
            ]
        )

        scored_max = score_candidates_contrastively(candidates, comparison_aggregation="max")
        scored_mean = score_candidates_contrastively(candidates, comparison_aggregation="mean")

        rule_max = scored_max[scored_max["group_id"] == 0].iloc[0]
        rule_mean = scored_mean[scored_mean["group_id"] == 0].iloc[0]

        self.assertAlmostEqual(float(rule_max["comparison_support"]), 0.8)
        self.assertAlmostEqual(float(rule_mean["comparison_support"]), 0.4)
        self.assertAlmostEqual(float(rule_max["support_gap"]), 0.2)
        self.assertAlmostEqual(float(rule_mean["support_gap"]), 0.6)
        self.assertLess(float(rule_max["contrastive_score"]), float(rule_mean["contrastive_score"]))
        self.assertEqual(rule_max["comparison_aggregation"], "max")
        self.assertEqual(rule_mean["comparison_aggregation"], "mean")

    def test_incomplete_candidate_matrix_is_rejected(self) -> None:
        incomplete = pd.DataFrame(
            [
                {
                    "group_id": 0,
                    "group_label": "g0",
                    "template": "End",
                    "activities": ("A",),
                    "support": 1.0,
                    "satisfied_cases": 2,
                    "total_cases": 2,
                },
                {
                    "group_id": 1,
                    "group_label": "g1",
                    "template": "End",
                    "activities": ("B",),
                    "support": 1.0,
                    "satisfied_cases": 2,
                    "total_cases": 2,
                },
            ]
        )

        with self.assertRaisesRegex(ValueError, "one support row"):
            score_candidates_contrastively(incomplete)


if __name__ == "__main__":
    unittest.main()
