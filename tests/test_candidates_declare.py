import unittest

import pandas as pd

from provex.candidates import candidates_to_rule_occurrences, mine_declare_candidates
from provex.data.logs import build_trace_table
from provex.partitioning import partition_by_exact_variant, partition_from_column


class DeclareCandidateTests(unittest.TestCase):
    def setUp(self) -> None:
        events = pd.DataFrame(
            [
                {"case_id": "c1", "concept:name": "Start", "time:timestamp": 1, "outcome": "ok"},
                {"case_id": "c1", "concept:name": "Review", "time:timestamp": 2, "outcome": "ok"},
                {"case_id": "c1", "concept:name": "Approve", "time:timestamp": 3, "outcome": "ok"},
                {"case_id": "c2", "concept:name": "Start", "time:timestamp": 1, "outcome": "ok"},
                {"case_id": "c2", "concept:name": "Review", "time:timestamp": 2, "outcome": "ok"},
                {"case_id": "c2", "concept:name": "Approve", "time:timestamp": 3, "outcome": "ok"},
                {"case_id": "c3", "concept:name": "Start", "time:timestamp": 1, "outcome": "ko"},
                {"case_id": "c3", "concept:name": "Review", "time:timestamp": 2, "outcome": "ko"},
                {"case_id": "c3", "concept:name": "Reject", "time:timestamp": 3, "outcome": "ko"},
            ]
        )
        self.traces = build_trace_table(events, trace_attribute_cols=["outcome"])
        self.outcome_partition = partition_from_column(self.traces, column="outcome")

    def test_mine_declare_candidates_returns_group_supports(self) -> None:
        candidates = mine_declare_candidates(
            self.traces,
            self.outcome_partition,
            templates=["Init", "End", "Response", "Chain Response"],
            min_support=1.0,
        )

        self.assertFalse(candidates.empty)
        self.assertIn("support", candidates.columns)
        self.assertIn("candidate_family", candidates.columns)

        approve_end = candidates[
            (candidates["group_label"] == "ok")
            & (candidates["template"] == "End")
            & (candidates["activities"] == ("Approve",))
        ]
        self.assertEqual(len(approve_end), 1)
        self.assertEqual(float(approve_end["support"].iloc[0]), 1.0)

        reject_end = candidates[
            (candidates["group_label"] == "ko")
            & (candidates["template"] == "End")
            & (candidates["activities"] == ("Reject",))
        ]
        self.assertEqual(len(reject_end), 1)
        self.assertEqual(int(reject_end["satisfied_cases"].iloc[0]), 1)

    def test_exact_variant_partition_can_be_mined_directly(self) -> None:
        partition = partition_by_exact_variant(self.traces)
        candidates = mine_declare_candidates(
            self.traces,
            partition,
            templates=["Init", "End"],
            min_support=1.0,
        )

        self.assertEqual(candidates["group_id"].nunique(), 2)
        self.assertTrue((candidates["template"] == "Init").any())

    def test_candidates_can_be_converted_to_current_rule_occurrences(self) -> None:
        candidates = mine_declare_candidates(
            self.traces,
            self.outcome_partition,
            templates=["Init", "End"],
            min_support=1.0,
        )
        rule_rows = candidates_to_rule_occurrences(candidates)

        self.assertEqual(set(rule_rows.columns), {"community_id", "template", "activities"})
        self.assertGreater(len(rule_rows), 0)
        self.assertIn("['Start']", rule_rows["activities"].tolist())

    def test_declare4py_backend_can_mine_supported_templates(self) -> None:
        try:
            import Declare4Py  # noqa: F401
        except ImportError:
            self.skipTest("Declare4Py is not installed")

        candidates = mine_declare_candidates(
            self.traces,
            self.outcome_partition,
            templates=["Init", "End", "Response", "Precedence"],
            min_support=1.0,
            backend="declare4py",
        )

        self.assertFalse(candidates.empty)
        self.assertTrue((candidates["candidate_family"] == "declare").all())
        self.assertIn("mining_backend", candidates.columns)
        self.assertTrue((candidates["mining_backend"] == "declare4py").all())
        self.assertTrue((candidates["template"] == "Init").any())
        self.assertTrue((candidates["template"] == "End").any())

    def test_declare4py_backend_toy_groups_expose_clear_init_and_end_rules(self) -> None:
        try:
            import Declare4Py  # noqa: F401
        except ImportError:
            self.skipTest("Declare4Py is not installed")

        candidates = mine_declare_candidates(
            self.traces,
            self.outcome_partition,
            templates=["Init", "End", "Response"],
            min_support=1.0,
            backend="declare4py",
        )

        ok_init = candidates[
            (candidates["group_label"] == "ok")
            & (candidates["template"] == "Init")
            & (candidates["activities"] == ("Start",))
        ]
        ko_end = candidates[
            (candidates["group_label"] == "ko")
            & (candidates["template"] == "End")
            & (candidates["activities"] == ("Reject",))
        ]

        self.assertEqual(len(ok_init), 1)
        self.assertEqual(len(ko_end), 1)
        self.assertEqual(float(ok_init["support"].iloc[0]), 1.0)
        self.assertEqual(float(ko_end["support"].iloc[0]), 1.0)


if __name__ == "__main__":
    unittest.main()
