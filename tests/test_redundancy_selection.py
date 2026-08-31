import unittest

import pandas as pd

from provex.scoring.selection import select_redundancy_aware


class RedundancyAwareSelectionTests(unittest.TestCase):
    def test_mmr_prefers_a_diverse_second_explanation(self) -> None:
        scored = pd.DataFrame(
            [
                {"group_id": 0, "candidate_key": "r1", "template": "Response", "activities": ("A", "B"), "support": 1.0, "score": 1.00},
                {"group_id": 0, "candidate_key": "r2", "template": "Response", "activities": ("A", "B"), "support": 0.9, "score": 0.95},
                {"group_id": 0, "candidate_key": "r3", "template": "End", "activities": ("C",), "support": 0.8, "score": 0.90},
                {"group_id": 0, "candidate_key": "r4", "template": "Init", "activities": ("D",), "support": 0.1, "score": 0.00},
                {"group_id": 1, "candidate_key": "r1", "template": "Response", "activities": ("A", "B"), "support": 0.1, "score": 0.00},
                {"group_id": 1, "candidate_key": "r2", "template": "Response", "activities": ("A", "B"), "support": 0.09, "score": 0.00},
                {"group_id": 1, "candidate_key": "r3", "template": "End", "activities": ("C",), "support": 0.8, "score": 0.00},
                {"group_id": 1, "candidate_key": "r4", "template": "Init", "activities": ("D",), "support": 0.1, "score": 0.00},
            ]
        )

        selected = select_redundancy_aware(
            scored,
            "score",
            top_k=2,
            group_column="group_id",
            support_column="support",
        )
        target = selected[selected["group_id"] == 0]

        self.assertEqual(list(target["candidate_key"]), ["r1", "r3"])
        self.assertEqual(set(target["selection_strategy"]), {"mmr_support_semantic"})
        self.assertGreater(float(target.iloc[1]["redundancy_penalty"]), 0.0)

    def test_complete_support_rows_can_be_ineligible_for_selection(self) -> None:
        scored = pd.DataFrame(
            [
                {"group_id": 0, "candidate_key": "eligible", "template": "End", "activities": ("A",), "support": 0.8, "score": 0.8, "eligible_for_group": True},
                {"group_id": 0, "candidate_key": "comparison-only", "template": "End", "activities": ("B",), "support": 0.2, "score": 1.0, "eligible_for_group": False},
                {"group_id": 1, "candidate_key": "eligible", "template": "End", "activities": ("A",), "support": 0.1, "score": 0.1, "eligible_for_group": False},
                {"group_id": 1, "candidate_key": "comparison-only", "template": "End", "activities": ("B",), "support": 0.9, "score": 0.9, "eligible_for_group": True},
            ]
        )

        selected = select_redundancy_aware(
            scored,
            "score",
            top_k=1,
            group_column="group_id",
            support_column="support",
        )

        self.assertEqual(
            dict(zip(selected["group_id"], selected["candidate_key"])),
            {0: "eligible", 1: "comparison-only"},
        )


if __name__ == "__main__":
    unittest.main()
