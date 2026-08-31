import tempfile
import unittest
from pathlib import Path

import pandas as pd

from provex.candidates import mine_candidates
from provex.candidates.structural import mine_structural_candidates
from provex.data.logs import build_trace_table
from provex.partitioning import partition_by_trace_clustering, partition_from_column


class StructuralCandidateTests(unittest.TestCase):
    def setUp(self) -> None:
        events = pd.DataFrame(
            [
                {"case_id": "c1", "concept:name": "A", "time:timestamp": 1, "group": "g1"},
                {"case_id": "c1", "concept:name": "B", "time:timestamp": 2, "group": "g1"},
                {"case_id": "c1", "concept:name": "B", "time:timestamp": 3, "group": "g1"},
                {"case_id": "c2", "concept:name": "A", "time:timestamp": 1, "group": "g1"},
                {"case_id": "c2", "concept:name": "B", "time:timestamp": 2, "group": "g1"},
                {"case_id": "c3", "concept:name": "A", "time:timestamp": 1, "group": "g2"},
                {"case_id": "c3", "concept:name": "C", "time:timestamp": 2, "group": "g2"},
            ]
        )
        self.traces = build_trace_table(events, trace_attribute_cols=["group"])
        self.partition = partition_from_column(self.traces, column="group")

    def test_mine_structural_candidates_returns_structural_patterns(self) -> None:
        candidates = mine_structural_candidates(
            self.traces,
            self.partition,
            templates=["Directly Follows", "Repeated Activity"],
            min_support=0.5,
        )

        self.assertFalse(candidates.empty)
        self.assertTrue((candidates["candidate_family"] == "structural").all())
        directly_follows = candidates[
            (candidates["group_label"] == "g1")
            & (candidates["template"] == "Directly Follows")
            & (candidates["activities"] == ("A", "B"))
        ]
        self.assertEqual(len(directly_follows), 1)

    def test_retained_candidate_has_measured_support_in_every_group(self) -> None:
        candidates = mine_structural_candidates(
            self.traces,
            self.partition,
            templates=["Directly Follows"],
            min_support=0.75,
        )

        a_to_b = candidates[
            (candidates["template"] == "Directly Follows")
            & (candidates["activities"] == ("A", "B"))
        ].sort_values("group_label")
        self.assertEqual(list(a_to_b["group_label"]), ["g1", "g2"])
        self.assertEqual(list(a_to_b["satisfied_cases"]), [2, 0])
        self.assertEqual(list(a_to_b["support"]), [1.0, 0.0])
        self.assertEqual(list(a_to_b["eligible_for_group"]), [True, False])

    def test_mine_candidates_can_combine_families_and_cache_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            first = mine_candidates(
                self.traces,
                self.partition,
                candidate_families=("declare", "structural"),
                templates=["Init", "End"],
                structural_templates=["Directly Follows"],
                min_support=0.5,
                cache_dir=tmpdir,
                cache_key="toy-cache",
            )
            second = mine_candidates(
                self.traces,
                self.partition,
                candidate_families=("declare", "structural"),
                templates=["Init", "End"],
                structural_templates=["Directly Follows"],
                min_support=0.5,
                cache_dir=tmpdir,
                cache_key="toy-cache",
            )

            self.assertTrue((Path(tmpdir) / "toy-cache.csv").exists())
            self.assertEqual(len(first), len(second))
            self.assertIn("structural", set(first["candidate_family"]))
            self.assertIn("declare", set(first["candidate_family"]))

    def test_partition_by_trace_clustering_creates_cluster_partition(self) -> None:
        partition = partition_by_trace_clustering(self.traces, n_clusters=2, random_state=7)

        self.assertEqual(partition.strategy, "trace_clustering")
        self.assertEqual(partition.num_groups, 2)
        self.assertIn("feature_type", partition.metadata)


if __name__ == "__main__":
    unittest.main()
