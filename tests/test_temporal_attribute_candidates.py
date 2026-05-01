import tempfile
import unittest
from pathlib import Path

import pandas as pd

from provex.candidates import mine_attribute_candidates, mine_candidates, mine_temporal_candidates
from provex.data.logs import build_trace_table
from provex.partitioning import partition_from_column


class TemporalAndAttributeCandidateTests(unittest.TestCase):
    def setUp(self) -> None:
        events = pd.DataFrame(
            [
                {"case_id": "c1", "concept:name": "A", "time:timestamp": 0, "group": "g1", "channel": "web", "amount": 100},
                {"case_id": "c1", "concept:name": "B", "time:timestamp": 10, "group": "g1", "channel": "web", "amount": 100},
                {"case_id": "c1", "concept:name": "C", "time:timestamp": 20, "group": "g1", "channel": "web", "amount": 100},
                {"case_id": "c2", "concept:name": "A", "time:timestamp": 0, "group": "g1", "channel": "web", "amount": 120},
                {"case_id": "c2", "concept:name": "B", "time:timestamp": 12, "group": "g1", "channel": "web", "amount": 120},
                {"case_id": "c2", "concept:name": "C", "time:timestamp": 24, "group": "g1", "channel": "web", "amount": 120},
                {"case_id": "c3", "concept:name": "A", "time:timestamp": 0, "group": "g2", "channel": "branch", "amount": 900},
                {"case_id": "c3", "concept:name": "B", "time:timestamp": 50, "group": "g2", "channel": "branch", "amount": 900},
                {"case_id": "c3", "concept:name": "C", "time:timestamp": 100, "group": "g2", "channel": "branch", "amount": 900},
                {"case_id": "c4", "concept:name": "A", "time:timestamp": 0, "group": "g2", "channel": "branch", "amount": 950},
                {"case_id": "c4", "concept:name": "B", "time:timestamp": 60, "group": "g2", "channel": "branch", "amount": 950},
                {"case_id": "c4", "concept:name": "C", "time:timestamp": 120, "group": "g2", "channel": "branch", "amount": 950},
            ]
        )
        self.traces = build_trace_table(events, trace_attribute_cols=["group", "channel", "amount"])
        self.partition = partition_from_column(self.traces, column="group")

    def test_build_trace_table_adds_temporal_trace_features(self) -> None:
        self.assertIn("event_timestamps", self.traces.columns)
        self.assertIn("case_duration_seconds", self.traces.columns)
        self.assertIn("mean_inter_event_seconds", self.traces.columns)
        self.assertEqual(float(self.traces.loc[self.traces["case_id"] == "c1", "case_duration_seconds"].iloc[0]), 20.0)

    def test_mine_temporal_candidates_returns_duration_and_delay_patterns(self) -> None:
        candidates = mine_temporal_candidates(
            self.traces,
            self.partition,
            templates=["Long Case Duration", "Long Directly-Follows Delay"],
            min_support=0.5,
            min_pair_observations=2,
        )

        self.assertFalse(candidates.empty)
        self.assertTrue((candidates["candidate_family"] == "temporal").all())
        self.assertIn("Long Case Duration", set(candidates["template"]))
        self.assertIn("Long Directly-Follows Delay", set(candidates["template"]))

    def test_mine_attribute_candidates_returns_categorical_and_numeric_patterns(self) -> None:
        candidates = mine_attribute_candidates(
            self.traces,
            self.partition,
            attribute_columns=["channel", "amount"],
            templates=["Attribute Equals", "High Attribute"],
            min_support=0.5,
        )

        self.assertFalse(candidates.empty)
        self.assertTrue((candidates["candidate_family"] == "attributes").all())
        self.assertIn("Attribute Equals", set(candidates["template"]))
        self.assertIn("High Attribute", set(candidates["template"]))

    def test_mine_candidates_can_combine_all_families(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            candidates = mine_candidates(
                self.traces,
                self.partition,
                candidate_families=("declare", "structural", "temporal", "attributes"),
                templates=["Init"],
                structural_templates=["Directly Follows"],
                temporal_templates=["Long Case Duration"],
                attribute_templates=["Attribute Equals"],
                attribute_columns=["channel"],
                min_support=0.5,
                cache_dir=tmpdir,
                cache_key="all-families",
            )

            self.assertTrue((Path(tmpdir) / "all-families.csv").exists())
            self.assertIn("declare", set(candidates["candidate_family"]))
            self.assertIn("structural", set(candidates["candidate_family"]))
            self.assertIn("temporal", set(candidates["candidate_family"]))
            self.assertIn("attributes", set(candidates["candidate_family"]))


if __name__ == "__main__":
    unittest.main()
