import importlib.util
import tempfile
import textwrap
import unittest
from pathlib import Path

import pandas as pd

from provex.data.logs import build_trace_table, load_xes_event_log
from provex.partitioning import (
    ExactVariantExtraction,
    Partition,
    extract_exact_variants_from_event_csv,
    extract_exact_variants_from_traces,
    partition_by_attribute,
    partition_by_exact_variant,
    partition_by_exact_variant_with_cutoff,
    partition_by_outcome,
    partition_from_column,
)


PM4PY_AVAILABLE = importlib.util.find_spec("pm4py") is not None


class PartitioningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = pd.DataFrame(
            [
                {
                    "case_id": "c1",
                    "concept:name": "Register",
                    "time:timestamp": "2024-01-01T10:00:00+00:00",
                    "channel": "web",
                    "approved": True,
                },
                {
                    "case_id": "c1",
                    "concept:name": "Approve",
                    "time:timestamp": "2024-01-01T11:00:00+00:00",
                    "channel": "web",
                    "approved": True,
                },
                {
                    "case_id": "c2",
                    "concept:name": "Register",
                    "time:timestamp": "2024-01-01T09:00:00+00:00",
                    "channel": "branch",
                    "approved": False,
                },
                {
                    "case_id": "c2",
                    "concept:name": "Reject",
                    "time:timestamp": "2024-01-01T12:00:00+00:00",
                    "channel": "branch",
                    "approved": False,
                },
                {
                    "case_id": "c3",
                    "concept:name": "Register",
                    "time:timestamp": "2024-01-02T09:00:00+00:00",
                    "channel": "web",
                    "approved": True,
                },
                {
                    "case_id": "c3",
                    "concept:name": "Approve",
                    "time:timestamp": "2024-01-02T12:00:00+00:00",
                    "channel": "web",
                    "approved": True,
                },
            ]
        )

    def test_build_trace_table_collapses_events_and_keeps_trace_attributes(self) -> None:
        trace_table = build_trace_table(
            self.events,
            trace_attribute_cols=["channel", "approved"],
        )

        self.assertEqual(list(trace_table["case_id"]), ["c1", "c2", "c3"])
        self.assertEqual(
            trace_table.loc[trace_table["case_id"] == "c1", "activities"].iloc[0],
            ("Register", "Approve"),
        )
        self.assertEqual(
            trace_table.loc[trace_table["case_id"] == "c2", "trace_length"].iloc[0],
            2,
        )
        self.assertEqual(
            trace_table.loc[trace_table["case_id"] == "c2", "channel"].iloc[0],
            "branch",
        )

    def test_exact_variant_partition_groups_identical_sequences(self) -> None:
        trace_table = build_trace_table(self.events)
        partition = partition_by_exact_variant(trace_table)

        self.assertEqual(partition.strategy, "exact_variant")
        self.assertEqual(partition.num_cases, 3)
        self.assertEqual(partition.num_groups, 2)
        labels = partition.labels_by_case()
        self.assertEqual(labels["c1"], "Register > Approve")
        self.assertEqual(labels["c3"], "Register > Approve")
        self.assertNotEqual(labels["c1"], labels["c2"])

    def test_attribute_partition_uses_trace_level_attribute(self) -> None:
        trace_table = build_trace_table(
            self.events,
            trace_attribute_cols=["channel"],
        )
        partition = partition_by_attribute(trace_table, attribute="channel")

        self.assertEqual(partition.strategy, "attribute")
        self.assertEqual(partition.num_groups, 2)
        counts = partition.group_sizes()
        self.assertEqual(counts["num_cases"].sum(), 3)
        self.assertIn("web", partition.assignments["group_label"].tolist())

    def test_exact_variant_partition_with_cutoff_keeps_top_variants_and_buckets_tail(self) -> None:
        trace_table = pd.DataFrame(
            {
                "case_id": ["c1", "c2", "c3", "c4", "c5"],
                "activities": [
                    ("A", "B"),
                    ("A", "B"),
                    ("A", "C"),
                    ("A", "D"),
                    ("A", "E"),
                ],
            }
        )

        partition = partition_by_exact_variant_with_cutoff(
            trace_table,
            top_k=1,
            min_cases=2,
        )

        self.assertEqual(partition.strategy, "exact_variant_cutoff")
        self.assertEqual(partition.num_groups, 2)
        labels = partition.labels_by_case()
        self.assertEqual(labels["c1"], "A > B")
        self.assertEqual(labels["c2"], "A > B")
        self.assertEqual(labels["c3"], "OTHER")
        self.assertEqual(partition.metadata["num_kept_variants"], 1)
        self.assertEqual(partition.metadata["other_cases"], 3)

    def test_exact_variant_partition_with_cutoff_can_drop_tail_instead_of_bucketing(self) -> None:
        trace_table = pd.DataFrame(
            {
                "case_id": ["c1", "c2", "c3", "c4", "c5"],
                "activities": [
                    ("A", "B"),
                    ("A", "B"),
                    ("A", "C"),
                    ("A", "D"),
                    ("A", "E"),
                ],
            }
        )

        partition = partition_by_exact_variant_with_cutoff(
            trace_table,
            top_k=1,
            min_cases=2,
            include_other=False,
        )

        self.assertEqual(partition.num_groups, 1)
        self.assertEqual(set(partition.assignments["case_id"]), {"c1", "c2"})
        self.assertEqual(partition.metadata["other_cases"], 0)
        self.assertFalse(partition.metadata["include_other"])

    def test_outcome_partition_supports_column_and_binary_labels(self) -> None:
        trace_table = build_trace_table(
            self.events,
            trace_attribute_cols=["approved"],
        )
        partition = partition_by_outcome(
            trace_table,
            outcome_col="approved",
            positive_label="approved",
            negative_label="not approved",
        )

        self.assertEqual(partition.strategy, "outcome")
        self.assertEqual(partition.num_groups, 2)
        labels = partition.labels_by_case()
        self.assertEqual(labels["c2"], "not approved")
        self.assertEqual(labels["c1"], "approved")

    def test_predefined_partition_supports_existing_group_column(self) -> None:
        trace_table = build_trace_table(self.events)
        trace_table["community_id"] = ["A", "B", "A"]

        partition = partition_from_column(trace_table, column="community_id")

        self.assertEqual(partition.strategy, "predefined")
        self.assertEqual(partition.num_groups, 2)
        self.assertEqual(partition.labels_by_case()["c1"], "A")

    def test_partition_csv_roundtrip_preserves_assignments(self) -> None:
        assignments = pd.DataFrame(
            {
                "case_id": ["c1", "c2"],
                "group_id": [0, 1],
                "group_label": ["alpha", "beta"],
            }
        )
        partition = Partition(assignments=assignments, strategy="test")

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = partition.to_csv(Path(tmpdir) / "partition.csv")
            restored = Partition.from_csv(output_path, strategy="test")

        self.assertEqual(
            restored.to_frame().to_dict(orient="records"),
            partition.to_frame().to_dict(orient="records"),
        )

    @unittest.skipUnless(PM4PY_AVAILABLE, "pm4py (xes extra) is not installed")
    def test_load_xes_event_log_reads_minimal_xes_file(self) -> None:
        xes_content = textwrap.dedent(
            """\
            <?xml version="1.0" encoding="UTF-8" ?>
            <log xes.version="1.0" xmlns="http://www.xes-standard.org/">
              <trace>
                <string key="concept:name" value="case-1"/>
                <event>
                  <string key="concept:name" value="Register"/>
                  <date key="time:timestamp" value="2024-01-01T10:00:00.000+00:00"/>
                </event>
                <event>
                  <string key="concept:name" value="Approve"/>
                  <date key="time:timestamp" value="2024-01-01T11:00:00.000+00:00"/>
                </event>
              </trace>
            </log>
            """
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            xes_path = Path(tmpdir) / "toy.xes"
            xes_path.write_text(xes_content, encoding="utf-8")
            events = load_xes_event_log(xes_path)

        self.assertFalse(events.empty)
        self.assertIn("case:concept:name", events.columns)
        self.assertIn("concept:name", events.columns)
        trace_table = build_trace_table(events)
        self.assertEqual(trace_table["activities"].iloc[0], ("Register", "Approve"))

    def test_extract_exact_variants_from_traces_returns_materialized_artifact(self) -> None:
        trace_table = build_trace_table(self.events, trace_attribute_cols=["channel"])

        extraction = extract_exact_variants_from_traces(
            trace_table,
            source_path="memory://toy",
            top_k=1,
            min_cases=2,
        )

        self.assertIsInstance(extraction, ExactVariantExtraction)
        self.assertEqual(extraction.partition.strategy, "exact_variant_cutoff")
        summary = extraction.summary_frame()
        self.assertIn("representative_trace", summary.columns)
        self.assertEqual(summary["num_cases"].sum(), 3)

    def test_extract_exact_variants_from_event_csv_writes_expected_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "events.csv"
            self.events.to_csv(input_path, index=False)

            extraction = extract_exact_variants_from_event_csv(
                input_path,
                trace_attribute_cols=["channel"],
                top_k=1,
                min_cases=2,
            )
            output_dir = Path(tmpdir) / "variants"
            outputs = extraction.write(output_dir)

            self.assertTrue(outputs["trace_table"].exists())
            self.assertTrue(outputs["variant_assignments"].exists())
            self.assertTrue(outputs["variant_summary"].exists())
            self.assertTrue(outputs["variant_metadata"].exists())
            summary = pd.read_csv(outputs["variant_summary"])
            self.assertIn("representative_trace", summary.columns)
            self.assertEqual(summary["num_cases"].sum(), 3)


if __name__ == "__main__":
    unittest.main()
