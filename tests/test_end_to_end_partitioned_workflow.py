import importlib.util
import tempfile
import textwrap
import unittest
from pathlib import Path

import pandas as pd

from provex.data.logs import build_trace_table
from provex.explanation.workflow import (
    build_provex_run_from_traces,
    build_provex_run_from_xes,
    write_provex_artifacts,
)
from provex.partitioning import partition_from_column


PM4PY_AVAILABLE = importlib.util.find_spec("pm4py") is not None


class EndToEndPartitionedWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        events = pd.DataFrame(
            [
                {"case_id": "c1", "concept:name": "Case Opened", "time:timestamp": 1, "outcome": "approved"},
                {"case_id": "c1", "concept:name": "Review Request", "time:timestamp": 2, "outcome": "approved"},
                {"case_id": "c1", "concept:name": "Approve Request", "time:timestamp": 3, "outcome": "approved"},
                {"case_id": "c1", "concept:name": "Case Closed", "time:timestamp": 4, "outcome": "approved"},
                {"case_id": "c2", "concept:name": "Case Opened", "time:timestamp": 1, "outcome": "approved"},
                {"case_id": "c2", "concept:name": "Review Request", "time:timestamp": 2, "outcome": "approved"},
                {"case_id": "c2", "concept:name": "Approve Request", "time:timestamp": 3, "outcome": "approved"},
                {"case_id": "c2", "concept:name": "Case Closed", "time:timestamp": 4, "outcome": "approved"},
                {"case_id": "c3", "concept:name": "Case Opened", "time:timestamp": 1, "outcome": "rejected"},
                {"case_id": "c3", "concept:name": "Review Request", "time:timestamp": 2, "outcome": "rejected"},
                {"case_id": "c3", "concept:name": "Reject Request", "time:timestamp": 3, "outcome": "rejected"},
                {"case_id": "c3", "concept:name": "Case Closed", "time:timestamp": 4, "outcome": "rejected"},
            ]
        )
        self.traces = build_trace_table(events, trace_attribute_cols=["outcome"])
        self.partition = partition_from_column(self.traces, column="outcome")

    def test_build_provex_run_from_traces_mines_and_ranks_candidates(self) -> None:
        run = build_provex_run_from_traces(
            self.traces,
            self.partition,
            top_k=2,
            scorer="contrastive",
            templates=["Init", "End", "Response"],
            min_support=1.0,
            source_path="toy_partitioned_log",
        )

        self.assertEqual(run.scorer, "contrastive")
        self.assertFalse(run.explanations.empty)
        self.assertIn("contrastive_score", run.explanations.columns)
        self.assertIn("community_id", run.explanations.columns)
        self.assertGreater(run.graph.number_of_nodes(), 0)

    def test_build_provex_run_from_traces_supports_contrastive_mean(self) -> None:
        run = build_provex_run_from_traces(
            self.traces,
            self.partition,
            top_k=2,
            scorer="contrastive_mean",
            templates=["Init", "End", "Response"],
            min_support=1.0,
            source_path="toy_partitioned_log",
        )

        self.assertEqual(run.scorer, "contrastive_mean")
        self.assertFalse(run.explanations.empty)
        self.assertIn("contrastive_score", run.explanations.columns)
        self.assertTrue((run.explanations["comparison_aggregation"] == "mean").all())

    @unittest.skipUnless(PM4PY_AVAILABLE, "pm4py (xes extra) is not installed")
    def test_build_provex_run_from_xes_supports_partition_builder(self) -> None:
        xes_content = textwrap.dedent(
            """\
            <?xml version="1.0" encoding="UTF-8" ?>
            <log xes.version="1.0" xmlns="http://www.xes-standard.org/">
              <trace>
                <string key="concept:name" value="case-1"/>
                <string key="outcome" value="approved"/>
                <event>
                  <string key="concept:name" value="Case Opened"/>
                  <date key="time:timestamp" value="2024-01-01T10:00:00.000+00:00"/>
                </event>
                <event>
                  <string key="concept:name" value="Approve Request"/>
                  <date key="time:timestamp" value="2024-01-01T11:00:00.000+00:00"/>
                </event>
              </trace>
              <trace>
                <string key="concept:name" value="case-2"/>
                <string key="outcome" value="rejected"/>
                <event>
                  <string key="concept:name" value="Case Opened"/>
                  <date key="time:timestamp" value="2024-01-02T10:00:00.000+00:00"/>
                </event>
                <event>
                  <string key="concept:name" value="Reject Request"/>
                  <date key="time:timestamp" value="2024-01-02T11:00:00.000+00:00"/>
                </event>
              </trace>
            </log>
            """
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            xes_path = Path(tmpdir) / "tiny.xes"
            xes_path.write_text(xes_content, encoding="utf-8")

            run = build_provex_run_from_xes(
                xes_path,
                lambda traces: partition_from_column(traces, column="outcome"),
                top_k=1,
                scorer="contrastive",
                templates=["Init", "End"],
                min_support=1.0,
                trace_attribute_cols=["outcome"],
            )

        self.assertFalse(run.explanations.empty)
        self.assertEqual(run.source_path, xes_path)

    def test_partitioned_workflow_can_write_artifacts(self) -> None:
        run = build_provex_run_from_traces(
            self.traces,
            self.partition,
            top_k=2,
            scorer="contrastive",
            templates=["Init", "End", "Response"],
            min_support=1.0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = write_provex_artifacts(
                run,
                tmpdir,
                include_plot=False,
            )

            self.assertTrue(Path(outputs["csv"]).exists())
            self.assertTrue(Path(outputs["markdown"]).exists())
            markdown = Path(outputs["markdown"]).read_text(encoding="utf-8")
            self.assertIn("ProVEx Explanation Summary", markdown)


if __name__ == "__main__":
    unittest.main()
