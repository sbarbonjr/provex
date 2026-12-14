import tempfile
import unittest
from pathlib import Path

from provex.explanation.workflow import (
    build_provex_run,
    summarize_graph,
    write_provex_artifacts,
    write_vexg_artifacts,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class ExplanationWorkflowTests(unittest.TestCase):
    def test_build_provex_run_returns_core_pipeline_outputs(self) -> None:
        run = build_provex_run(
            REPO_ROOT / "data" / "toy_rules.csv",
            top_k=2,
            scorer="tfidf",
        )

        self.assertEqual(run.scorer, "tfidf")
        self.assertEqual(run.top_k, 2)
        self.assertFalse(run.explanations.empty)
        self.assertGreater(run.graph.number_of_nodes(), 0)
        self.assertIn(0, run.activity_frequency_by_variant)

    def test_summarize_graph_returns_expected_counts(self) -> None:
        run = build_provex_run(
            REPO_ROOT / "data" / "toy_rules.csv",
            top_k=2,
            scorer="tfidf",
        )
        summary = summarize_graph(run.graph)

        self.assertEqual(summary["activities"], 5)
        self.assertEqual(summary["constraints"], 6)
        self.assertEqual(summary["edges"], 12)

    def test_write_provex_artifacts_can_skip_plot(self) -> None:
        run = build_provex_run(
            REPO_ROOT / "data" / "toy_rules.csv",
            top_k=2,
            scorer="tfidf",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = write_provex_artifacts(run, tmpdir, include_plot=False)

            self.assertTrue(Path(outputs["csv"]).exists())
            self.assertTrue(Path(outputs["markdown"]).exists())
            self.assertNotIn("html", outputs)

    def test_write_provex_artifacts_supports_figure_view(self) -> None:
        run = build_provex_run(
            REPO_ROOT / "data" / "toy_rules.csv",
            top_k=2,
            scorer="tfidf",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = write_provex_artifacts(run, tmpdir, plot_view="figure")

            self.assertTrue(Path(outputs["csv"]).exists())
            self.assertTrue(Path(outputs["markdown"]).exists())
            self.assertTrue(Path(outputs["svg"]).exists())
            self.assertTrue(Path(outputs["png"]).exists())
            self.assertNotIn("html", outputs)

    def test_figure_view_writes_only_provex_named_outputs(self) -> None:
        run = build_provex_run(
            REPO_ROOT / "data" / "toy_rules.csv",
            top_k=2,
            scorer="tfidf",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = write_provex_artifacts(run, tmpdir, plot_view="figure")

            self.assertEqual(Path(outputs["svg"]).name, "provex.svg")
            self.assertEqual(Path(outputs["png"]).name, "provex.png")
            self.assertFalse(any(Path(tmpdir).glob("vexg.*")))

    def test_write_vexg_artifacts_alias_is_deprecated(self) -> None:
        run = build_provex_run(
            REPO_ROOT / "data" / "toy_rules.csv",
            top_k=2,
            scorer="tfidf",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertWarns(DeprecationWarning):
                outputs = write_vexg_artifacts(run, tmpdir, plot_view="figure")

            self.assertEqual(Path(outputs["svg"]).name, "provex.svg")
            self.assertTrue(Path(outputs["png"]).exists())

if __name__ == "__main__":
    unittest.main()
