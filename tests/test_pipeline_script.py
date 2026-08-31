import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = Path(sys.executable)


class PipelineScriptTests(unittest.TestCase):
    def test_run_provex_pipeline_writes_report_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "artifacts"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "scripts/run_provex_pipeline.py",
                    "--input",
                    "data/toy_rules.csv",
                    "--output-dir",
                    str(output_dir),
                    "--top-k",
                    "2",
                    "--scorer",
                    "tfidf",
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            csv_path = output_dir / "ranked_explanations.csv"
            md_path = output_dir / "summary.md"
            html_path = output_dir / "provex.html"

            self.assertTrue(csv_path.exists())
            self.assertTrue(md_path.exists())
            self.assertTrue(html_path.exists())
            self.assertIn("[OK] Wrote", result.stdout)
            self.assertIn("ProVEx Explanation Summary", md_path.read_text(encoding="utf-8"))

    def test_run_provex_pipeline_supports_compact_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "artifacts"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "scripts/run_provex_pipeline.py",
                    "--input",
                    "data/toy_rules.csv",
                    "--output-dir",
                    str(output_dir),
                    "--top-k",
                    "2",
                    "--scorer",
                    "tfidf",
                    "--view",
                    "compact",
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            html_path = output_dir / "provex.html"
            self.assertTrue(html_path.exists())
            self.assertIn("View: compact", result.stdout)

    def test_run_provex_pipeline_supports_compact_axes_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "artifacts"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "scripts/run_provex_pipeline.py",
                    "--input",
                    "data/toy_rules.csv",
                    "--output-dir",
                    str(output_dir),
                    "--top-k",
                    "2",
                    "--scorer",
                    "tfidf",
                    "--view",
                    "compact-axes",
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            html_path = output_dir / "provex.html"
            self.assertTrue(html_path.exists())
            html = html_path.read_text(encoding="utf-8")
            self.assertIn("Activity Frequency", html)
            self.assertIn("View: compact-axes", result.stdout)

    def test_run_provex_pipeline_supports_figure_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "artifacts"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "scripts/run_provex_pipeline.py",
                    "--input",
                    "data/toy_rules.csv",
                    "--output-dir",
                    str(output_dir),
                    "--top-k",
                    "2",
                    "--scorer",
                    "tfidf",
                    "--view",
                    "figure",
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertTrue((output_dir / "provex.svg").exists())
            self.assertTrue((output_dir / "provex.png").exists())
            self.assertIn("View: figure", result.stdout)

    def test_run_vexg_pipeline_wrapper_writes_vexg_named_figure_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "artifacts"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "scripts/run_vexg_pipeline.py",
                    "--input",
                    "data/toy_rules.csv",
                    "--output-dir",
                    str(output_dir),
                    "--top-k",
                    "2",
                    "--scorer",
                    "tfidf",
                    "--view",
                    "figure",
                    "--title",
                    "VExG",
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertTrue((output_dir / "vexg.svg").exists())
            self.assertTrue((output_dir / "vexg.png").exists())
            self.assertIn("View: figure", result.stdout)


if __name__ == "__main__":
    unittest.main()
