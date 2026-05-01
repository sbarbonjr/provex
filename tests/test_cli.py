import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = sys.executable


class CliTests(unittest.TestCase):
    def test_package_cli_run_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "artifacts"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "-m",
                    "provex.cli",
                    "run",
                    "--input",
                    "data/toy_rules.csv",
                    "--output-dir",
                    str(output_dir),
                    "--top-k",
                    "2",
                    "--scorer",
                    "tfidf",
                    "--skip-plot",
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertTrue((output_dir / "ranked_explanations.csv").exists())
            self.assertTrue((output_dir / "summary.md").exists())
            self.assertIn("Graph summary:", result.stdout)

    def test_package_cli_render_writes_requested_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "toy.html"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "-m",
                    "provex.cli",
                    "render",
                    "--input",
                    "data/toy_rules.csv",
                    "--output",
                    str(output_path),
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

            self.assertTrue(output_path.exists())
            self.assertIn("plotly", output_path.read_text(encoding="utf-8").lower())
            self.assertIn("[OK] Rendered", result.stdout)


if __name__ == "__main__":
    unittest.main()
