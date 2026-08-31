import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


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

    def test_event_log_cli_supports_attribute_partitions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            input_path = tmp_root / "events.csv"
            output_dir = tmp_root / "artifacts"
            pd.DataFrame(
                [
                    {"case_id": "a1", "activity": "Open", "timestamp": "2026-01-01T00:00:00Z", "cohort": "fast"},
                    {"case_id": "a1", "activity": "Approve", "timestamp": "2026-01-01T00:01:00Z", "cohort": "fast"},
                    {"case_id": "a2", "activity": "Open", "timestamp": "2026-01-01T00:00:00Z", "cohort": "fast"},
                    {"case_id": "a2", "activity": "Approve", "timestamp": "2026-01-01T00:02:00Z", "cohort": "fast"},
                    {"case_id": "b1", "activity": "Open", "timestamp": "2026-01-01T00:00:00Z", "cohort": "review"},
                    {"case_id": "b1", "activity": "Review", "timestamp": "2026-01-01T00:10:00Z", "cohort": "review"},
                    {"case_id": "b2", "activity": "Open", "timestamp": "2026-01-01T00:00:00Z", "cohort": "review"},
                    {"case_id": "b2", "activity": "Review", "timestamp": "2026-01-01T00:12:00Z", "cohort": "review"},
                ]
            ).to_csv(input_path, index=False)

            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "-m",
                    "provex.cli",
                    "event-log",
                    "--input",
                    str(input_path),
                    "--partition",
                    "attribute",
                    "--group-column",
                    "cohort",
                    "--candidate-family",
                    "structural",
                    "--output-dir",
                    str(output_dir),
                    "--skip-plot",
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertTrue((output_dir / "ranked_explanations.csv").exists())
            self.assertIn("2 groups", result.stdout)


if __name__ == "__main__":
    unittest.main()
