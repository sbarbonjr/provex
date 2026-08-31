import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = Path(sys.executable)


class RenderScriptTests(unittest.TestCase):
    def test_render_provex_script_creates_html_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "toy_provex.html"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "scripts/render_provex.py",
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
            html = output_path.read_text(encoding="utf-8")
            self.assertIn("plotly", html.lower())
            self.assertIn("[OK] Rendered", result.stdout)

    def test_render_provex_script_supports_compact_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "toy_provex_compact.html"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "scripts/render_provex.py",
                    "--input",
                    "data/toy_rules.csv",
                    "--output",
                    str(output_path),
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

            self.assertTrue(output_path.exists())
            html = output_path.read_text(encoding="utf-8")
            self.assertIn("plotly", html.lower())
            self.assertIn("View: compact", result.stdout)

    def test_render_provex_script_supports_compact_axes_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "toy_provex_compact_axes.html"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "scripts/render_provex.py",
                    "--input",
                    "data/toy_rules.csv",
                    "--output",
                    str(output_path),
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

            self.assertTrue(output_path.exists())
            html = output_path.read_text(encoding="utf-8")
            self.assertIn("Activity Frequency", html)
            self.assertIn("View: compact-axes", result.stdout)

    def test_render_provex_script_supports_figure_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "toy_provex.svg"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "scripts/render_provex.py",
                    "--input",
                    "data/toy_rules.csv",
                    "--output",
                    str(output_path),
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

            self.assertTrue(output_path.exists())
            self.assertIn("<svg", output_path.read_text(encoding="utf-8"))
            self.assertIn("View: figure", result.stdout)

    def test_render_vexg_wrapper_supports_figure_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "toy_vexg.svg"
            result = subprocess.run(
                [
                    str(PYTHON_BIN),
                    "scripts/render_vexg.py",
                    "--input",
                    "data/toy_rules.csv",
                    "--output",
                    str(output_path),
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

            self.assertTrue(output_path.exists())
            self.assertIn("<svg", output_path.read_text(encoding="utf-8"))
            self.assertIn("View: figure", result.stdout)


if __name__ == "__main__":
    unittest.main()
