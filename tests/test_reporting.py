import tempfile
import unittest
from pathlib import Path

import pandas as pd

from provex.reporting.summaries import summarize_explanations_markdown
from provex.reporting.tables import export_ranked_explanations_csv, format_ranked_explanations_table


class ReportingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.explanations = pd.DataFrame(
            [
                {
                    "community_id": 0,
                    "rule": "Response | ['A', 'B']",
                    "count": 2,
                    "tf": 0.66,
                    "idf": 1.28,
                    "tfidf_score": 0.84,
                },
                {
                    "community_id": 1,
                    "rule": "Chain Response | ['D', 'E']",
                    "count": 2,
                    "tf": 1.00,
                    "idf": 1.69,
                    "tfidf_score": 1.69,
                },
            ]
        )

    def test_format_ranked_explanations_table_keeps_visible_columns(self) -> None:
        table = format_ranked_explanations_table(self.explanations)
        self.assertEqual(
            list(table.columns),
            ["community_id", "rule", "count", "tf", "idf", "tfidf_score"],
        )

    def test_export_ranked_explanations_csv_writes_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "ranked.csv"
            returned_path = export_ranked_explanations_csv(self.explanations, output_path)
            self.assertEqual(returned_path, output_path)
            self.assertTrue(output_path.exists())
            content = output_path.read_text(encoding="utf-8")
            self.assertIn("community_id,rule,count,tf,idf,tfidf_score", content)

    def test_summarize_explanations_markdown_contains_expected_sections(self) -> None:
        markdown = summarize_explanations_markdown(
            self.explanations,
            scorer="tfidf",
            top_k=2,
            source_path="data/toy_rules.csv",
        )
        self.assertIn("# ProVEx Explanation Summary", markdown)
        self.assertIn("## Per-Community Top Rules", markdown)
        self.assertIn("### Variant 1", markdown)
        self.assertIn("| Variant | Ranked rules |", markdown)
        self.assertIn("`Response | ['A', 'B']`", markdown)


if __name__ == "__main__":
    unittest.main()
