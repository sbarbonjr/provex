import csv
import json
import tempfile
import unittest
from pathlib import Path

import scripts.prepare_paper_data as prepare_paper_data


REPO_ROOT = Path(__file__).resolve().parents[1]


class DataProcedureSmokeTests(unittest.TestCase):
    def test_bpi_request_for_payment_csv_has_expected_shape(self) -> None:
        csv_path = (
            REPO_ROOT
            / "data"
            / "interim"
            / "bpi_challenge_2020_request_for_payment"
            / "request_for_payment_events.csv"
        )
        if not csv_path.exists():
            self.skipTest(f"Prepared external dataset not available: {csv_path}")

        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            first_row = next(reader)
            row_count = 1 + sum(1 for _ in reader)

        self.assertEqual(row_count, 36796)
        self.assertIn("case_id", first_row)
        self.assertIn("concept:name", first_row)
        self.assertEqual(
            first_row["concept:name"],
            "Request For Payment SUBMITTED by EMPLOYEE",
        )

    def test_order_management_flattened_csv_has_expected_shape(self) -> None:
        csv_path = (
            REPO_ROOT
            / "data"
            / "interim"
            / "order_management"
            / "order_management_flattened_order.csv"
        )
        if not csv_path.exists():
            self.skipTest(f"Prepared external dataset not available: {csv_path}")

        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            first_row = next(reader)
            row_count = 1 + sum(1 for _ in reader)

        self.assertEqual(row_count, 6566)
        self.assertEqual(first_row["concept:name"], "place order")
        self.assertEqual(first_row["case:ocel:type"], "orders")
        self.assertIn("case:concept:name", first_row)

    def test_manual_adjustment_spec_with_no_operations_copies_source_csv(self) -> None:
        original_repo_root = prepare_paper_data.REPO_ROOT
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_root = Path(tmpdir)
                source_csv = tmp_root / "data" / "interim" / "toy.csv"
                output_csv = tmp_root / "data" / "processed" / "toy_adjusted.csv"
                spec_path = tmp_root / "spec.json"

                source_csv.parent.mkdir(parents=True, exist_ok=True)
                source_csv.write_text("case_id,value\n1,a\n2,b\n", encoding="utf-8")
                spec_path.write_text(
                    json.dumps(
                        {
                            "source_csv": "data/interim/toy.csv",
                            "output_csv": "data/processed/toy_adjusted.csv",
                            "operations": [],
                        }
                    ),
                    encoding="utf-8",
                )

                prepare_paper_data.REPO_ROOT = tmp_root
                returned_path = prepare_paper_data.apply_manual_adjustment(spec_path)

                self.assertEqual(returned_path, output_csv)
                self.assertTrue(output_csv.exists())
                self.assertEqual(
                    source_csv.read_text(encoding="utf-8"),
                    output_csv.read_text(encoding="utf-8"),
                )
        finally:
            prepare_paper_data.REPO_ROOT = original_repo_root


if __name__ == "__main__":
    unittest.main()
