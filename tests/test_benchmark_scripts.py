import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import scripts.generate_synthetic_log as synthetic_log
import scripts.prepare_benchmark_data as prepare_benchmark_data
from provex.data.logs import load_xes_event_log


PM4PY_AVAILABLE = importlib.util.find_spec("pm4py") is not None


class BenchmarkScriptTests(unittest.TestCase):
    def test_bpi_2017_outcome_derivation(self) -> None:
        trace = pd.DataFrame({"concept:name": ["O_Create Offer", "A_Submitted", "A_Denied"]})
        self.assertEqual(prepare_benchmark_data.derive_bpi_2017_outcome(trace), "denied")

        trace = pd.DataFrame({"concept:name": ["A_Submitted", "A_Cancelled"]})
        self.assertEqual(prepare_benchmark_data.derive_bpi_2017_outcome(trace), "cancelled")

        trace = pd.DataFrame({"concept:name": ["A_Submitted", "A_Pending"]})
        self.assertEqual(prepare_benchmark_data.derive_bpi_2017_outcome(trace), "accepted")

    def test_sepsis_outcome_group_derivation(self) -> None:
        icu_trace = pd.DataFrame({"concept:name": ["ER Registration", "Admission IC"]})
        regular_trace = pd.DataFrame({"concept:name": ["ER Registration", "Admission NC"]})
        er_trace = pd.DataFrame({"concept:name": ["ER Registration", "Leucocytes"]})

        self.assertEqual(
            prepare_benchmark_data.derive_sepsis_outcome_group(icu_trace),
            "icu_admitted",
        )
        self.assertEqual(
            prepare_benchmark_data.derive_sepsis_outcome_group(regular_trace),
            "regular_care",
        )
        self.assertEqual(
            prepare_benchmark_data.derive_sepsis_outcome_group(er_trace),
            "er_only",
        )

    @unittest.skipUnless(PM4PY_AVAILABLE, "pm4py (xes extra) is not installed")
    def test_generate_synthetic_log_writes_xes_and_ground_truth(self) -> None:
        cases = synthetic_log.generate_synthetic_cases(
            seed=7,
            cases_a=2,
            cases_b=1,
            cases_c=1,
            cases_d=1,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            xes_path = synthetic_log.write_xes(cases, root / "synthetic_log.xes")
            ground_truth_path = synthetic_log.write_ground_truth(root / "ground_truth.csv")

            self.assertTrue(xes_path.exists())
            self.assertTrue(ground_truth_path.exists())

            with ground_truth_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(len(cases), 5)
            self.assertEqual(len(rows), 4)
            self.assertTrue(any(row["group_id"] == "D" for row in rows))
            loaded_events = load_xes_event_log(xes_path)
            self.assertFalse(loaded_events.empty)
            self.assertIn("concept:name", loaded_events.columns)


if __name__ == "__main__":
    unittest.main()
