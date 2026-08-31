import unittest

import pandas as pd

from provex.evaluation.statistics import (
    ResamplingProtocol,
    aggregate_repeated_metrics,
    holm_adjust,
    paired_wilcoxon_comparisons,
)


class EvaluationStatisticsTests(unittest.TestCase):
    def test_seed_registry_is_stable_and_dataset_specific(self) -> None:
        protocol = ResamplingProtocol()
        first = protocol.seeds("sepsis", "bootstrap", 5)
        second = protocol.seeds("sepsis", "bootstrap", 5)
        other = protocol.seeds("road_fines", "bootstrap", 5)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assertEqual(len(set(first)), 5)

    def test_aggregate_reports_interval_and_dispersion(self) -> None:
        frame = pd.DataFrame(
            {
                "dataset": ["d"] * 3,
                "configuration": ["a"] * 3,
                "score": [0.1, 0.2, 0.3],
            }
        )
        result = aggregate_repeated_metrics(frame, metric_columns=["score"])
        self.assertAlmostEqual(float(result.iloc[0]["mean"]), 0.2)
        self.assertEqual(int(result.iloc[0]["n"]), 3)
        self.assertLess(float(result.iloc[0]["ci_low"]), float(result.iloc[0]["ci_high"]))

    def test_holm_adjustment_is_monotone_in_sorted_order(self) -> None:
        adjusted = holm_adjust([0.01, 0.04, 0.03])
        self.assertEqual(adjusted, [0.03, 0.06, 0.06])

    def test_wilcoxon_pairs_by_replicate(self) -> None:
        rows = []
        for replicate, reference_value, other_value in [(0, 0.9, 0.5), (1, 0.8, 0.6), (2, 0.7, 0.65)]:
            rows.extend(
                [
                    {"dataset": "d", "configuration": "contrastive", "replicate_id": replicate, "score": reference_value},
                    {"dataset": "d", "configuration": "tfidf", "replicate_id": replicate, "score": other_value},
                ]
            )
        result = paired_wilcoxon_comparisons(pd.DataFrame(rows), metric_columns=["score"])
        self.assertEqual(int(result.iloc[0]["n_pairs"]), 3)
        self.assertGreater(float(result.iloc[0]["mean_difference"]), 0.0)
        self.assertGreater(float(result.iloc[0]["rank_biserial"]), 0.0)


if __name__ == "__main__":
    unittest.main()
