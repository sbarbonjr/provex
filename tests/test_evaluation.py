import tempfile
import unittest
from pathlib import Path

import networkx as nx
import pandas as pd

from provex.evaluation.benchmark import BenchmarkDatasetSpec, run_scorer_benchmark
from provex.evaluation.metrics import (
    compute_ground_truth_recovery,
    compute_selection_metrics,
    compute_stability_metrics,
    enrich_explanations_with_reference,
    parse_rule,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def test_parse_rule_extracts_template_and_activities(self) -> None:
        template, activities = parse_rule("Response | ['A', 'B']")
        self.assertEqual(template, "Response")
        self.assertEqual(activities, ("A", "B"))

    def test_enrich_explanations_with_reference_adds_support_columns(self) -> None:
        explanations = pd.DataFrame({"community_id": [0], "rule": ["Response | ['A', 'B']"]})
        reference = pd.DataFrame(
            {
                "community_id": [0],
                "rule": ["Response | ['A', 'B']"],
                "support": [0.8],
                "comparison_support": [0.1],
                "support_gap": [0.7],
                "exclusivity": [0.88],
            }
        )
        enriched = enrich_explanations_with_reference(explanations, reference)
        self.assertEqual(float(enriched["support"].iloc[0]), 0.8)
        self.assertEqual(float(enriched["support_gap"].iloc[0]), 0.7)

    def test_compute_selection_metrics_returns_graph_and_ranking_metrics(self) -> None:
        explanations = pd.DataFrame(
            {
                "community_id": [0, 1],
                "rule": ["A", "B"],
                "exclusivity": [0.8, 0.7],
                "support_gap": [0.4, 0.2],
            }
        )
        graph = nx.DiGraph()
        graph.add_node("A", node_type="activity")
        graph.add_node("C1", node_type="constraint")
        graph.add_edge("A", "C1")
        metrics = compute_selection_metrics(explanations, graph)
        self.assertEqual(metrics["num_groups"], 2.0)
        self.assertEqual(metrics["graph_nodes"], 2.0)
        self.assertAlmostEqual(metrics["m1_exclusivity"], 0.75)

    def test_compute_ground_truth_recovery_scores_selected_and_full_rankings(self) -> None:
        selected = pd.DataFrame(
            {
                "community_id": [0],
                "group_label": ["g1"],
                "rule": ["Response | ['A', 'B']"],
            }
        )
        full_scored = pd.DataFrame(
            {
                "community_id": [0, 0],
                "group_label": ["g1", "g1"],
                "rule": ["Response | ['A', 'B']", "Precedence | ['B', 'C']"],
                "contrastive_score": [0.9, 0.2],
                "count": [3, 1],
            }
        )
        ground_truth = pd.DataFrame(
            {
                "group_label": ["g1"],
                "template": ["Response"],
                "activities": ["['A', 'B']"],
            }
        )
        metrics = compute_ground_truth_recovery(selected, full_scored, ground_truth)
        self.assertEqual(metrics["m10_precision_recovered_patterns"], 1.0)
        self.assertEqual(metrics["m11_recall_recovered_patterns"], 1.0)
        self.assertEqual(metrics["m12_mean_rank_planted_patterns"], 1.0)

    def test_compute_stability_metrics_returns_overlap_and_rank_metrics(self) -> None:
        selected_runs = [
            pd.DataFrame({"community_id": [0, 0], "rule": ["A", "B"]}),
            pd.DataFrame({"community_id": [0, 0], "rule": ["A", "C"]}),
        ]
        scored_runs = [
            pd.DataFrame(
                {
                    "community_id": [0, 0, 0],
                    "rule": ["A", "B", "C"],
                    "contrastive_score": [0.9, 0.8, 0.1],
                }
            ),
            pd.DataFrame(
                {
                    "community_id": [0, 0, 0],
                    "rule": ["A", "C", "B"],
                    "contrastive_score": [0.88, 0.5, 0.2],
                }
            ),
        ]

        metrics = compute_stability_metrics(
            selected_runs,
            scored_runs,
            score_column="contrastive_score",
            top_k=2,
        )

        self.assertGreaterEqual(metrics["m7_top_k_stability"], 0.0)
        self.assertLessEqual(metrics["m7_top_k_stability"], 1.0)
        self.assertGreaterEqual(metrics["m8_rank_stability"], -1.0)
        self.assertLessEqual(metrics["m8_rank_stability"], 1.0)
        self.assertGreaterEqual(metrics["m9_score_variance"], 0.0)

    def test_run_scorer_benchmark_writes_summary_for_rule_dataset(self) -> None:
        spec = BenchmarkDatasetSpec(
            name="toy_eval",
            kind="rules",
            source_path=REPO_ROOT / "data" / "toy_rules.csv",
            top_k=2,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics = run_scorer_benchmark(spec, output_root=Path(tmpdir))

            self.assertEqual(
                set(metrics["scorer"]),
                {"contrastive", "frequency", "mutual_information", "odds_ratio", "tfidf"},
            )
            self.assertTrue((Path(tmpdir) / "toy_eval" / "scorer_comparison.csv").exists())

    def test_run_scorer_benchmark_accepts_contrastive_mean(self) -> None:
        spec = BenchmarkDatasetSpec(
            name="toy_eval_mean",
            kind="rules",
            source_path=REPO_ROOT / "data" / "toy_rules.csv",
            top_k=2,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            metrics = run_scorer_benchmark(
                spec,
                output_root=Path(tmpdir),
                scorers=("contrastive", "contrastive_mean"),
            )

            self.assertEqual(set(metrics["scorer"]), {"contrastive", "contrastive_mean"})
            self.assertTrue((Path(tmpdir) / "toy_eval_mean" / "contrastive_mean" / "ranked_explanations.csv").exists())


if __name__ == "__main__":
    unittest.main()
