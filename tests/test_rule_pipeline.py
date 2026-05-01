import tempfile
import unittest
from pathlib import Path

import pandas as pd

from provex.data.rules import load_rule_occurrences, read_constraints_csv
from provex.graph.builder import (
    build_graph_data_from_explanations,
    build_nx_from_graph_data,
    compute_activity_frequency_by_variant,
)
from provex.scoring.contrastive import score_rules_contrastively
from provex.scoring.frequency import explain_variants_by_frequency
from provex.scoring.rules import explain_variants_by_rules, score_and_explain_variants
from provex.scoring.tfidf import explain_variants_by_tfidf, score_by_tfidf


TOY_RULE_ROWS = [
    {"community_id": 0, "template": "Response", "activities": "['A', 'B']"},
    {"community_id": 0, "template": "Response", "activities": "['A', 'B']"},
    {"community_id": 0, "template": "Precedence", "activities": "['C', 'A']"},
    {"community_id": 1, "template": "Response", "activities": "['A', 'B']"},
    {"community_id": 1, "template": "Chain Response", "activities": "['D', 'E']"},
    {"community_id": 1, "template": "Chain Response", "activities": "['D', 'E']"},
    {"community_id": 2, "template": "Responded Existence", "activities": "['F']"},
    {"community_id": 2, "template": "Responded Existence", "activities": "['F']"},
]


class RulePipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.tmpdir.name) / "toy_rules.csv"
        pd.DataFrame(TOY_RULE_ROWS).to_csv(self.csv_path, index=False)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_load_rule_occurrences_normalizes_columns(self) -> None:
        df = load_rule_occurrences(self.csv_path)
        self.assertEqual(
            set(df.columns),
            {"community_id", "template", "activities"},
        )
        self.assertEqual(len(df), len(TOY_RULE_ROWS))

    def test_read_constraints_csv_builds_graph_and_activity_counts(self) -> None:
        graph_data, activity_freq = read_constraints_csv(
            self.csv_path,
            exclude_global=True,
            support=1.0,
        )

        self.assertIn("C", graph_data)
        self.assertIn("A", graph_data["C"])
        self.assertEqual(graph_data["C"]["A"][0]["constraint"], "Precedence")
        self.assertIn("A", graph_data)
        self.assertIn("B", graph_data["A"])
        self.assertEqual(graph_data["A"]["B"][0]["score"], 2)
        self.assertEqual(activity_freq["C"], 1)
        self.assertEqual(activity_freq["A"], 3)

    def test_explain_variants_by_rules_returns_top_rule_per_variant(self) -> None:
        ranked = explain_variants_by_rules(self.csv_path, top_k=1)

        self.assertEqual(sorted(ranked["community_id"].tolist()), [0, 1, 2])
        top_rules = dict(zip(ranked["community_id"], ranked["rule"]))
        self.assertEqual(top_rules[0], "Response | ['A', 'B']")
        self.assertEqual(top_rules[1], "Chain Response | ['D', 'E']")
        self.assertEqual(top_rules[2], "Responded Existence | ['F']")

    def test_tfidf_api_matches_legacy_entry_point(self) -> None:
        legacy = explain_variants_by_rules(self.csv_path, top_k=2)
        explicit = explain_variants_by_tfidf(self.csv_path, top_k=2)

        pd.testing.assert_frame_equal(legacy, explicit)

    def test_score_and_explain_variants_supports_frequency_baseline(self) -> None:
        ranked = score_and_explain_variants(
            self.csv_path,
            top_k=1,
            scorer="frequency",
        )

        self.assertIn("frequency_score", ranked.columns)
        top_rules = dict(zip(ranked["community_id"], ranked["rule"]))
        self.assertEqual(top_rules[0], "Response | ['A', 'B']")
        self.assertEqual(top_rules[1], "Chain Response | ['D', 'E']")
        self.assertEqual(top_rules[2], "Responded Existence | ['F']")

    def test_score_by_tfidf_exposes_intermediate_columns(self) -> None:
        scored = score_by_tfidf(self.csv_path)

        self.assertIn("count", scored.columns)
        self.assertIn("tf", scored.columns)
        self.assertIn("idf", scored.columns)
        self.assertIn("tfidf_score", scored.columns)

    def test_frequency_specific_entry_point_matches_dispatcher(self) -> None:
        direct = explain_variants_by_frequency(self.csv_path, top_k=2)
        dispatched = score_and_explain_variants(
            self.csv_path,
            top_k=2,
            scorer="frequency",
        )

        pd.testing.assert_frame_equal(direct, dispatched)

    def test_contrastive_scorer_dispatches_and_exposes_breakdown(self) -> None:
        ranked = score_and_explain_variants(
            self.csv_path,
            top_k=1,
            scorer="contrastive",
        )

        self.assertIn("contrastive_score", ranked.columns)
        self.assertIn("support_gap", ranked.columns)
        top_rules = dict(zip(ranked["community_id"], ranked["rule"]))
        self.assertEqual(top_rules[1], "Chain Response | ['D', 'E']")
        self.assertEqual(top_rules[2], "Responded Existence | ['F']")

    def test_contrastive_mean_scorer_dispatches_and_exposes_breakdown(self) -> None:
        ranked = score_and_explain_variants(
            self.csv_path,
            top_k=1,
            scorer="contrastive_mean",
        )

        self.assertIn("contrastive_score", ranked.columns)
        self.assertIn("comparison_aggregation", ranked.columns)
        self.assertTrue((ranked["comparison_aggregation"] == "mean").all())

    def test_score_rules_contrastively_exposes_group_vs_rest_columns(self) -> None:
        scored = score_rules_contrastively(self.csv_path)

        self.assertIn("comparison_support", scored.columns)
        self.assertIn("exclusivity", scored.columns)
        self.assertIn("lift", scored.columns)

    def test_unknown_scorer_raises_clear_error(self) -> None:
        with self.assertRaises(ValueError):
            score_and_explain_variants(self.csv_path, scorer="not-a-scorer")

    def test_graph_builders_create_expected_nodes_edges_and_frequencies(self) -> None:
        explanations = explain_variants_by_rules(self.csv_path, top_k=1)
        graph_data = build_graph_data_from_explanations(explanations)
        graph = build_nx_from_graph_data(graph_data)
        variant_freq = compute_activity_frequency_by_variant(explanations)

        self.assertIn("A", graph.nodes)
        self.assertIn("B", graph.nodes)
        self.assertIn("Response (A->B) [V0]", graph.nodes)
        self.assertTrue(graph.has_edge("A", "Response (A->B) [V0]"))
        self.assertTrue(graph.has_edge("Response (A->B) [V0]", "B"))
        self.assertEqual(variant_freq[0]["A"], 1)
        self.assertEqual(variant_freq[0]["B"], 1)
        self.assertEqual(variant_freq[2]["F"], 1)

    def test_build_nx_from_graph_data_respects_constraint_filter(self) -> None:
        explanations = explain_variants_by_rules(self.csv_path, top_k=2)
        graph_data = build_graph_data_from_explanations(explanations)
        graph = build_nx_from_graph_data(graph_data, list_constraints=["Chain Response"])

        constraint_nodes = [
            node
            for node, attrs in graph.nodes(data=True)
            if attrs.get("node_type") == "constraint"
        ]
        self.assertEqual(len(constraint_nodes), 1)
        self.assertEqual(constraint_nodes[0], "Chain Response (D->E) [V1]")


if __name__ == "__main__":
    unittest.main()
