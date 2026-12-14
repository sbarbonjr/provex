import unittest
import tempfile
from pathlib import Path

import networkx as nx
import pandas as pd

from provex.graph.builder import build_graph_data_from_explanations, build_nx_from_graph_data
from provex.visualization.matplotlib_graph import (
    _clip_edge_to_markers,
    _compute_layout,
    plot_provex_swimlane,
    plot_vexg_swimlane,
    save_provex_figure,
    save_vexg_figure,
)
from provex.visualization.plotly_graph import (
    PLOTLY_IMPORT_ERROR,
    aggregate_activity_frequency,
    compute_quantitative_layout,
    plot_compact_axes_provex,
    plot_compact_provex,
    plot_quantitative_provex,
)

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


class VisualizationTests(unittest.TestCase):
    def setUp(self) -> None:
        df = pd.DataFrame(TOY_RULE_ROWS)
        df["rule"] = df["template"] + " | " + df["activities"]
        df["tfidf_score"] = [0.8, 0.8, 0.4, 0.6, 0.9, 0.9, 1.2, 1.2]
        graph_data = build_graph_data_from_explanations(
            df[["community_id", "rule", "tfidf_score"]]
        )
        self.graph = build_nx_from_graph_data(graph_data)

    def test_aggregate_activity_frequency_flattens_nested_variant_map(self) -> None:
        aggregated = aggregate_activity_frequency(
            {
                0: {"A": 2, "B": 1},
                1: {"A": 1, "C": 3},
            }
        )
        self.assertEqual(aggregated, {"A": 3, "B": 1, "C": 3})

    def test_compute_quantitative_layout_returns_positions_for_all_nodes(self) -> None:
        positions = compute_quantitative_layout(
            self.graph,
            activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
            width=1000,
            height=800,
        )

        self.assertEqual(set(positions), set(self.graph.nodes))
        self.assertTrue(all(len(coords) == 2 for coords in positions.values()))

    def test_compute_quantitative_layout_spreads_components_over_canvas(self) -> None:
        positions = compute_quantitative_layout(
            self.graph,
            activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
            width=1000,
            height=800,
        )

        xs = [coords[0] for coords in positions.values()]
        ys = [coords[1] for coords in positions.values()]

        self.assertGreater(max(xs) - min(xs), 500)
        self.assertGreater(max(ys) - min(ys), 350)
        self.assertGreaterEqual(min(xs), 0)
        self.assertGreaterEqual(min(ys), 0)

    def test_plot_provex_swimlane_returns_matplotlib_figure_and_can_save(self) -> None:
        figure = plot_provex_swimlane(
            self.graph,
            activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
            start_activities=["A"],
            end_activities=["F"],
            title="ProVEx",
            figsize=(10, 4),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            svg_path = Path(tmpdir) / "provex.svg"
            save_provex_figure(figure, svg_path, fmt="svg")
            self.assertTrue(svg_path.exists())
            self.assertIn("<svg", svg_path.read_text(encoding="utf-8"))

    def test_vexg_aliases_are_deprecated_but_still_work(self) -> None:
        with self.assertWarns(DeprecationWarning):
            figure = plot_vexg_swimlane(
                self.graph,
                activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
                title="ProVEx",
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            svg_path = Path(tmpdir) / "provex.svg"
            with self.assertWarns(DeprecationWarning):
                save_vexg_figure(figure, svg_path, fmt="svg")
            self.assertTrue(svg_path.exists())
            self.assertIn("<svg", svg_path.read_text(encoding="utf-8"))

    def test_plot_provex_swimlane_auto_width_grows_with_activity_count(self) -> None:
        small = plot_provex_swimlane(
            self.graph,
            activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
            title="ProVEx",
        )

        larger_graph = self.graph.copy()
        larger_graph.add_node("G", node_type="activity", label="G")
        larger_graph.add_node("H", node_type="activity", label="H")
        larger_graph.add_node("I", node_type="activity", label="I")
        larger = plot_provex_swimlane(
            larger_graph,
            activity_freq={0: {"A": 2, "B": 1, "G": 1, "H": 1, "I": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
            title="ProVEx",
        )

        self.assertLess(small.get_size_inches()[0], larger.get_size_inches()[0])

    def test_compute_layout_offsets_same_variant_constraints_with_same_anchor_x(self) -> None:
        graph = nx.DiGraph()
        graph.add_node("A", node_type="activity", label="A")
        graph.add_node("B", node_type="activity", label="B")
        graph.add_node("c1", node_type="constraint", label="Response", community=0, weight=1.0)
        graph.add_node("c2", node_type="constraint", label="Precedence", community=0, weight=1.0)
        for constraint in ("c1", "c2"):
            graph.add_edge("A", constraint)
            graph.add_edge(constraint, "B")

        _, con_lookup = _compute_layout(graph, {"A": 2, "B": 2})

        self.assertIn("anchor_x", con_lookup["c1"])
        self.assertEqual(con_lookup["c1"]["anchor_x"], con_lookup["c2"]["anchor_x"])
        self.assertNotEqual(con_lookup["c1"]["x"], con_lookup["c2"]["x"])

    def test_compute_layout_applies_vertical_micro_offsets_for_dense_same_lane_constraints(self) -> None:
        graph = nx.DiGraph()
        for activity in ("A", "B"):
            graph.add_node(activity, node_type="activity", label=activity)
        for index, template in enumerate(("Response", "Precedence", "Existence"), start=1):
            name = f"c{index}"
            graph.add_node(name, node_type="constraint", label=template, community=0, weight=1.0)
            graph.add_edge("A", name)
            graph.add_edge(name, "B")

        _, con_lookup = _compute_layout(graph, {"A": 2, "B": 2})
        ys = {name: values["y"] for name, values in con_lookup.items()}

        self.assertGreater(len(set(ys.values())), 1)

    def test_clip_edge_to_markers_stops_at_circle_and_square_boundaries(self) -> None:
        figure = plot_provex_swimlane(
            self.graph,
            activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
            title="ProVEx",
            figsize=(8, 4),
        )
        ax = figure.axes[0]

        start, end = _clip_edge_to_markers(
            ax,
            (0.2, 0.8),
            (0.8, 0.2),
            start_radius_pts=20.0,
            end_half_side_pts=12.0,
        )

        self.assertGreater(start[0], 0.2)
        self.assertLess(end[0], 0.8)

    def test_plot_quantitative_provex_requires_plotly_when_missing(self) -> None:
        try:
            import plotly  # noqa: F401
        except ImportError:
            with self.assertRaisesRegex(RuntimeError, "Plotly is required"):
                plot_quantitative_provex(self.graph, activity_freq={"A": 1})

            self.assertIn("plotly", PLOTLY_IMPORT_ERROR.lower())
        else:
            figure = plot_quantitative_provex(self.graph, activity_freq={"A": 1})
            self.assertGreater(len(figure.data), 0)

    @unittest.skipIf(PLOTLY_IMPORT_ERROR, "Plotly is not installed")
    def test_plot_quantitative_provex_uses_one_based_variant_labels(self) -> None:
        figure = plot_quantitative_provex(
            self.graph,
            activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
        )

        legend_names = [trace.name for trace in figure.data if getattr(trace, "name", None)]
        hovertexts = [
            hovertext
            for trace in figure.data
            for hovertext in (list(trace.hovertext) if getattr(trace, "hovertext", None) else [])
        ]

        self.assertIn("Variant 1 -- 2 rules", legend_names)
        self.assertIn("Variant 2 -- 2 rules", legend_names)
        self.assertIn("Variant 3 -- 1 rules", legend_names)
        self.assertTrue(any("Variant=1" in hovertext for hovertext in hovertexts))

    @unittest.skipIf(PLOTLY_IMPORT_ERROR, "Plotly is not installed")
    def test_plot_quantitative_provex_shows_quantitative_axes(self) -> None:
        figure = plot_quantitative_provex(
            self.graph,
            activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
        )

        self.assertTrue(figure.layout.xaxis.visible)
        self.assertTrue(figure.layout.yaxis.visible)
        self.assertEqual(figure.layout.xaxis.title.text, "Activity Frequency (log10(freq + 1))")
        self.assertEqual(figure.layout.yaxis.title.text, "Score")

    @unittest.skipIf(PLOTLY_IMPORT_ERROR, "Plotly is not installed")
    def test_plot_compact_provex_hides_axes_and_keeps_variant_legend(self) -> None:
        figure = plot_compact_provex(
            self.graph,
            activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
        )

        legend_names = [trace.name for trace in figure.data if getattr(trace, "name", None)]

        self.assertFalse(figure.layout.xaxis.visible)
        self.assertFalse(figure.layout.yaxis.visible)
        self.assertIn("Variant 1 -- 2 rules", legend_names)
        self.assertIn("Variant 2 -- 2 rules", legend_names)
        self.assertIn("Variant 3 -- 1 rules", legend_names)

    @unittest.skipIf(PLOTLY_IMPORT_ERROR, "Plotly is not installed")
    def test_plot_compact_axes_provex_shows_reference_axes(self) -> None:
        figure = plot_compact_axes_provex(
            self.graph,
            activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
        )

        legend_names = [trace.name for trace in figure.data if getattr(trace, "name", None)]

        self.assertTrue(figure.layout.xaxis.visible)
        self.assertTrue(figure.layout.yaxis.visible)
        self.assertEqual(figure.layout.xaxis.title.text, "Activity Frequency")
        self.assertEqual(figure.layout.yaxis.title.text, "Score")
        self.assertIn("Variant 1 -- 2 rules", legend_names)

    @unittest.skipIf(PLOTLY_IMPORT_ERROR, "Plotly is not installed")
    def test_plot_compact_axes_provex_shows_start_end_and_activity_legend(self) -> None:
        figure = plot_compact_axes_provex(
            self.graph,
            activity_freq={0: {"A": 2, "B": 1}, 1: {"D": 2, "E": 2}, 2: {"F": 2}},
        )

        legend_names = [trace.name for trace in figure.data if getattr(trace, "name", None)]

        self.assertIn("Start Activity", legend_names)
        self.assertIn("End Activity", legend_names)
        self.assertIn("Activities", legend_names)


if __name__ == "__main__":
    unittest.main()
