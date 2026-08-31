#!/usr/bin/env python3
"""Render a ProVEx HTML visualization from a rule-occurrence CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.explanation.workflow import build_plot_title, build_provex_run, summarize_graph
from provex.visualization.matplotlib_graph import plot_provex_swimlane, save_provex_figure
from provex.visualization.plotly_graph import (
    plot_compact_axes_provex,
    plot_compact_provex,
    plot_quantitative_provex,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/toy_rules.csv"),
        help="Rule-occurrence CSV to visualize.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/toy_provex.html"),
        help="Output file. HTML for Plotly views, SVG/PNG/PDF for figure view.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Number of top rules per community to keep.",
    )
    parser.add_argument(
        "--scorer",
        choices=[
            "tfidf",
            "frequency",
            "contrastive",
            "contrastive_mean",
            "mutual_information",
            "odds_ratio",
        ],
        default="tfidf",
        help="Scoring baseline used to rank rules.",
    )
    parser.add_argument(
        "--title",
        default="ProVEx",
        help="Plot title.",
    )
    parser.add_argument(
        "--process-details",
        default=None,
        help="Optional subtitle details shown under the main title.",
    )
    parser.add_argument(
        "--view",
        choices=["quantitative", "compact", "compact-axes", "figure"],
        default="quantitative",
        help="Visualization style.",
    )
    parser.add_argument(
        "--constraint",
        action="append",
        dest="constraints",
        help="Optional constraint template filter. May be passed multiple times.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    run = build_provex_run(
        args.input,
        top_k=args.top_k,
        scorer=args.scorer,
        constraints=args.constraints,
    )
    full_title = build_plot_title(run, title=args.title, process_details=args.process_details)
    if args.view == "quantitative":
        figure = plot_quantitative_provex(
            run.graph,
            activity_freq=run.activity_frequency_by_variant,
            title=full_title,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(args.output)
    elif args.view == "compact":
        figure = plot_compact_provex(
            run.graph,
            activity_freq=run.activity_frequency_by_variant,
            title=full_title,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(args.output)
    elif args.view == "compact-axes":
        figure = plot_compact_axes_provex(
            run.graph,
            activity_freq=run.activity_frequency_by_variant,
            title=full_title,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.write_html(args.output)
    else:
        plain_title = args.title
        variant_count = int(run.explanations["community_id"].nunique())
        if args.process_details:
            plain_title = f"{args.title} — {variant_count} variants ({args.process_details})"
        else:
            plain_title = f"{args.title} — {variant_count} variants"
        figure = plot_provex_swimlane(
            run.graph,
            activity_freq=run.activity_frequency_by_variant,
            title=plain_title,
        )
        fmt = args.output.suffix.lstrip(".").lower() or "svg"
        if fmt not in {"svg", "png", "pdf"}:
            fmt = "svg"
        save_provex_figure(figure, args.output, fmt=fmt)

    summary = summarize_graph(run.graph)
    print(f"[OK] Rendered {args.output}")
    print(f"View: {args.view}")
    print(
        f"Graph summary: {summary['activities']} activities, "
        f"{summary['constraints']} constraints, {summary['edges']} edges"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
