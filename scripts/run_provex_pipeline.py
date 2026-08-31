#!/usr/bin/env python3
"""Run the current ProVEx pipeline and write report artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.explanation.workflow import build_provex_run, summarize_graph, write_provex_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/toy_rules.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/provex_toy"))
    parser.add_argument("--top-k", type=int, default=2)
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
    )
    parser.add_argument("--title", default="ProVEx")
    parser.add_argument(
        "--process-details",
        default=None,
        help="Optional subtitle details shown under the main title.",
    )
    parser.add_argument(
        "--view",
        choices=["quantitative", "compact", "compact-axes", "figure"],
        default="quantitative",
        help="Visualization style for the HTML artifact.",
    )
    parser.add_argument(
        "--constraint",
        action="append",
        dest="constraints",
        help="Optional constraint template filter. May be passed multiple times.",
    )
    parser.add_argument(
        "--skip-plot",
        action="store_true",
        help="Skip the HTML Plotly figure and write only report artifacts.",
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
    outputs = write_provex_artifacts(
        run,
        args.output_dir,
        title=args.title,
        include_plot=not args.skip_plot,
        plot_view=args.view,
        process_details=args.process_details,
    )
    summary = summarize_graph(run.graph)
    print(f"[OK] Wrote {outputs['csv']}")
    print(f"[OK] Wrote {outputs['markdown']}")
    if "html" in outputs:
        print(f"[OK] Wrote {outputs['html']}")
        print(f"View: {args.view}")
    if "svg" in outputs:
        print(f"[OK] Wrote {outputs['svg']}")
    if "png" in outputs:
        print(f"[OK] Wrote {outputs['png']}")
        print(f"View: {args.view}")
    print(
        f"Graph summary: {summary['activities']} activities, "
        f"{summary['constraints']} constraints, {summary['edges']} edges"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
