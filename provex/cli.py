"""Command-line interface for the installable ProVEx package."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from provex.explanation.workflow import (
    build_provex_run,
    summarize_graph,
    write_provex_artifacts,
)


SCORERS = ("tfidf", "frequency", "contrastive", "contrastive_mean")
VIEWS = ("quantitative", "compact", "compact-axes", "figure")


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", type=Path, default=Path("data/toy_rules.csv"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--scorer", choices=SCORERS, default="tfidf")
    parser.add_argument("--title", default="ProVEx")
    parser.add_argument(
        "--process-details",
        default=None,
        help="Optional subtitle details shown under the main title.",
    )
    parser.add_argument(
        "--constraint",
        action="append",
        dest="constraints",
        help="Optional constraint template filter. May be passed multiple times.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="provex",
        description="Run ProVEx explanation workflows from the command line.",
    )
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser(
        "run",
        help="Write ranked explanations, summary, and visualization artifacts.",
    )
    _add_common_run_args(run_parser)
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("examples/output/toy_pipeline"),
    )
    run_parser.add_argument("--view", choices=VIEWS, default="quantitative")
    run_parser.add_argument(
        "--skip-plot",
        action="store_true",
        help="Skip visualization and write only CSV/Markdown report artifacts.",
    )

    render_parser = subparsers.add_parser(
        "render",
        help="Render a single visualization file for a rules CSV.",
    )
    _add_common_run_args(render_parser)
    render_parser.add_argument("--output", type=Path, required=True)
    render_parser.add_argument("--view", choices=VIEWS, default="quantitative")

    return parser


def _print_outputs(outputs: dict[str, Path]) -> None:
    preferred_keys = ("csv", "markdown", "html", "svg", "png", "html_legacy", "svg_legacy", "png_legacy")
    for key in preferred_keys:
        if key in outputs:
            print(f"[OK] Wrote {outputs[key]}")


def run_command(args: argparse.Namespace) -> int:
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
    _print_outputs(outputs)
    summary = summarize_graph(run.graph)
    print(
        "Graph summary: "
        f"{summary['activities']} activities, "
        f"{summary['constraints']} constraints, "
        f"{summary['edges']} edges"
    )
    return 0


def render_command(args: argparse.Namespace) -> int:
    output = args.output
    if args.view != "figure" and output.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Non-figure views render HTML; use an .html output path.")
    if args.view == "figure" and output.suffix.lower() not in {".svg", ".png"}:
        raise ValueError("Figure view renders static files; use an .svg or .png output path.")

    output_dir = output.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    run = build_provex_run(
        args.input,
        top_k=args.top_k,
        scorer=args.scorer,
        constraints=args.constraints,
    )
    outputs = write_provex_artifacts(
        run,
        output_dir,
        title=args.title,
        include_plot=True,
        plot_view=args.view,
        process_details=args.process_details,
    )

    if args.view != "figure":
        source_key = "html"
    elif output.suffix.lower() == ".png":
        source_key = "png"
    else:
        source_key = "svg"
    rendered_path = outputs[source_key]
    if rendered_path != output:
        output.write_bytes(rendered_path.read_bytes())

    print(f"[OK] Rendered {output}")
    print(f"View: {args.view}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_command(args)
    if args.command == "render":
        return render_command(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
