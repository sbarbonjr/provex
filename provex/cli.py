"""Command-line interface for ProVEx rule tables and event logs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from provex.data.logs import build_trace_table, load_xes_event_log
from provex.explanation.workflow import (
    build_provex_run,
    build_provex_run_from_traces,
    summarize_graph,
    write_provex_artifacts,
)
from provex.partitioning import (
    partition_by_attribute,
    partition_by_exact_variant_with_cutoff,
    partition_by_trace_clustering,
)


SCORERS = (
    "contrastive",
    "mutual_information",
    "odds_ratio",
    "tfidf",
    "frequency",
    "contrastive_mean",
)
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


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("provex-output"),
    )
    parser.add_argument("--view", choices=VIEWS, default="figure")
    parser.add_argument(
        "--skip-plot",
        action="store_true",
        help="Write CSV/Markdown results without a visualization.",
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
    _add_output_args(run_parser)

    event_parser = subparsers.add_parser(
        "event-log",
        help="Mine and explain groups directly from a CSV or XES event log.",
    )
    event_parser.add_argument("--input", type=Path, required=True)
    event_parser.add_argument(
        "--partition",
        choices=("attribute", "variant", "cluster"),
        required=True,
        help="How traces are divided into comparison groups.",
    )
    event_parser.add_argument(
        "--group-column",
        help="Trace attribute used by --partition attribute.",
    )
    event_parser.add_argument("--case-id-column")
    event_parser.add_argument("--activity-column")
    event_parser.add_argument("--timestamp-column")
    event_parser.add_argument(
        "--trace-attribute",
        action="append",
        default=[],
        help="Event column copied to the trace table; repeat as needed.",
    )
    event_parser.add_argument("--clusters", type=int, default=3)
    event_parser.add_argument("--variant-top-k", type=int, default=6)
    event_parser.add_argument("--variant-min-cases", type=int, default=1)
    event_parser.add_argument("--top-k", type=int, default=3)
    event_parser.add_argument("--min-support", type=float, default=0.5)
    event_parser.add_argument("--scorer", choices=SCORERS, default="contrastive")
    event_parser.add_argument(
        "--candidate-family",
        action="append",
        choices=("declare", "structural", "temporal", "attributes"),
        dest="candidate_families",
        help="Candidate family to mine; repeat as needed (default: declare, structural, temporal).",
    )
    event_parser.add_argument(
        "--attribute-column",
        action="append",
        default=[],
        help="Trace attribute used for attribute candidates; repeat as needed.",
    )
    event_parser.add_argument(
        "--declare-backend",
        choices=("internal", "declare4py"),
        default="internal",
    )
    event_parser.add_argument("--cache-dir", type=Path)
    event_parser.add_argument("--title", default="ProVEx")
    event_parser.add_argument("--process-details")
    _add_output_args(event_parser)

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


def _load_event_frame(path: Path) -> pd.DataFrame:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith((".xes", ".xes.gz")):
        return load_xes_event_log(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError("Event-log input must be a .csv, .xes, or .xes.gz file.")


def event_log_command(args: argparse.Namespace) -> int:
    if not args.input.exists():
        raise FileNotFoundError(f"Event log not found: {args.input}")
    if not 0.0 <= args.min_support <= 1.0:
        raise ValueError("--min-support must be between 0 and 1.")

    trace_attributes = list(dict.fromkeys([*args.trace_attribute, *args.attribute_column]))
    if args.partition == "attribute":
        if not args.group_column:
            raise ValueError("--group-column is required with --partition attribute.")
        trace_attributes = list(dict.fromkeys([*trace_attributes, args.group_column]))

    events = _load_event_frame(args.input)
    traces = build_trace_table(
        events,
        case_id_col=args.case_id_column,
        activity_col=args.activity_column,
        timestamp_col=args.timestamp_column,
        trace_attribute_cols=trace_attributes or None,
    )
    if args.partition == "attribute":
        partition = partition_by_attribute(traces, attribute=args.group_column)
    elif args.partition == "variant":
        partition = partition_by_exact_variant_with_cutoff(
            traces,
            top_k=args.variant_top_k,
            min_cases=args.variant_min_cases,
            include_other=False,
        )
    else:
        partition = partition_by_trace_clustering(traces, n_clusters=args.clusters)

    candidate_families = tuple(
        args.candidate_families or ("declare", "structural", "temporal")
    )
    if "attributes" in candidate_families and not args.attribute_column:
        raise ValueError(
            "At least one --attribute-column is required when mining attribute candidates."
        )

    run = build_provex_run_from_traces(
        traces,
        partition,
        top_k=args.top_k,
        scorer=args.scorer,
        min_support=args.min_support,
        candidate_families=candidate_families,
        attribute_columns=args.attribute_column or None,
        candidate_backend=args.declare_backend,
        candidate_cache_dir=args.cache_dir,
        source_path=args.input,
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
        f"Partition: {partition.strategy}; {partition.num_groups} groups; "
        f"{len(traces)} traces"
    )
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
    if args.command == "event-log":
        return event_log_command(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
