#!/usr/bin/env python3
"""Extract exact trace variants from an XES log or flat event CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.partitioning import (
    extract_exact_variants_from_event_csv,
    extract_exact_variants_from_xes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input XES/XES.GZ or flat event CSV.")
    parser.add_argument(
        "--format",
        choices=["auto", "xes", "csv"],
        default="auto",
        help="Input format. Defaults to auto-detection from the file suffix.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where extracted variant artifacts will be written.",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Keep only the top-k exact variants.")
    parser.add_argument(
        "--min-cases",
        type=int,
        default=None,
        help="Minimum number of cases required for a kept exact variant.",
    )
    parser.add_argument(
        "--other-label",
        default="OTHER",
        help="Label for the tail bucket when cutoff parameters are used.",
    )
    parser.add_argument(
        "--trace-attr",
        action="append",
        default=[],
        help="Trace attribute column to preserve when building the trace table. Repeat as needed.",
    )
    return parser.parse_args()


def infer_input_format(path: Path, requested: str) -> str:
    if requested != "auto":
        return requested

    suffixes = [suffix.lower() for suffix in path.suffixes]
    if suffixes[-2:] == [".xes", ".gz"] or (suffixes and suffixes[-1] == ".xes"):
        return "xes"
    if suffixes and suffixes[-1] == ".csv":
        return "csv"
    raise ValueError(f"Unable to infer input format from suffixes: {path.suffixes}")


def main() -> int:
    args = parse_args()
    input_format = infer_input_format(args.input, args.format)
    trace_attribute_cols = list(args.trace_attr) or None

    if input_format == "xes":
        extraction = extract_exact_variants_from_xes(
            args.input,
            trace_attribute_cols=trace_attribute_cols,
            top_k=args.top_k,
            min_cases=args.min_cases,
            other_label=args.other_label,
        )
    else:
        extraction = extract_exact_variants_from_event_csv(
            args.input,
            trace_attribute_cols=trace_attribute_cols,
            top_k=args.top_k,
            min_cases=args.min_cases,
            other_label=args.other_label,
        )

    outputs = extraction.write(args.output_dir)

    print(f"Input:            {args.input}")
    print(f"Format:           {input_format}")
    print(f"Output directory: {args.output_dir}")
    print(f"Strategy:         {extraction.partition.strategy}")
    print(f"Groups:           {extraction.partition.num_groups}")
    print(f"Cases:            {extraction.partition.num_cases}")
    for artifact_name, artifact_path in outputs.items():
        print(f"  {artifact_name}: {artifact_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
