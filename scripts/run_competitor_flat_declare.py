#!/usr/bin/env python3
"""Run the flat DECLARE list competitor (C3) on benchmark datasets."""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from provex.evaluation.benchmark import build_benchmark_context
from provex.scoring.base import prepare_rule_counts
from scripts.run_benchmark import DATASET_SPECS


DEFAULT_OUTPUT_ROOT = REPO_ROOT / "examples" / "output" / "competitors"


def _variant_label_map(context) -> dict[int, str]:
    if context.partition is None:
        return {}
    frame = context.partition.to_frame()
    return (
        frame[["group_id", "group_label"]]
        .drop_duplicates()
        .set_index("group_id")["group_label"]
        .astype(str)
        .to_dict()
    )


def _rule_table_for_spec(spec) -> tuple[pd.DataFrame, dict[int, str]]:
    context = build_benchmark_context(spec)
    variant_labels = _variant_label_map(context)

    if spec.kind == "rules":
        counts = prepare_rule_counts(context.rule_occurrences)
        counts["template"] = counts["rule"].str.split("|").str[0].str.strip()
        counts["activities"] = counts["rule"].str.split("|").str[1].str.strip()
        counts["candidate_family"] = "declare"
        return counts, variant_labels

    candidates = context.candidates.copy()
    declare_only = candidates[candidates["candidate_family"].isin(["declare", "declare4py"])].copy()
    if declare_only.empty:
        return pd.DataFrame(), variant_labels

    declare_only["community_id"] = declare_only["group_id"].astype(int)
    declare_only["rule"] = declare_only.apply(
        lambda row: f"{row['template']} | {list(row['activities'])!r}",
        axis=1,
    )
    declare_only["tf"] = declare_only["support"]
    declare_only["frequency_score"] = declare_only["satisfied_cases"]
    declare_only["activities"] = declare_only["activities"].apply(lambda values: repr(list(values)))
    return declare_only, variant_labels


def _write_flat_tables(
    flat_rules: pd.DataFrame,
    variant_labels: dict[int, str],
    output_dir: Path,
    *,
    runtime_seconds: float | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    if flat_rules.empty:
        empty_path = output_dir / "declare_all_variants.csv"
        pd.DataFrame(
            columns=[
                "community_id",
                "variant_label",
                "template",
                "activities",
                "support",
                "satisfied_cases",
                "total_cases",
                "rule",
            ]
        ).to_csv(empty_path, index=False)
        outputs["combined"] = empty_path
        metadata = {
            "num_variants": 0,
            "num_rules": 0,
            "variant_labels": {str(key): value for key, value in variant_labels.items()},
            "runtime_seconds": runtime_seconds,
        }
        metadata_path = output_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        outputs["metadata"] = metadata_path
        return outputs

    table = flat_rules.copy()
    table["variant_label"] = table["community_id"].map(variant_labels).fillna(table["community_id"].astype(str))

    if "support" not in table.columns:
        if "tf" in table.columns:
            table["support"] = table["tf"]
        elif "count" in table.columns and "community_total" in table.columns:
            table["support"] = table["count"] / table["community_total"].clip(lower=1)
    if "satisfied_cases" not in table.columns:
        if "frequency_score" in table.columns:
            table["satisfied_cases"] = table["frequency_score"]
        elif "count" in table.columns:
            table["satisfied_cases"] = table["count"]
    if "total_cases" not in table.columns:
        if "community_total" in table.columns:
            table["total_cases"] = table["community_total"]
        elif "satisfied_cases" in table.columns and "support" in table.columns:
            support = table["support"].replace(0, pd.NA)
            table["total_cases"] = (table["satisfied_cases"] / support).round()

    table = table.sort_values(
        ["community_id", "support", "satisfied_cases", "rule"],
        ascending=[True, False, False, True],
        kind="stable",
    ).reset_index(drop=True)

    combined_path = output_dir / "declare_all_variants.csv"
    table.to_csv(combined_path, index=False)
    outputs["combined"] = combined_path

    for community_id, group in table.groupby("community_id", sort=True):
        variant_path = output_dir / f"declare_variant_{int(community_id) + 1}.csv"
        group.to_csv(variant_path, index=False)
        outputs[f"variant_{int(community_id) + 1}"] = variant_path

    metadata = {
        "num_variants": int(table["community_id"].nunique()),
        "num_rules": int(len(table)),
        "variant_labels": {str(key): value for key, value in variant_labels.items()},
        "runtime_seconds": runtime_seconds,
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    outputs["metadata"] = metadata_path
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["all", *DATASET_SPECS.keys()],
        default="all",
        help="Benchmark dataset subset.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root directory for competitor outputs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = list(DATASET_SPECS) if args.dataset == "all" else [args.dataset]

    for dataset_name in selected:
        spec = DATASET_SPECS[dataset_name]
        start = time.perf_counter()
        flat_rules, variant_labels = _rule_table_for_spec(spec)
        output_dir = args.output_root / dataset_name / "c3_flat_declare"
        runtime_seconds = time.perf_counter() - start
        outputs = _write_flat_tables(
            flat_rules,
            variant_labels,
            output_dir,
            runtime_seconds=runtime_seconds,
        )
        print(f"[OK] C3 {dataset_name}: {outputs['combined']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
