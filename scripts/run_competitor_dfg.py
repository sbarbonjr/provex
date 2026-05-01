#!/usr/bin/env python3
"""Run the per-variant DFG competitor (C1) on event benchmark datasets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from provex.data.logs import DEFAULT_ACTIVITY_COLUMNS, DEFAULT_CASE_ID_COLUMNS, DEFAULT_TIMESTAMP_COLUMNS, load_xes_event_log
from scripts.run_benchmark import DATASET_SPECS


DEFAULT_OUTPUT_ROOT = REPO_ROOT / "examples" / "output" / "competitors"


def _first_present_column(df: pd.DataFrame, candidates: tuple[str, ...], kind: str) -> str:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Unable to infer {kind} column from {list(df.columns)}")


def _load_events(spec) -> pd.DataFrame:
    if spec.source_path.suffix.lower() == ".csv":
        return pd.read_csv(spec.source_path)
    return load_xes_event_log(spec.source_path)


def _prepare_partitioned_events(spec) -> tuple[pd.DataFrame, str, str, str, dict[str, str]]:
    events = _load_events(spec)
    case_id_col = _first_present_column(events, DEFAULT_CASE_ID_COLUMNS, "case id")
    activity_col = _first_present_column(events, DEFAULT_ACTIVITY_COLUMNS, "activity")
    timestamp_col = _first_present_column(events, DEFAULT_TIMESTAMP_COLUMNS, "timestamp")

    case_attributes = list(spec.trace_attribute_cols) or None
    from provex.data.logs import build_trace_table

    traces = build_trace_table(
        events,
        case_id_col=case_id_col,
        activity_col=activity_col,
        timestamp_col=timestamp_col,
        trace_attribute_cols=case_attributes,
    )
    partition = spec.partition_builder(traces)
    assignments = partition.to_frame()[["case_id", "group_id", "group_label"]].copy()

    partitioned = events.merge(
        assignments,
        left_on=case_id_col,
        right_on="case_id",
        how="inner",
    )
    label_map = (
        assignments[["group_id", "group_label"]]
        .drop_duplicates()
        .set_index("group_id")["group_label"]
        .astype(str)
        .to_dict()
    )
    return partitioned, case_id_col, activity_col, timestamp_col, label_map


def _write_dfgs(spec, output_dir: Path) -> dict[str, object]:
    if spec.kind != "event":
        return {"skipped": True, "reason": "DFG baseline applies only to event logs."}

    try:
        import pm4py
        from pm4py.visualization.dfg import visualizer as dfg_visualizer
    except ImportError as exc:
        raise ImportError("DFG competitor requires pm4py.") from exc

    start = time.perf_counter()
    partitioned, case_id_col, activity_col, timestamp_col, label_map = _prepare_partitioned_events(spec)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []
    for group_id, group_df in partitioned.groupby("group_id", sort=True):
        group_df = group_df.copy()
        formatted = pm4py.format_dataframe(
            group_df,
            case_id=case_id_col,
            activity_key=activity_col,
            timestamp_key=timestamp_col,
        )
        dfg, start_acts, end_acts = pm4py.discover_dfg(formatted)
        gviz = dfg_visualizer.apply(
            dfg,
            log=formatted,
            parameters={
                dfg_visualizer.Variants.FREQUENCY.value.Parameters.START_ACTIVITIES: start_acts,
                dfg_visualizer.Variants.FREQUENCY.value.Parameters.END_ACTIVITIES: end_acts,
            },
        )
        svg_path = output_dir / f"dfg_variant_{int(group_id) + 1}.svg"
        dfg_visualizer.save(gviz, str(svg_path))
        summary_rows.append(
            {
                "group_id": int(group_id),
                "variant_number": int(group_id) + 1,
                "group_label": label_map.get(group_id, str(group_id)),
                "num_cases": int(group_df[case_id_col].nunique()),
                "num_events": int(len(group_df)),
                "num_activities": int(group_df[activity_col].nunique()),
                "num_edges": int(len(dfg)),
                "svg_path": str(svg_path),
            }
        )
        for (source, target), weight in dfg.items():
            edge_rows.append(
                {
                    "group_id": int(group_id),
                    "variant_number": int(group_id) + 1,
                    "group_label": label_map.get(group_id, str(group_id)),
                    "source": source,
                    "target": target,
                    "weight": weight,
                }
            )

    summary = pd.DataFrame(summary_rows).sort_values("group_id", kind="stable")
    summary_path = output_dir / "dfg_summary.csv"
    summary.to_csv(summary_path, index=False)
    edges_path = output_dir / "dfg_edges.csv"
    pd.DataFrame(edge_rows).to_csv(edges_path, index=False)
    metadata = {
        "dataset": spec.name,
        "process_details": spec.process_details,
        "num_variants": int(len(summary_rows)),
        "runtime_seconds": time.perf_counter() - start,
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"summary": str(summary_path), "edges": str(edges_path), "metadata": str(metadata_path)}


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
        output_dir = args.output_root / dataset_name / "c1_dfg"
        result = _write_dfgs(spec, output_dir)
        if result.get("skipped"):
            print(f"[SKIP] C1 {dataset_name}: {result['reason']}")
        else:
            print(f"[OK] C1 {dataset_name}: {result['summary']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
