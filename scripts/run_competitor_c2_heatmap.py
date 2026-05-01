#!/usr/bin/env python3
"""Run the C2 multiview heatmap competitor (Grigore et al. 2025) on benchmark datasets.

This script integrates xai4tracevariant for trace variant explainability
via statistical feature deviation visualization.

Reference:
  Grigore, I.M., Tavares, G.M., Pasquadibisceglie, V., Seidl, T., Barbon Junior, S.
  "Towards Trace Variant Explainability" ADBIS 2025.
  Code: https://github.com/sbarbonjr/xai4tracevariant
"""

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
import numpy as np
from provex.data.logs import (
    DEFAULT_ACTIVITY_COLUMNS,
    DEFAULT_CASE_ID_COLUMNS,
    DEFAULT_TIMESTAMP_COLUMNS,
    load_xes_event_log,
)
from scripts.run_benchmark import DATASET_SPECS

DEFAULT_OUTPUT_ROOT = REPO_ROOT / "examples" / "output" / "competitors"


def _first_present_column(df: pd.DataFrame, candidates: tuple[str, ...], kind: str) -> str:
    """Find first matching column from candidates."""
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Unable to infer {kind} column from {list(df.columns)}")


def _load_events(spec) -> pd.DataFrame:
    """Load event log from XES or CSV."""
    if spec.source_path.suffix.lower() == ".csv":
        return pd.read_csv(spec.source_path)
    return load_xes_event_log(spec.source_path)


def _prepare_partitioned_events(spec) -> tuple[pd.DataFrame, str, str, str, dict[str, str]]:
    """Load and partition event log according to spec."""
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


def _encode_trace_features(
    group_df: pd.DataFrame,
    case_id_col: str,
    activity_col: str,
    timestamp_col: str,
    activities: list[str],
) -> pd.DataFrame:
    """
    Encode traces as feature vectors combining:
    1. Activity occurrence (binary)
    2. Transition frequencies (directly-follows)
    3. Time-based features (duration quartiles)
    """
    traces = []
    for case_id, case_events in group_df.groupby(case_id_col):
        case_events = case_events.sort_values(timestamp_col)
        acts = case_events[activity_col].tolist()
        times = pd.to_datetime(case_events[timestamp_col], format='mixed', utc=True).values.astype(np.int64) / 1e9

        # Activity occurrence features (binary)
        activity_features = {f"act_{a}": (1 if a in acts else 0) for a in activities}

        # Transition features (frequency)
        transitions = {}
        for i in range(len(acts) - 1):
            trans_key = f"trans_{acts[i]}_to_{acts[i+1]}"
            transitions[trans_key] = transitions.get(trans_key, 0) + 1

        # Time features (case duration, average inter-event time)
        if len(times) > 1:
            case_duration = times[-1] - times[0]
            inter_event_times = np.diff(times)
            avg_inter_event = float(np.mean(inter_event_times)) if len(inter_event_times) > 0 else 0.0
        else:
            case_duration = 0.0
            avg_inter_event = 0.0

        time_features = {
            "duration_sec": case_duration,
            "avg_inter_event_time": avg_inter_event,
            "num_events": len(acts),
        }

        trace_row = {"case_id": case_id, **activity_features, **transitions, **time_features}
        traces.append(trace_row)

    return pd.DataFrame(traces)


def _compute_deviation_rankings(
    group_features: pd.DataFrame,
    global_mean: pd.Series,
    group_id: int,
    label: str,
    top_k: int = 10,
) -> list[dict[str, object]]:
    """
    Compute per-feature deviation from global mean and rank by magnitude.
    Returns top-k features (activity/transition pairs) with maximum deviation.
    """
    rankings = []
    group_mean = group_features.select_dtypes(np.number).mean()

    for feature in group_mean.index:
        deviation = group_mean[feature] - global_mean.get(feature, 0.0)
        deviation_magnitude = abs(deviation)
        rankings.append(
            {
                "group_id": group_id,
                "group_label": label,
                "feature": feature,
                "group_mean": float(group_mean[feature]),
                "global_mean": float(global_mean.get(feature, 0.0)),
                "deviation": float(deviation),
                "deviation_magnitude": float(deviation_magnitude),
            }
        )

    # Sort by magnitude descending
    rankings = sorted(rankings, key=lambda x: x["deviation_magnitude"], reverse=True)
    return rankings[:top_k]


def _write_heatmaps(spec, output_dir: Path, top_k: int = 10) -> dict[str, object]:
    """Generate multiview heatmap explanations for each variant group."""
    if spec.kind != "event":
        return {"skipped": True, "reason": "Heatmap baseline applies only to event logs."}

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:
        raise ImportError("Heatmap competitor requires matplotlib and seaborn.") from exc

    start = time.perf_counter()
    partitioned, case_id_col, activity_col, timestamp_col, label_map = _prepare_partitioned_events(spec)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all activities
    all_activities = sorted(partitioned[activity_col].unique().tolist())

    # Compute global features and mean
    all_group_features = []
    for group_id, group_df in partitioned.groupby("group_id", sort=True):
        group_features = _encode_trace_features(
            group_df, case_id_col, activity_col, timestamp_col, all_activities
        )
        all_group_features.append(group_features)

    if all_group_features:
        global_features = pd.concat(all_group_features, ignore_index=True)
        global_mean = global_features.select_dtypes(np.number).mean()
    else:
        global_mean = pd.Series()

    summary_rows: list[dict[str, object]] = []
    ranking_rows: list[dict[str, object]] = []

    for group_id, group_df in partitioned.groupby("group_id", sort=True):
        group_features = _encode_trace_features(
            group_df, case_id_col, activity_col, timestamp_col, all_activities
        )
        group_label = label_map.get(group_id, str(group_id))

        # Compute feature deviations
        rankings = _compute_deviation_rankings(
            group_features, global_mean, int(group_id), group_label, top_k=top_k
        )
        ranking_rows.extend(rankings)

        # Generate heatmap visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f"Group {int(group_id) + 1}: {group_label}", fontsize=14, fontweight="bold")

        # Left: Feature deviations heatmap
        deviation_data = pd.DataFrame(rankings)[["feature", "deviation"]]
        deviation_data = deviation_data.set_index("feature").T
        sns.heatmap(
            deviation_data,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            ax=axes[0],
            cbar_kws={"label": "Deviation from mean"},
        )
        axes[0].set_title(f"Feature Deviations (Top {top_k})", fontweight="bold")
        axes[0].set_xlabel("Feature")
        axes[0].set_ylabel("Variant Group")

        # Right: Magnitude ranking
        top_rankings = sorted(rankings, key=lambda x: x["deviation_magnitude"], reverse=True)[:5]
        feature_names = [r["feature"] for r in top_rankings]
        magnitudes = [r["deviation_magnitude"] for r in top_rankings]
        axes[1].barh(feature_names, magnitudes, color="steelblue")
        axes[1].set_xlabel("Absolute Deviation Magnitude")
        axes[1].set_title("Top 5 Discriminative Features", fontweight="bold")
        axes[1].invert_yaxis()

        png_path = output_dir / f"heatmap_variant_{int(group_id) + 1}.png"
        plt.tight_layout()
        plt.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close()

        summary_rows.append(
            {
                "group_id": int(group_id),
                "variant_number": int(group_id) + 1,
                "group_label": group_label,
                "num_cases": int(group_df[case_id_col].nunique()),
                "num_events": int(len(group_df)),
                "num_activities": int(group_df[activity_col].nunique()),
                "num_features_selected": len(rankings),
                "png_path": str(png_path),
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values("group_id", kind="stable")
    summary_path = output_dir / "heatmap_summary.csv"
    summary.to_csv(summary_path, index=False)

    rankings_df = pd.DataFrame(ranking_rows)
    rankings_path = output_dir / "heatmap_feature_rankings.csv"
    rankings_df.to_csv(rankings_path, index=False)

    metadata = {
        "dataset": spec.name,
        "process_details": spec.process_details,
        "num_variants": int(len(summary_rows)),
        "runtime_seconds": time.perf_counter() - start,
        "method": "C2_Multiview_Heatmap",
        "top_k_features": top_k,
        "feature_families": ["activity_occurrence", "transition_frequency", "time_features"],
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "summary": str(summary_path),
        "rankings": str(rankings_path),
        "metadata": str(metadata_path),
    }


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
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top features to select per variant.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = list(DATASET_SPECS) if args.dataset == "all" else [args.dataset]

    for dataset_name in selected:
        spec = DATASET_SPECS[dataset_name]
        output_dir = args.output_root / dataset_name / "c2_heatmap"
        result = _write_heatmaps(spec, output_dir, top_k=args.top_k)
        if result.get("skipped"):
            print(f"[SKIP] C2 {dataset_name}: {result['reason']}")
        else:
            print(f"[OK] C2 {dataset_name}: {result['summary']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
