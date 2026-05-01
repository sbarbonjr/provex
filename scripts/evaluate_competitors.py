#!/usr/bin/env python3
"""Evaluate implemented competitor methods against synthetic ground truth and capability criteria."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from provex.evaluation.metrics import _normalize_ground_truth, compute_ground_truth_recovery
from scripts.run_benchmark import DATASET_SPECS


DEFAULT_COMPETITOR_ROOT = REPO_ROOT / "examples" / "output" / "competitors"
DEFAULT_BENCHMARK_SUMMARY = REPO_ROOT / "data" / "processed" / "benchmark" / "benchmark_summary.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "competitors" / "evaluation"


def _load_ground_truth(dataset_name: str) -> pd.DataFrame | None:
    spec = DATASET_SPECS[dataset_name]
    if spec.ground_truth_path is None:
        return None
    return _normalize_ground_truth(pd.read_csv(spec.ground_truth_path))


def _load_metadata(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_c3_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["parsed"] = frame["rule"].apply(lambda rule: rule.partition("|"))
    frame["template"] = frame["parsed"].apply(lambda item: item[0].strip())
    frame["activities"] = frame["activities"].apply(
        lambda value: tuple(ast.literal_eval(value)) if isinstance(value, str) else tuple(value)
    )
    frame["count"] = frame["satisfied_cases"]
    frame["community_id"] = frame["community_id"].astype(int)
    return frame


def _dfg_match_ground_truth(edges: pd.DataFrame, ground_truth_df: pd.DataFrame) -> dict[str, float]:
    if edges.empty or ground_truth_df.empty:
        return {
            "m10_precision_recovered_patterns": float("nan"),
            "m11_recall_recovered_patterns": float("nan"),
            "m12_mean_rank_planted_patterns": float("nan"),
        }

    gt = ground_truth_df.copy()
    gt["activities"] = gt["benchmark_activities"].apply(tuple)
    gt = gt[gt["benchmark_template"].isin(["Chain Response", "Directly Follows"])].copy()
    if gt.empty:
        return {
            "m10_precision_recovered_patterns": float("nan"),
            "m11_recall_recovered_patterns": float("nan"),
            "m12_mean_rank_planted_patterns": float("nan"),
        }

    ranked = edges.copy()
    ranked = ranked.sort_values(["group_id", "weight"], ascending=[True, False], kind="stable").reset_index(drop=True)
    ranked["rank"] = ranked.groupby("group_id").cumcount() + 1
    ranked["group_label"] = ranked["group_label"].astype(str)
    ranked["template"] = "Directly Follows"
    ranked["activities"] = list(zip(ranked["source"], ranked["target"]))

    matches = ranked.merge(
        gt[["group_label", "activities"]],
        on=["group_label", "activities"],
        how="inner",
    )
    precision = len(matches) / len(ranked) if len(ranked) else 0.0
    recall = (
        matches[["group_label", "activities"]].drop_duplicates().shape[0]
        / gt[["group_label", "activities"]].drop_duplicates().shape[0]
        if len(gt)
        else 0.0
    )
    mean_rank = float(matches["rank"].mean()) if not matches.empty else float("nan")
    return {
        "m10_precision_recovered_patterns": float(precision),
        "m11_recall_recovered_patterns": float(recall),
        "m12_mean_rank_planted_patterns": mean_rank,
    }


def _evaluate_c3(dataset_name: str, competitor_root: Path) -> dict[str, object] | None:
    combined_path = competitor_root / dataset_name / "c3_flat_declare" / "declare_all_variants.csv"
    metadata_path = competitor_root / dataset_name / "c3_flat_declare" / "metadata.json"
    if not combined_path.exists():
        return None

    predictions = _load_c3_predictions(combined_path)
    metadata = _load_metadata(metadata_path)
    ground_truth_df = _load_ground_truth(dataset_name)
    recovery = (
        compute_ground_truth_recovery(predictions, predictions, ground_truth_df)
        if ground_truth_df is not None
        else {
            "m10_precision_recovered_patterns": float("nan"),
            "m11_recall_recovered_patterns": float("nan"),
            "m12_mean_rank_planted_patterns": float("nan"),
        }
    )
    return {
        "dataset": dataset_name,
        "method": "c3_flat_declare",
        "num_output_artifacts": float(1 + predictions["community_id"].nunique()),
        "num_explanations": float(len(predictions)),
        "cross_variant_unified_view": 0.0,
        "constraint_level_explanation": 1.0,
        "relevance_ranking": "support_only",
        "temporal_perspective": 0.0,
        "actionability": 1.0,
        "runtime_total": metadata.get("runtime_seconds"),
        **recovery,
    }


def _evaluate_c1(dataset_name: str, competitor_root: Path) -> dict[str, object] | None:
    summary_path = competitor_root / dataset_name / "c1_dfg" / "dfg_summary.csv"
    edges_path = competitor_root / dataset_name / "c1_dfg" / "dfg_edges.csv"
    metadata_path = competitor_root / dataset_name / "c1_dfg" / "metadata.json"
    if not summary_path.exists() or not edges_path.exists():
        return None

    summary = pd.read_csv(summary_path)
    edges = pd.read_csv(edges_path)
    metadata = _load_metadata(metadata_path)
    ground_truth_df = _load_ground_truth(dataset_name)
    recovery = (
        _dfg_match_ground_truth(edges, ground_truth_df)
        if ground_truth_df is not None
        else {
            "m10_precision_recovered_patterns": float("nan"),
            "m11_recall_recovered_patterns": float("nan"),
            "m12_mean_rank_planted_patterns": float("nan"),
        }
    )
    return {
        "dataset": dataset_name,
        "method": "c1_dfg",
        "num_output_artifacts": float(len(summary)),
        "num_explanations": float(len(edges)),
        "cross_variant_unified_view": 0.0,
        "constraint_level_explanation": 0.0,
        "relevance_ranking": "none",
        "temporal_perspective": 0.0,
        "actionability": 0.0,
        "runtime_total": metadata.get("runtime_seconds"),
        **recovery,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASET_SPECS.keys()], default="all")
    parser.add_argument("--competitor-root", type=Path, default=DEFAULT_COMPETITOR_ROOT)
    parser.add_argument("--benchmark-summary", type=Path, default=DEFAULT_BENCHMARK_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = list(DATASET_SPECS) if args.dataset == "all" else [args.dataset]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    competitor_rows: list[dict[str, object]] = []
    for dataset_name in selected:
        c3_row = _evaluate_c3(dataset_name, args.competitor_root)
        if c3_row is not None:
            competitor_rows.append(c3_row)
        c1_row = _evaluate_c1(dataset_name, args.competitor_root)
        if c1_row is not None:
            competitor_rows.append(c1_row)

    competitor_df = pd.DataFrame(competitor_rows)
    competitor_path = args.output_dir / "competitor_evaluation.csv"
    competitor_df.to_csv(competitor_path, index=False)

    benchmark = pd.read_csv(args.benchmark_summary)
    benchmark_subset = benchmark[
        [
            "dataset",
            "scorer",
            "m1_exclusivity",
            "m2_contrast_strength",
            "m3_macro_f1",
            "m3_balanced_accuracy",
            "graph_density",
            "runtime_total",
            "m10_precision_recovered_patterns",
            "m11_recall_recovered_patterns",
            "m12_mean_rank_planted_patterns",
        ]
    ].rename(columns={"scorer": "method"})
    benchmark_subset["constraint_level_explanation"] = 1.0
    benchmark_subset["cross_variant_unified_view"] = 1.0
    benchmark_subset["relevance_ranking"] = benchmark_subset["method"].map(
        {
            "frequency": "support_only",
            "tfidf": "tfidf",
            "contrastive": "contrastive",
        }
    )
    benchmark_subset["temporal_perspective"] = benchmark_subset["dataset"].isin(
        ["request_for_payment", "road_fines", "synthetic_log", "temporal_synthetic_log"]
    ).astype(float)
    benchmark_subset["actionability"] = 1.0

    # Load C2 heatmap evaluation results if they exist
    c2_path = args.output_dir / "c2_heatmap_evaluation.csv"
    c2_df = pd.read_csv(c2_path) if c2_path.exists() else pd.DataFrame()

    # Merge all competitor data
    if not c2_df.empty:
        comparison = pd.concat([benchmark_subset, competitor_df, c2_df], ignore_index=True, sort=False)
    else:
        comparison = pd.concat([benchmark_subset, competitor_df], ignore_index=True, sort=False)

    comparison_path = args.output_dir / "competitor_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    capability = comparison[
        [
            "dataset",
            "method",
            "constraint_level_explanation",
            "cross_variant_unified_view",
            "relevance_ranking",
            "temporal_perspective",
            "actionability",
        ]
    ].drop_duplicates()
    capability_path = args.output_dir / "capability_matrix.csv"
    capability.to_csv(capability_path, index=False)

    print(f"[OK] Wrote {competitor_path}")
    print(f"[OK] Wrote {comparison_path}")
    print(f"[OK] Wrote {capability_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
