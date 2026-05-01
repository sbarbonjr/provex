#!/usr/bin/env python3
"""Evaluate C2 multiview heatmap against ground truth using feature deviation matching.

This script evaluates how well the C2 heatmap method (Grigore et al. 2025)
recovers planted patterns by matching activity/transition features
with the highest deviation magnitudes against ground-truth constraints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from provex.evaluation.metrics import _normalize_ground_truth
from scripts.run_benchmark import DATASET_SPECS


DEFAULT_COMPETITOR_ROOT = REPO_ROOT / "examples" / "output" / "competitors"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "competitors" / "evaluation"


def _load_ground_truth(dataset_name: str) -> pd.DataFrame | None:
    """Load normalized ground truth patterns."""
    spec = DATASET_SPECS[dataset_name]
    if spec.ground_truth_path is None:
        return None
    return _normalize_ground_truth(pd.read_csv(spec.ground_truth_path))


def _load_metadata(path: Path) -> dict[str, object]:
    """Load metadata JSON."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _heatmap_match_ground_truth(
    rankings_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame,
) -> dict[str, float]:
    """
    Match C2 feature rankings against planted patterns.

    Matching strategy:
    - Activity feature "act_X" matches Existence(X) or Absence(X)
    - Transition feature "trans_X_to_Y" matches ChainResponse(X,Y) or Sequence(X,Y)
    - Time feature "duration_sec" matches temporal constraints

    Top-k ranking is based on absolute deviation magnitude.
    """
    if rankings_df.empty or ground_truth_df.empty:
        return {
            "m10_precision_recovered_patterns": float("nan"),
            "m11_recall_recovered_patterns": float("nan"),
            "m12_mean_rank_planted_patterns": float("nan"),
        }

    gt = ground_truth_df.copy()

    # Prepare ground truth
    gt_by_group = {}
    for group_label, group_rows in gt.groupby("group_label"):
        patterns = []
        for _, row in group_rows.iterrows():
            pattern = {
                "template": row["benchmark_template"],
                "activities": tuple(row["benchmark_activities"])
                    if isinstance(row["benchmark_activities"], (list, tuple))
                    else (row["benchmark_activities"],),
            }
            patterns.append(pattern)
        gt_by_group[str(group_label)] = patterns

    # Prepare C2 rankings
    c2_by_group = {}
    for group_label, group_rankings in rankings_df.groupby("group_label"):
        ranked = group_rankings.sort_values("deviation_magnitude", ascending=False)
        explanations = []
        for rank, (_, row) in enumerate(ranked.iterrows(), start=1):
            feature = row["feature"]
            explanation = {
                "feature": feature,
                "rank": rank,
                "deviation_magnitude": row["deviation_magnitude"],
            }

            # Parse feature into synthetic constraint for matching
            if feature.startswith("act_"):
                activity = feature[4:]  # Remove "act_" prefix
                # Match to Existence or Absence
                explanation["inferred_patterns"] = [
                    {"template": "Existence", "activities": (activity,)},
                    {"template": "Absence", "activities": (activity,)},
                ]
            elif feature.startswith("trans_"):
                # Parse "trans_X_to_Y"
                parts = feature[6:].split("_to_")
                if len(parts) == 2:
                    source, target = parts
                    explanation["inferred_patterns"] = [
                        {"template": "ChainResponse", "activities": (source, target)},
                        {"template": "Sequence", "activities": (source, target)},
                    ]
                else:
                    explanation["inferred_patterns"] = []
            elif "duration" in feature or "time" in feature:
                # Temporal features match duration-based patterns in ground truth
                # duration_sec and avg_inter_event_time can indicate:
                # - Short/Long case duration
                # - Initial/Long delays between activities
                explanation["inferred_patterns"] = [
                    {"template": "Short Case Duration", "activities": ("case_duration_seconds",)},
                    {"template": "Long Case Duration", "activities": ("case_duration_seconds",)},
                    {"template": "Duration Tight", "activities": ("case_duration_seconds",)},
                    {"template": "Duration Medium", "activities": ("case_duration_seconds",)},
                    {"template": "Duration Long", "activities": ("case_duration_seconds",)},
                    {"template": "Initial Delay", "activities": tuple()},
                    {"template": "Long Directly-Follows Delay", "activities": tuple()},
                ]
            else:
                explanation["inferred_patterns"] = []

            explanations.append(explanation)
        c2_by_group[str(group_label)] = explanations

    # Compute precision, recall, and mean rank of recovered planted patterns
    matched_count = 0
    total_predictions = 0
    total_gt = 0
    rank_sum = 0.0

    for group_label, gt_patterns in gt_by_group.items():
        c2_explanations = c2_by_group.get(group_label, [])
        total_gt += len(gt_patterns)
        total_predictions += len(c2_explanations)

        for gt_pattern in gt_patterns:
            for c2_exp in c2_explanations:
                # Check if any inferred pattern matches the GT pattern
                for inferred in c2_exp.get("inferred_patterns", []):
                    if (
                        inferred["template"] == gt_pattern["template"]
                        and inferred["activities"] == gt_pattern["activities"]
                    ):
                        matched_count += 1
                        rank_sum += float(c2_exp["rank"])
                        break

    precision = matched_count / total_predictions if total_predictions > 0 else 0.0
    recall = matched_count / total_gt if total_gt > 0 else 0.0
    mean_rank = rank_sum / matched_count if matched_count > 0 else float("nan")

    return {
        "m10_precision_recovered_patterns": float(precision),
        "m11_recall_recovered_patterns": float(recall),
        "m12_mean_rank_planted_patterns": float(mean_rank),
    }


def _evaluate_c2(dataset_name: str, competitor_root: Path) -> dict[str, object] | None:
    """Evaluate C2 on a given dataset."""
    summary_path = competitor_root / dataset_name / "c2_heatmap" / "heatmap_summary.csv"
    rankings_path = competitor_root / dataset_name / "c2_heatmap" / "heatmap_feature_rankings.csv"
    metadata_path = competitor_root / dataset_name / "c2_heatmap" / "metadata.json"

    if not summary_path.exists() or not rankings_path.exists():
        return None

    summary = pd.read_csv(summary_path)
    rankings = pd.read_csv(rankings_path)
    metadata = _load_metadata(metadata_path)
    ground_truth_df = _load_ground_truth(dataset_name)

    recovery = (
        _heatmap_match_ground_truth(rankings, ground_truth_df)
        if ground_truth_df is not None
        else {
            "m10_precision_recovered_patterns": float("nan"),
            "m11_recall_recovered_patterns": float("nan"),
            "m12_mean_rank_planted_patterns": float("nan"),
        }
    )

    return {
        "dataset": dataset_name,
        "method": "c2_heatmap",
        "num_output_artifacts": float(len(summary)),
        "num_explanations": float(len(rankings)),
        "cross_variant_unified_view": 0.0,
        "constraint_level_explanation": 0.0,
        "relevance_ranking": "statistical_deviation",
        "temporal_perspective": 1.0,
        "actionability": 0.0,
        "runtime_total": metadata.get("runtime_seconds"),
        **recovery,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASET_SPECS.keys()], default="all")
    parser.add_argument("--competitor-root", type=Path, default=DEFAULT_COMPETITOR_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = list(DATASET_SPECS) if args.dataset == "all" else [args.dataset]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    c2_rows: list[dict[str, object]] = []
    for dataset_name in selected:
        c2_row = _evaluate_c2(dataset_name, args.competitor_root)
        if c2_row is not None:
            c2_rows.append(c2_row)
            print(f"[OK] C2 {dataset_name}: {c2_row['method']}")
        else:
            print(f"[SKIP] C2 {dataset_name}: outputs not found")

    if c2_rows:
        c2_df = pd.DataFrame(c2_rows)
        c2_path = args.output_dir / "c2_heatmap_evaluation.csv"
        c2_df.to_csv(c2_path, index=False)
        print(f"\n[SUMMARY] C2 evaluation results written to {c2_path}")
        print(c2_df.to_string(index=False))
    else:
        print("[WARN] No C2 results to evaluate")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
