#!/usr/bin/env python3
"""
Generate comprehensive competitor comparison analysis and visualizations.

Produces:
1. Side-by-side qualitative comparisons of methods on a focal dataset
2. Capability matrix table
3. Scalability comparison graphs
4. Planted pattern recovery metrics
5. Recommendation decision tree

Usage:
    python scripts/analyze_competitor_comparison.py --dataset road_fines
    python scripts/analyze_competitor_comparison.py --dataset synthetic_log --output-dir /path/to/output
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
import matplotlib.pyplot as plt
import seaborn as sns

from scripts.run_benchmark import DATASET_SPECS


DEFAULT_COMPETITOR_ROOT = REPO_ROOT / "examples" / "output" / "competitors"
DEFAULT_EVAL_ROOT = REPO_ROOT / "data" / "processed" / "competitors" / "evaluation"


def load_competitor_results(eval_root: Path) -> pd.DataFrame | None:
    """Load combined competitor evaluation results."""
    path = eval_root / "competitor_comparison.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def load_c2_results(eval_root: Path) -> pd.DataFrame | None:
    """Load C2-specific evaluation results."""
    path = eval_root / "c2_heatmap_evaluation.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def generate_capability_matrix(df: pd.DataFrame, output_path: Path) -> None:
    """Create capability comparison matrix visualization."""
    dimensions = [
        "constraint_level_explanation",
        "cross_variant_unified_view",
        "temporal_perspective",
        "actionability",
    ]

    # Select relevant methods and dimensions
    matrix_data = df[["method"] + dimensions].copy()
    matrix_data = matrix_data.drop_duplicates(subset=["method"], keep="first")
    matrix_data = matrix_data.set_index("method")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        matrix_data,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        cbar_kws={"label": "Support Level"},
        ax=ax,
        vmin=0,
        vmax=1,
    )
    ax.set_title("Competitor Capability Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Feature Dimension", fontsize=12)
    ax.set_ylabel("Method", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Capability matrix: {output_path}")


def generate_scalability_comparison(df: pd.DataFrame, output_path: Path) -> None:
    """Compare runtime and output size across methods."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Runtime comparison
    runtime_df = df[["dataset", "method", "runtime_total"]].copy()
    runtime_df = runtime_df.dropna(subset=["runtime_total"])
    if not runtime_df.empty:
        pivot_runtime = runtime_df.pivot_table(
            index="dataset", columns="method", values="runtime_total", aggfunc="first"
        )
        pivot_runtime.plot(kind="bar", ax=axes[0], width=0.8)
        axes[0].set_title("Runtime Comparison (seconds)", fontweight="bold")
        axes[0].set_ylabel("Runtime (s)")
        axes[0].set_xlabel("Dataset")
        axes[0].legend(title="Method", bbox_to_anchor=(1.05, 1), loc="upper left")
        axes[0].tick_params(axis="x", rotation=45)

    # Output artifact count
    artifact_df = df[["dataset", "method", "num_explanations"]].copy()
    artifact_df = artifact_df.dropna(subset=["num_explanations"])
    if not artifact_df.empty:
        pivot_artifacts = artifact_df.pivot_table(
            index="dataset", columns="method", values="num_explanations", aggfunc="first"
        )
        pivot_artifacts.plot(kind="bar", ax=axes[1], width=0.8, logy=True)
        axes[1].set_title("Output Explanations (log scale)", fontweight="bold")
        axes[1].set_ylabel("Num Explanations (log)")
        axes[1].set_xlabel("Dataset")
        axes[1].legend(title="Method", bbox_to_anchor=(1.05, 1), loc="upper left")
        axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Scalability comparison: {output_path}")


def generate_precision_recall_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Create precision vs recall scatter plot for planted pattern recovery."""
    recovery_df = df[
        [
            "dataset",
            "method",
            "m10_precision_recovered_patterns",
            "m11_recall_recovered_patterns",
        ]
    ].copy()
    recovery_df = recovery_df.dropna()

    if recovery_df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 7))

    methods = recovery_df["method"].unique()
    colors = sns.color_palette("husl", len(methods))

    for method, color in zip(methods, colors):
        method_data = recovery_df[recovery_df["method"] == method]
        ax.scatter(
            method_data["m10_precision_recovered_patterns"],
            method_data["m11_recall_recovered_patterns"],
            label=method,
            s=200,
            alpha=0.7,
            color=color,
        )

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Precision (Planted Pattern Recovery)", fontsize=12)
    ax.set_ylabel("Recall (Planted Pattern Recovery)", fontsize=12)
    ax.set_title("Competitor Performance: Precision vs Recall", fontweight="bold", fontsize=14)
    ax.legend(title="Method", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Precision-recall plot: {output_path}")


def generate_capability_summary_table(df: pd.DataFrame, output_path: Path) -> None:
    """Generate a formatted text table of capabilities."""
    capability_cols = [
        "constraint_level_explanation",
        "cross_variant_unified_view",
        "relevance_ranking",
        "temporal_perspective",
        "actionability",
    ]

    summary = df[["method"] + capability_cols].copy()
    summary = summary.drop_duplicates(subset=["method"], keep="first")

    summary_text = summary.to_string(index=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        f"Competitor Capability Summary\n"
        f"{'='*80}\n\n"
        f"{summary_text}\n\n"
        f"Legend:\n"
        f"  constraint_level_explanation: 1.0 = DECLARE constraints, 0.0 = edges/features\n"
        f"  cross_variant_unified_view: 1.0 = all groups in one view, 0.0 = separate views\n"
        f"  relevance_ranking: none/support_only/tfidf/contrastive/statistical_deviation\n"
        f"  temporal_perspective: 1.0 = timing features, 0.0 = structural only\n"
        f"  actionability: 1.0 = BPMS/conformance checker compatible, 0.0 = not compatible\n"
    )
    print(f"[OK] Capability summary: {output_path}")


def generate_focal_dataset_summary(
    dataset_name: str,
    competitor_root: Path,
    output_dir: Path,
) -> dict[str, object]:
    """
    Produce a detailed comparison of all methods on a focal dataset.
    Suitable for inclusion in paper results section.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    spec = DATASET_SPECS.get(dataset_name)
    if spec is None:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    summary = {
        "dataset": dataset_name,
        "num_traces": spec.num_traces,
        "num_activities": spec.num_activities,
        "process_details": spec.process_details,
        "methods": {},
    }

    # C1: DFG
    c1_path = competitor_root / dataset_name / "c1_dfg" / "dfg_summary.csv"
    if c1_path.exists():
        c1_summary = pd.read_csv(c1_path)
        summary["methods"]["C1_DFG"] = {
            "num_variants": int(len(c1_summary)),
            "total_edges": int(c1_summary["num_edges"].sum()),
            "avg_edges_per_variant": float(c1_summary["num_edges"].mean()),
        }

    # C3: Flat DECLARE
    c3_path = competitor_root / dataset_name / "c3_flat_declare" / "declare_all_variants.csv"
    if c3_path.exists():
        c3_df = pd.read_csv(c3_path)
        summary["methods"]["C3_FlatDECLARE"] = {
            "num_variants": int(c3_df["community_id"].nunique()),
            "total_constraints": int(len(c3_df)),
            "avg_constraints_per_variant": float(
                c3_df.groupby("community_id").size().mean()
            ),
        }

    # C2: Heatmap
    c2_path = competitor_root / dataset_name / "c2_heatmap" / "heatmap_summary.csv"
    if c2_path.exists():
        c2_summary = pd.read_csv(c2_path)
        summary["methods"]["C2_Heatmap"] = {
            "num_variants": int(len(c2_summary)),
            "total_features": int(c2_summary["num_features_selected"].sum()),
            "avg_features_per_variant": float(c2_summary["num_features_selected"].mean()),
        }

    # ProVEx variants (from benchmark results)
    summary["methods"]["ProVEx_Contrastive"] = {
        "num_variants": "TBD",
        "total_constraints": "TBD",
        "avg_constraints_per_variant": "TBD",
    }

    # Write to JSON
    summary_path = output_dir / f"{dataset_name}_focal_comparison.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[OK] Focal dataset summary: {summary_path}")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Focal dataset for detailed comparison",
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=DEFAULT_EVAL_ROOT,
        help="Root directory of evaluation results",
    )
    parser.add_argument(
        "--competitor-root",
        type=Path,
        default=DEFAULT_COMPETITOR_ROOT,
        help="Root directory of competitor outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for visualizations (defaults to eval-root/comparisons)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir or (args.eval_root / "comparisons")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"Competitor Comparison Analysis")
    print(f"Dataset: {args.dataset}")
    print(f"Output: {output_dir}")
    print(f"{'='*70}\n")

    # Load all results
    df = load_competitor_results(args.eval_root)
    if df is None:
        print("[ERROR] No competitor evaluation results found")
        print(f"  Expected: {args.eval_root / 'competitor_comparison.csv'}")
        return 1

    # Generate visualizations
    generate_capability_matrix(df, output_dir / "capability_matrix.png")
    generate_scalability_comparison(df, output_dir / "scalability_comparison.png")
    generate_precision_recall_plot(df, output_dir / "precision_recall.png")
    generate_capability_summary_table(df, output_dir / "capability_summary.txt")

    # Focal dataset analysis
    try:
        focal_summary = generate_focal_dataset_summary(
            args.dataset, args.competitor_root, output_dir
        )
        print(f"\nFocal Dataset Summary ({args.dataset}):")
        print(json.dumps(focal_summary, indent=2))
    except Exception as e:
        print(f"[WARN] Could not generate focal dataset summary: {e}")

    print(f"\n{'='*70}")
    print(f"[SUCCESS] Comparison analysis complete")
    print(f"Output directory: {output_dir}")
    print(f"{'='*70}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
