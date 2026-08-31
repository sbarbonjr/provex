#!/usr/bin/env python3
"""Run a compact 3x3 parameter sensitivity analysis for ProVEx."""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import pandas as pd

from provex.candidates import candidates_to_rule_occurrences, filter_candidate_universe
from provex.evaluation.benchmark import (
    BenchmarkContext,
    _full_scored_for_scorer,
    _normalize_scored_reference,
    _reference_frame_for_scorer,
    build_benchmark_context,
)
from provex.evaluation.metrics import (
    compute_ground_truth_recovery,
    compute_selection_metrics,
    compute_trace_level_metrics,
    enrich_explanations_with_reference,
)
from provex.explanation.workflow import build_provex_run_from_candidates
from provex.scoring.contrastive import score_candidates_contrastively
from scripts.run_benchmark import DATASET_SPECS


DEFAULT_DATASETS = ("sepsis_clustered", "road_fines")
DEFAULT_TOP_K_VALUES = (2, 3, 4)
CV_COLUMNS = ("m3_macro_f1", "m1_exclusivity", "m2_contrast_strength")


def _coefficient_of_variation(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float("nan")
    mean_value = float(values.mean())
    if math.isclose(mean_value, 0.0, abs_tol=1e-12):
        return float("nan")
    return float(values.std(ddof=0) / mean_value)


def _stability_label(cv_value: float) -> str:
    if math.isnan(cv_value):
        return "n/a"
    if cv_value < 0.10:
        return "stable"
    if cv_value > 0.20:
        return "sensitive"
    return "moderate"


def _theta_grid(default_min_support: float) -> tuple[float, float, float]:
    values = [
        max(0.05, round(default_min_support - 0.10, 2)),
        round(default_min_support, 2),
        min(0.95, round(default_min_support + 0.10, 2)),
    ]
    return tuple(values)


def _heatmap_title(dataset_name: str) -> str:
    labels = {
        "sepsis_clustered": "Sepsis (clustered)",
        "road_fines": "Road Fines",
    }
    return labels.get(dataset_name, dataset_name.replace("_", " ").title())


def _plot_macro_f1_heatmap(
    grid: pd.DataFrame,
    *,
    dataset_name: str,
    output_path: Path,
) -> None:
    pivot = grid.pivot(index="min_support", columns="top_k", values="m3_macro_f1")
    pivot = pivot.sort_index().sort_index(axis=1)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    image = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(value) for value in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{value:.2f}" for value in pivot.index])
    ax.set_xlabel("m (top-k)")
    ax.set_ylabel(r"$\theta_{\min}$")
    ax.set_title(f"Macro-F1 Sensitivity ({_heatmap_title(dataset_name)})", fontweight="bold")

    for row_index, theta in enumerate(pivot.index):
        for column_index, top_k in enumerate(pivot.columns):
            value = pivot.loc[theta, top_k]
            if pd.isna(value):
                text = "n/a"
                text_color = "#222222"
            else:
                text = f"{value:.3f}"
                rgba = image.cmap(image.norm(value))
                red, green, blue = rgba[:3]
                luminance = 0.299 * red + 0.587 * green + 0.114 * blue
                text_color = "white" if luminance < 0.5 else "black"
            ax.text(
                column_index,
                row_index,
                text,
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Macro-F1")
    colorbar.formatter = FormatStrFormatter(
        "%.5f" if pivot.max().max() - pivot.min().min() < 0.001 else "%.2f"
    )
    colorbar.update_ticks()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(DATASET_SPECS),
        dest="datasets",
        help="Datasets to include. Defaults to Sepsis (clustered) and Road Fines.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "parameter_sensitivity",
        help="Directory where sensitivity outputs will be written.",
    )
    parser.add_argument(
        "--stability-resamples",
        type=int,
        default=0,
        help="Optional stability resamples override. Defaults to 0 for a fast grid run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected_datasets = args.datasets or list(DEFAULT_DATASETS)

    grid_rows: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []

    for dataset_name in selected_datasets:
        base_spec = DATASET_SPECS[dataset_name]
        theta_values = _theta_grid(base_spec.min_support)
        base_context_spec = replace(
            base_spec,
            name=f"{dataset_name}__theta_{min(theta_values):.2f}",
            min_support=min(theta_values),
            stability_resamples=args.stability_resamples,
        )
        base_context = build_benchmark_context(base_context_spec)
        group_label_map = (
            base_context.candidates[["group_id", "group_label"]]
            .drop_duplicates()
            .rename(columns={"group_id": "community_id"})
        )

        for min_support in theta_values:
            filtered_candidates = filter_candidate_universe(
                base_context.candidates,
                min_support,
            )
            context_spec = replace(
                base_context_spec,
                name=f"{dataset_name}__theta_{min_support:.2f}",
                min_support=min_support,
            )
            context = BenchmarkContext(
                spec=context_spec,
                rule_occurrences=candidates_to_rule_occurrences(filtered_candidates),
                reference_frame=_normalize_scored_reference(
                    score_candidates_contrastively(filtered_candidates),
                    group_label_map=group_label_map,
                ),
                traces=base_context.traces,
                partition=base_context.partition,
                candidates=filtered_candidates,
                runtime_seconds=base_context.runtime_seconds,
                memory_megabytes=base_context.memory_megabytes,
            )
            reference_frame = _reference_frame_for_scorer(context, "contrastive")
            full_scored = _full_scored_for_scorer(context, "contrastive")
            runtime_total = (
                float(sum(context.runtime_seconds.values()))
                if context.runtime_seconds
                else float("nan")
            )

            for top_k in DEFAULT_TOP_K_VALUES:
                run = build_provex_run_from_candidates(
                    context.candidates,
                    top_k=top_k,
                    scorer="contrastive",
                    source_path=context_spec.source_path,
                )
                enriched = enrich_explanations_with_reference(run.explanations, reference_frame)

                metrics = {
                    "dataset": context_spec.name,
                    "scorer": "contrastive",
                    "base_dataset": dataset_name,
                    "min_support": min_support,
                    "top_k": top_k,
                    "runtime_total": runtime_total,
                }
                metrics.update(compute_selection_metrics(enriched, run.graph))
                metrics.update(
                    compute_trace_level_metrics(
                        enriched,
                        context.traces,
                        context.partition.to_frame() if context.partition is not None else None,
                    )
                )
                metrics.update(
                    compute_ground_truth_recovery(
                        enriched,
                        full_scored,
                        context_spec.ground_truth_path,
                    )
                )
                grid_rows.append(pd.DataFrame([metrics]))
                print(f"[OK] {dataset_name}: theta_min={min_support:.2f}, m={top_k}")

        dataset_grid = pd.concat(
            [frame for frame in grid_rows if frame["base_dataset"].iloc[0] == dataset_name],
            ignore_index=True,
        )
        dataset_grid = dataset_grid.sort_values(["min_support", "top_k"], kind="stable")

        for metric_name in CV_COLUMNS:
            cv_value = _coefficient_of_variation(dataset_grid[metric_name])
            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "metric": metric_name,
                    "mean": float(dataset_grid[metric_name].mean()),
                    "std": float(dataset_grid[metric_name].std(ddof=0)),
                    "cv": cv_value,
                    "stability": _stability_label(cv_value),
                }
            )

        heatmap_path = args.output_dir / f"{dataset_name}_macro_f1_heatmap.png"
        _plot_macro_f1_heatmap(dataset_grid, dataset_name=dataset_name, output_path=heatmap_path)

    combined = pd.concat(grid_rows, ignore_index=True)
    combined = combined.sort_values(["base_dataset", "min_support", "top_k"], kind="stable")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid_path = args.output_dir / "parameter_sensitivity_grid.csv"
    combined.to_csv(grid_path, index=False)

    cv_summary = pd.DataFrame(summary_rows).sort_values(["dataset", "metric"], kind="stable")
    cv_path = args.output_dir / "parameter_sensitivity_cv_summary.csv"
    cv_summary.to_csv(cv_path, index=False)

    paper_table = combined[
        [
            "base_dataset",
            "min_support",
            "top_k",
            "m3_macro_f1",
            "m1_exclusivity",
            "m2_contrast_strength",
        ]
    ].rename(
        columns={
            "base_dataset": "dataset",
            "min_support": "theta_min",
            "top_k": "m",
            "m3_macro_f1": "Macro-F1",
            "m1_exclusivity": "M1",
            "m2_contrast_strength": "M2",
        }
    )
    paper_table_path = args.output_dir / "parameter_sensitivity_paper_table.csv"
    paper_table.to_csv(paper_table_path, index=False)

    print(f"[OK] Wrote {grid_path}")
    print(f"[OK] Wrote {cv_path}")
    print(f"[OK] Wrote {paper_table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
