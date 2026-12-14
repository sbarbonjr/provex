#!/usr/bin/env python3
"""Regenerate manuscript swimlanes with complete supports and MMR selection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.candidates import filter_candidate_universe
from provex.evaluation.benchmark import build_benchmark_context
from provex.explanation.workflow import build_provex_run_from_candidates
from provex.reporting.summaries import summarize_explanations_markdown
from provex.reporting.tables import export_ranked_explanations_csv
from provex.visualization.matplotlib_graph import plot_provex_swimlane, save_provex_figure
from scripts.run_benchmark import DATASET_SPECS
from scripts.run_revision_experiments import _uniform_full_spec


FIGURES = {
    "temporal_synthetic_log": (
        "temporal_synthetic_log_provex.png",
        "ProVEx — 4 groups (mixed structural–temporal synthetic log)",
    ),
    "road_fines": (
        "road_fines_provex.png",
        "ProVEx — 4 groups (Road Fines outcomes)",
    ),
    "sepsis_clustered": (
        "sepsis_clustered_provex.png",
        "ProVEx — 3 groups (clustered Sepsis)",
    ),
    "bpi_2017": (
        "bpi_2017_provex.png",
        "ProVEx — 6 groups (BPI 2017 trace variants)",
    ),
}


def _display_group_labels(dataset: str, candidates) -> dict[int, str]:
    labels = {
        int(row.group_id): str(row.group_label).replace("_", " ").title()
        for row in candidates[["group_id", "group_label"]].drop_duplicates().itertuples()
    }
    if dataset == "bpi_2017":
        return {group_id: f"Trace variant {group_id + 1}" for group_id in labels}
    if dataset == "temporal_synthetic_log":
        return labels
    return labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--candidate-output", type=Path, required=True)
    parser.add_argument(
        "--artifact-output",
        type=Path,
        help="Optional directory for one browsable figure/CSV/summary bundle per dataset.",
    )
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    args.candidate_output.mkdir(parents=True, exist_ok=True)

    for dataset, (filename, title) in FIGURES.items():
        spec = _uniform_full_spec(dataset, inner_workers=4)
        candidate_path = args.candidate_output / f"{dataset}.csv"
        if candidate_path.exists():
            candidates = pd.read_csv(candidate_path)
        else:
            context = build_benchmark_context(spec)
            candidates = filter_candidate_universe(
                context.candidates,
                DATASET_SPECS[dataset].min_support,
            )
            candidates.to_csv(candidate_path, index=False)
        run = build_provex_run_from_candidates(
            candidates,
            top_k=3,
            scorer="contrastive",
            source_path=spec.source_path,
        )
        figure = plot_provex_swimlane(
            run.graph,
            activity_freq=run.activity_frequency_by_variant,
            title=title,
            group_labels=_display_group_labels(dataset, candidates),
        )
        output = args.assets / filename
        save_provex_figure(figure, output, fmt="png")
        if args.artifact_output is not None:
            artifact_dir = args.artifact_output / dataset
            artifact_dir.mkdir(parents=True, exist_ok=True)
            export_ranked_explanations_csv(
                run.explanations,
                artifact_dir / "ranked_explanations.csv",
            )
            summary = summarize_explanations_markdown(
                run.explanations,
                scorer=run.scorer,
                top_k=run.top_k,
                source_path=candidate_path,
            )
            (artifact_dir / "summary.md").write_text(summary, encoding="utf-8")
            save_provex_figure(figure, artifact_dir / "provex.png", fmt="png")
            save_provex_figure(figure, artifact_dir / "provex.svg", fmt="svg")
        print(f"{dataset}: {len(run.explanations)} explanations -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
