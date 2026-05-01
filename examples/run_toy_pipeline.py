#!/usr/bin/env python3
"""Run the current ProVEx workflow on the repository toy CSV."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.explanation.workflow import build_provex_run, summarize_graph, write_provex_artifacts


INPUT_PATH = REPO_ROOT / "data" / "toy_rules.csv"
OUTPUT_DIR = REPO_ROOT / "examples" / "output" / "toy_pipeline"


def main() -> int:
    run = build_provex_run(INPUT_PATH, top_k=3, scorer="tfidf")
    outputs = write_provex_artifacts(
        run,
        OUTPUT_DIR,
        title="ProVEx",
        include_plot=True,
        plot_view="figure",
        process_details="Toy Process",
        start_activities=["Case Opened"],
        end_activities=["Case Closed"],
    )
    summary = summarize_graph(run.graph)

    print(f"Input: {INPUT_PATH}")
    print(f"Output directory: {OUTPUT_DIR}")
    for artifact_name, artifact_path in outputs.items():
        print(f"{artifact_name}: {artifact_path}")
    print(f"Graph summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
