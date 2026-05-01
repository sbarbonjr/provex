#!/usr/bin/env python3
"""Run the ProVEx workflow on the temporal-pattern synthetic XES log."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.explanation.workflow import build_provex_run_from_xes, summarize_graph, write_provex_artifacts
from provex.partitioning import partition_by_attribute


INPUT_PATH = REPO_ROOT / "data" / "synthetic" / "temporal_patterns" / "temporal_synthetic_log.xes"
OUTPUT_DIR = REPO_ROOT / "examples" / "output" / "temporal_synthetic_log"
CACHE_DIR = REPO_ROOT / "data" / "processed" / "candidate_cache" / "temporal_synthetic_log"

PROCESS_DETAILS = "Synthetic Temporal"


def main() -> int:
    run = build_provex_run_from_xes(
        INPUT_PATH,
        lambda traces: partition_by_attribute(traces, attribute="group_label"),
        top_k=3,
        scorer="contrastive",
        candidate_families=("declare", "structural", "temporal"),
        templates=["Init", "End", "Existence", "Response", "Precedence", "Chain Response"],
        structural_templates=["Directly Follows", "Repeated Activity"],
        temporal_templates=[
            "Long Case Duration",
            "Short Case Duration",
            "Long Mean Inter-Event Time",
            "Short Mean Inter-Event Time",
            "Long Directly-Follows Delay",
            "Short Directly-Follows Delay",
        ],
        min_support=0.6,
        candidate_cache_dir=CACHE_DIR,
        candidate_backend="declare4py",
        declare_backend_kwargs={"itemsets_support": 0.8, "silence_discovery_output": True, "n_jobs": 3},
        trace_attribute_cols=["group_label"],
    )
    outputs = write_provex_artifacts(
        run,
        OUTPUT_DIR,
        title="ProVEx",
        include_plot=True,
        plot_view="figure",
        process_details=PROCESS_DETAILS,
        start_activities=["Request Received"],
        end_activities=["Case Closed"],
    )
    summary = summarize_graph(run.graph)

    print(f"Input:            {INPUT_PATH}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Cache directory:  {CACHE_DIR}")
    for artifact_name, artifact_path in outputs.items():
        print(f"  {artifact_name}: {artifact_path}")
    print(f"Graph summary:    {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
