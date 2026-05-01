#!/usr/bin/env python3
"""Run the ProVEx workflow on the prepared Sepsis event log."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.data.logs import build_trace_table
from provex.explanation.workflow import build_provex_run_from_traces, summarize_graph, write_provex_artifacts
from provex.partitioning import partition_by_attribute


INPUT_PATH = REPO_ROOT / "data" / "interim" / "sepsis" / "sepsis_events.csv"
OUTPUT_DIR = REPO_ROOT / "examples" / "output" / "sepsis"
CACHE_DIR = REPO_ROOT / "data" / "processed" / "candidate_cache" / "sepsis"

PROCESS_DETAILS = "Sepsis"


def main() -> int:
    events = pd.read_csv(INPUT_PATH)
    traces = build_trace_table(events, trace_attribute_cols=["outcome_group"])
    partition = partition_by_attribute(traces, attribute="outcome_group")
    run = build_provex_run_from_traces(
        traces,
        partition,
        top_k=3,
        scorer="contrastive",
        candidate_families=("declare", "structural"),
        templates=["Init", "End", "Existence", "Response", "Precedence", "Chain Response"],
        structural_templates=["Directly Follows", "Repeated Activity"],
        min_support=0.6,
        candidate_cache_dir=CACHE_DIR,
        candidate_backend="declare4py",
        declare_backend_kwargs={"itemsets_support": 0.8, "silence_discovery_output": True, "n_jobs": 3},
        source_path=INPUT_PATH,
    )
    outputs = write_provex_artifacts(
        run,
        OUTPUT_DIR,
        title="ProVEx",
        include_plot=True,
        plot_view="figure",
        process_details=PROCESS_DETAILS,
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
