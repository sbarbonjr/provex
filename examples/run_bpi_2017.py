#!/usr/bin/env python3
"""Run the ProVEx workflow on the prepared BPI 2017 event log."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.explanation.workflow import build_provex_run_from_traces, summarize_graph, write_provex_artifacts
from provex.partitioning import extract_exact_variants_from_event_csv


INPUT_PATH = REPO_ROOT / "data" / "interim" / "bpi_2017" / "bpi_2017_events.csv"
OUTPUT_DIR = REPO_ROOT / "examples" / "output" / "bpi_2017"
VARIANT_DIR = OUTPUT_DIR / "variants"
CACHE_DIR = REPO_ROOT / "data" / "processed" / "candidate_cache" / "bpi_2017"

PROCESS_DETAILS = "BPI 2017"


def main() -> int:
    extraction = extract_exact_variants_from_event_csv(
        INPUT_PATH,
        trace_attribute_cols=["outcome"],
        top_k=6,
        min_cases=250,
        other_label="Other Variants",
        include_other=False,
    )
    traces = extraction.traces
    partition = extraction.partition
    variant_outputs = extraction.write(VARIANT_DIR)
    run = build_provex_run_from_traces(
        traces,
        partition,
        top_k=3,
        scorer="contrastive",
        templates=["Init", "End", "Response", "Precedence", "Chain Response", "Chain Precedence"],
        min_support=0.6,
        candidate_cache_dir=CACHE_DIR,
        candidate_backend="declare4py",
        declare_backend_kwargs={
            "itemsets_support": 0.85,
            "silence_discovery_output": True,
            "n_jobs": 4,
        },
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
    print(f"Variant directory: {VARIANT_DIR}")
    print(f"Cache directory:  {CACHE_DIR}")
    for artifact_name, artifact_path in outputs.items():
        print(f"  {artifact_name}: {artifact_path}")
    for artifact_name, artifact_path in variant_outputs.items():
        print(f"  variant_{artifact_name}: {artifact_path}")
    print(f"Partition:        {partition.strategy} | metadata={partition.metadata}")
    print(f"Graph summary:    {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
