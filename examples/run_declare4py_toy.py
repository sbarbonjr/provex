#!/usr/bin/env python3
"""Minimal in-memory Declare4Py example for quick sanity checks."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.candidates import mine_declare_candidates
from provex.data.logs import build_trace_table
from provex.partitioning import partition_from_column


def main() -> int:
    events = pd.DataFrame(
        [
            {"case_id": "c1", "concept:name": "Start", "time:timestamp": 1, "group": "approved"},
            {"case_id": "c1", "concept:name": "Review", "time:timestamp": 2, "group": "approved"},
            {"case_id": "c1", "concept:name": "Approve", "time:timestamp": 3, "group": "approved"},
            {"case_id": "c2", "concept:name": "Start", "time:timestamp": 1, "group": "approved"},
            {"case_id": "c2", "concept:name": "Review", "time:timestamp": 2, "group": "approved"},
            {"case_id": "c2", "concept:name": "Approve", "time:timestamp": 3, "group": "approved"},
            {"case_id": "c3", "concept:name": "Start", "time:timestamp": 1, "group": "rejected"},
            {"case_id": "c3", "concept:name": "Review", "time:timestamp": 2, "group": "rejected"},
            {"case_id": "c3", "concept:name": "Reject", "time:timestamp": 3, "group": "rejected"},
            {"case_id": "c4", "concept:name": "Start", "time:timestamp": 1, "group": "rejected"},
            {"case_id": "c4", "concept:name": "Review", "time:timestamp": 2, "group": "rejected"},
            {"case_id": "c4", "concept:name": "Reject", "time:timestamp": 3, "group": "rejected"},
        ]
    )

    traces = build_trace_table(events, trace_attribute_cols=["group"])
    partition = partition_from_column(traces, column="group")
    candidates = mine_declare_candidates(
        traces,
        partition,
        templates=["Init", "End", "Response", "Precedence"],
        min_support=1.0,
        backend="declare4py",
    )

    display = candidates[
        ["group_id", "group_label", "template", "activities", "support", "mining_backend"]
    ].sort_values(["group_id", "template", "activities"], kind="stable")

    print("Minimal Declare4Py toy example")
    print(f"Traces: {len(traces)} | Groups: {partition.num_groups} | Candidates: {len(candidates)}")
    print(display.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
