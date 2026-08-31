#!/usr/bin/env python3
"""Prepare BPIC 2020 Request for Payment XES log into flat event CSV with outcome groups."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.data.logs import load_xes_event_log


RAW_ROOT = REPO_ROOT / "data" / "raw"
INTERIM_ROOT = REPO_ROOT / "data" / "interim"


def derive_request_for_payment_outcome(trace_events: pd.DataFrame) -> str:
    """Derive payment decision outcome from final decision events in the trace.

    Groups:
    - approved: trace contains approval events (APPROVED BY BUDGET OWNER or similar)
    - rejected: trace contains rejection events (REJECTED BY ...)
    - pending: no clear decision found
    """
    activities = [activity.lower() for activity in trace_events["concept:name"].astype(str)]

    # Check for rejection first (higher priority)
    if any("rejected" in activity or "rejection" in activity for activity in activities):
        return "rejected"

    # Check for approval
    if any("approved" in activity or "approval" in activity for activity in activities):
        return "approved"

    # Default to pending if no clear decision
    return "pending"


def _require_case_id_column(events: pd.DataFrame) -> str:
    for candidate in ("case:concept:name", "case_id"):
        if candidate in events.columns:
            return candidate
    raise ValueError(f"Unable to infer case id column from {list(events.columns)}")


def _with_trace_level_column(
    events: pd.DataFrame,
    *,
    output_column: str,
    derive_fn,
) -> pd.DataFrame:
    case_id_col = _require_case_id_column(events)
    assignments = (
        events.groupby(case_id_col, sort=False, dropna=False)
        .apply(lambda trace: derive_fn(trace), include_groups=False)
        .rename(output_column)
        .reset_index()
    )
    return events.merge(assignments, on=case_id_col, how="left")


def prepare_bpic_2020(force: bool = False) -> Path:
    raw_path = RAW_ROOT / "bpi_challenge_2020_request_for_payment" / "RequestForPayment.xes.gz"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing raw file: {raw_path}. Run scripts/download_benchmark_data.py first."
        )

    output_path = INTERIM_ROOT / "bpi_challenge_2020_request_for_payment" / "request_for_payment_events.csv"
    if output_path.exists() and not force:
        print(f"[SKIP] {output_path} already exists.")
        return output_path

    events = load_xes_event_log(raw_path)
    prepared = _with_trace_level_column(
        events,
        output_column="decision_outcome",
        derive_fn=derive_request_for_payment_outcome,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_path, index=False)
    print(f"[OK] Wrote {len(prepared)} events to {output_path}")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild outputs even if they already exist.",
    )
    args = parser.parse_args()

    prepare_bpic_2020(force=args.force)
    print("\nBPIC 2020 preparation completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
