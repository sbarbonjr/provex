#!/usr/bin/env python3
"""Prepare Road Fines fine management XES log into flat event CSV with outcome groups."""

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


def derive_fine_outcome_group(trace_events: pd.DataFrame) -> str:
    """Derive fine resolution outcome from final state/completion events.

    Groups:
    - paid: fine was paid in full
    - appealed: fine was appealed (outcome uncertain)
    - sent_for_credit: fine escalated to credit collection
    - closed: fine closed without payment (amnesty, statute of limitations, etc.)
    """
    activities = [activity.lower() for activity in trace_events["concept:name"].astype(str)]

    # Check in order of priority (escalation > appeal > paid > closed)
    if any("sent for credit" in activity or "credit collection" in activity for activity in activities):
        return "sent_for_credit"

    if any("appeal" in activity or "appealed" in activity for activity in activities):
        return "appealed"

    if any("payment" in activity or "paid" in activity or "fine paid" in activity for activity in activities):
        return "paid"

    # Default: fine closed without payment
    return "closed"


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


def prepare_road_fines(force: bool = False) -> Path:
    raw_path = RAW_ROOT / "road_fines" / "Road_Traffic_Fine_Management_Process.xes.gz"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing raw file: {raw_path}. Run scripts/download_benchmark_data.py first."
        )

    output_path = INTERIM_ROOT / "road_fines" / "road_fines_events.csv"
    if output_path.exists() and not force:
        print(f"[SKIP] {output_path} already exists.")
        return output_path

    events = load_xes_event_log(raw_path)
    prepared = _with_trace_level_column(
        events,
        output_column="outcome_group",
        derive_fn=derive_fine_outcome_group,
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

    prepare_road_fines(force=args.force)
    print("\nRoad Fines preparation completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
