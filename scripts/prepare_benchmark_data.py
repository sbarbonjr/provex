#!/usr/bin/env python3
"""Prepare benchmark XES logs into flat event CSV files with trace outcomes."""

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


def derive_bpi_2017_outcome(trace_events: pd.DataFrame) -> str:
    """Derive accepted / denied / cancelled from the last `A_` event."""

    activity_names = trace_events["concept:name"].astype(str).tolist()
    a_events = [activity for activity in activity_names if activity.startswith("A_")]
    last_a_event = a_events[-1].lower() if a_events else ""

    if "cancel" in last_a_event:
        return "cancelled"
    if "deny" in last_a_event or "denied" in last_a_event:
        return "denied"
    return "accepted"


def derive_sepsis_outcome_group(trace_events: pd.DataFrame) -> str:
    """Derive a coarse care-path outcome group from admission events."""

    activities = [activity.lower() for activity in trace_events["concept:name"].astype(str)]

    if any("icu" in activity or "admission ic" in activity for activity in activities):
        return "icu_admitted"
    if any(
        "admission nc" in activity
        or "regular care" in activity
        or "admission ward" in activity
        for activity in activities
    ):
        return "regular_care"
    return "er_only"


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


def prepare_bpi_2017(force: bool = False) -> Path:
    raw_path = RAW_ROOT / "bpi_2017" / "BPI Challenge 2017.xes.gz"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing raw file: {raw_path}. Run scripts/download_benchmark_data.py first."
        )

    output_path = INTERIM_ROOT / "bpi_2017" / "bpi_2017_events.csv"
    if output_path.exists() and not force:
        print(f"[SKIP] {output_path} already exists.")
        return output_path

    events = load_xes_event_log(raw_path)
    prepared = _with_trace_level_column(
        events,
        output_column="outcome",
        derive_fn=derive_bpi_2017_outcome,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_path, index=False)
    print(f"[OK] Wrote {len(prepared)} events to {output_path}")
    return output_path


def prepare_sepsis(force: bool = False) -> Path:
    raw_path = RAW_ROOT / "sepsis" / "Sepsis Cases - Event Log.xes.gz"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing raw file: {raw_path}. Run scripts/download_benchmark_data.py first."
        )

    output_path = INTERIM_ROOT / "sepsis" / "sepsis_events.csv"
    if output_path.exists() and not force:
        print(f"[SKIP] {output_path} already exists.")
        return output_path

    events = load_xes_event_log(raw_path)
    prepared = _with_trace_level_column(
        events,
        output_column="outcome_group",
        derive_fn=derive_sepsis_outcome_group,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(output_path, index=False)
    print(f"[OK] Wrote {len(prepared)} events to {output_path}")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["all", "bpi_2017", "sepsis", "bpi_2020", "road_fines"],
        default="all",
        help="Dataset subset to prepare.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild outputs even if they already exist.",
    )
    args = parser.parse_args()

    selected = ["bpi_2017", "sepsis", "bpi_2020", "road_fines"] if args.dataset == "all" else [args.dataset]

    for dataset_name in selected:
        if dataset_name == "bpi_2017":
            prepare_bpi_2017(force=args.force)
        elif dataset_name == "sepsis":
            prepare_sepsis(force=args.force)
        elif dataset_name == "bpi_2020":
            try:
                from prepare_bpic_2020 import prepare_bpic_2020
                prepare_bpic_2020(force=args.force)
            except ImportError:
                print(f"[SKIP] bpi_2020 preparation script not accessible.")
        elif dataset_name == "road_fines":
            try:
                from prepare_road_fines import prepare_road_fines
                prepare_road_fines(force=args.force)
            except ImportError:
                print(f"[SKIP] road_fines preparation script not accessible.")

    print("\nBenchmark preparation completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
