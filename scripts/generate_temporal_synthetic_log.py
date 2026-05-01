#!/usr/bin/env python3
"""Generate a synthetic XES log where temporal patterns (delays, durations) are the primary discriminative signal."""

from __future__ import annotations

import argparse
import csv
import random
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_ROOT = REPO_ROOT / "data" / "synthetic" / "temporal_patterns"


def _trace_fast_path(case_id: str, rng: random.Random) -> list[tuple[str, int]]:
    """Quick processing: minimal delays between steps."""
    return [
        ("Request Received", 0),
        ("Initial Assessment", rng.randint(5, 15)),
        ("Documentation Collected", rng.randint(20, 30)),
        ("Decision Made", rng.randint(40, 50)),
        ("Notification Sent", rng.randint(55, 65)),
        ("Case Closed", rng.randint(70, 80)),
    ]


def _trace_standard_path(case_id: str, rng: random.Random) -> list[tuple[str, int]]:
    """Standard processing: moderate delays with one review cycle."""
    return [
        ("Request Received", 0),
        ("Initial Assessment", rng.randint(60, 120)),  # 1–2 hours
        ("Documentation Collected", rng.randint(180, 300)),  # 3–5 hours
        ("Review Initiated", rng.randint(360, 480)),  # 6–8 hours
        ("Review Completed", rng.randint(600, 720)),  # 10–12 hours
        ("Decision Made", rng.randint(840, 1020)),  # 14–17 hours
        ("Notification Sent", rng.randint(1080, 1200)),  # 18–20 hours
        ("Case Closed", rng.randint(1320, 1440)),  # 22–24 hours
    ]


def _trace_slow_path(case_id: str, rng: random.Random) -> list[tuple[str, int]]:
    """Slow processing: multiple review cycles with multi-day delays."""
    review_cycles = rng.choice([2, 3])
    events = [
        ("Request Received", 0),
        ("Initial Assessment", rng.randint(480, 720)),  # 8–12 hours
        ("Documentation Collected", rng.randint(1440, 2160)),  # 1–1.5 days
    ]

    minute = 2880  # ~2 days
    for cycle in range(review_cycles):
        events.append(("Review Initiated", minute + rng.randint(0, 480)))
        minute += 1440 + rng.randint(0, 720)  # +1–1.5 days per review
        events.append(("Review Completed", minute + rng.randint(0, 240)))
        minute += 600

    events.extend([
        ("Decision Made", minute + rng.randint(480, 960)),  # +8–16 hours
        ("Notification Sent", minute + rng.randint(1440, 2160)),  # +1–1.5 days
        ("Case Closed", minute + rng.randint(2880, 4320)),  # +2–3 days
    ])
    return events


def _trace_escalated_path(case_id: str, rng: random.Random) -> list[tuple[str, int]]:
    """Escalated processing: long initial wait, then urgent handling."""
    return [
        ("Request Received", 0),
        ("Initial Assessment", rng.randint(5760, 8640)),  # 4–6 days (waiting in queue)
        ("Escalated", rng.randint(8700, 8900)),  # Escalation event
        ("Urgent Review", rng.randint(8950, 9000)),  # Quick turnaround post-escalation
        ("Decision Made", rng.randint(9100, 9200)),  # ~6 days + 1–2 hours
        ("Notification Sent", rng.randint(9250, 9350)),
        ("Case Closed", rng.randint(9400, 9500)),
    ]


GROUP_SPECS = {
    "A": {
        "label": "fast_processing",
        "generator": _trace_fast_path,
        "description": "Fast processing with minimal delays (<2 hours total).",
    },
    "B": {
        "label": "standard_processing",
        "generator": _trace_standard_path,
        "description": "Standard processing with single review cycle (~24 hours total).",
    },
    "C": {
        "label": "slow_multi_review",
        "generator": _trace_slow_path,
        "description": "Slow processing with multiple review cycles (2–4 days total).",
    },
    "D": {
        "label": "escalated_handling",
        "generator": _trace_escalated_path,
        "description": "Initial queue delay (4–6 days) followed by urgent handling.",
    },
}


GROUND_TRUTH_ROWS = [
    {
        "group_id": "A",
        "group_label": "fast_processing",
        "pattern_family": "temporal",
        "template": "Duration Tight",
        "activities": "['Request Received', 'Case Closed']",
        "benchmark_template": "Short Case Duration",
        "benchmark_activities": "['case_duration_seconds']",
        "exclusive": "true",
        "notes": "Total duration < 2 hours; exclusive to fast-track group.",
    },
    {
        "group_id": "A",
        "group_label": "fast_processing",
        "pattern_family": "temporal",
        "template": "ChainResponse",
        "activities": "['Initial Assessment', 'Documentation Collected']",
        "benchmark_template": "Chain Response",
        "benchmark_activities": "['Initial Assessment', 'Documentation Collected']",
        "exclusive": "true",
        "notes": "Immediate sequencing with <30 min delays.",
    },
    {
        "group_id": "B",
        "group_label": "standard_processing",
        "pattern_family": "temporal",
        "template": "Duration Medium",
        "activities": "['Request Received', 'Case Closed']",
        "benchmark_template": "Chain Response",
        "benchmark_activities": "['Review Completed', 'Decision Made']",
        "exclusive": "true",
        "notes": "Total duration 18–24 hours; single review cycle.",
    },
    {
        "group_id": "B",
        "group_label": "standard_processing",
        "pattern_family": "structural",
        "template": "Existence",
        "activities": "['Review Initiated']",
        "benchmark_template": "Chain Response",
        "benchmark_activities": "['Documentation Collected', 'Review Initiated']",
        "exclusive": "false",
        "notes": "Review step present (also in C).",
    },
    {
        "group_id": "C",
        "group_label": "slow_multi_review",
        "pattern_family": "temporal",
        "template": "Duration Long",
        "activities": "['Request Received', 'Case Closed']",
        "benchmark_template": "Long Case Duration",
        "benchmark_activities": "['case_duration_seconds']",
        "exclusive": "true",
        "notes": "Total duration 2–4 days; multiple review cycles.",
    },
    {
        "group_id": "C",
        "group_label": "slow_multi_review",
        "pattern_family": "structural",
        "template": "Loop",
        "activities": "['Review Initiated', 'Review Completed']",
        "benchmark_template": "Directly Follows",
        "benchmark_activities": "['Review Initiated', 'Review Completed']",
        "exclusive": "true",
        "notes": "Loop on review steps; exclusive to slow path.",
    },
    {
        "group_id": "D",
        "group_label": "escalated_handling",
        "pattern_family": "temporal",
        "template": "Initial Delay",
        "activities": "['Request Received', 'Initial Assessment']",
        "benchmark_template": "Chain Response",
        "benchmark_activities": "['Initial Assessment', 'Escalated']",
        "exclusive": "true",
        "notes": "Long initial delay (4–6 days in queue); exclusive to escalated.",
    },
    {
        "group_id": "D",
        "group_label": "escalated_handling",
        "pattern_family": "structural",
        "template": "Existence",
        "activities": "['Escalated']",
        "benchmark_template": "Chain Response",
        "benchmark_activities": "['Escalated', 'Urgent Review']",
        "exclusive": "true",
        "notes": "Escalation event present only in group D.",
    },
]


def generate_synthetic_cases(
    *,
    seed: int = 42,
    cases_a: int = 200,
    cases_b: int = 200,
    cases_c: int = 200,
    cases_d: int = 200,
) -> list[dict[str, object]]:
    rng = random.Random(seed)
    base_time = datetime(2024, 1, 1, 8, 0, tzinfo=timezone.utc)
    generated: list[dict[str, object]] = []

    case_counts = {
        "A": cases_a,
        "B": cases_b,
        "C": cases_c,
        "D": cases_d,
    }

    index = 1
    for group_id, num_cases in case_counts.items():
        generator = GROUP_SPECS[group_id]["generator"]
        for _ in range(num_cases):
            case_id = f"case-{index:04d}"
            events = generator(case_id, rng)
            generated.append(
                {
                    "case_id": case_id,
                    "group_id": group_id,
                    "group_label": GROUP_SPECS[group_id]["label"],
                    "events": [
                        {
                            "activity": activity,
                            "timestamp": base_time + timedelta(days=index - 1, minutes=minute),
                        }
                        for activity, minute in events
                    ],
                }
            )
            index += 1

    return generated


def write_xes(cases: list[dict[str, object]], output_path: Path) -> Path:
    log = ET.Element(
        "log",
        {
            "xes.version": "1.0",
            "xes.features": "nested-attributes",
            "openxes.version": "1.0RC7",
            "xmlns": "http://www.xes-standard.org/",
        },
    )

    for case in cases:
        trace = ET.SubElement(log, "trace")
        ET.SubElement(trace, "string", key="concept:name", value=str(case["case_id"]))
        ET.SubElement(trace, "string", key="group_id", value=str(case["group_id"]))
        ET.SubElement(trace, "string", key="group_label", value=str(case["group_label"]))

        for event in case["events"]:
            event_el = ET.SubElement(trace, "event")
            ET.SubElement(event_el, "string", key="concept:name", value=event["activity"])
            ET.SubElement(
                event_el,
                "date",
                key="time:timestamp",
                value=event["timestamp"].isoformat().replace("+00:00", "Z"),
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(log)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path


def write_ground_truth(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "group_id",
                "group_label",
                "pattern_family",
                "template",
                "activities",
                "benchmark_template",
                "benchmark_activities",
                "exclusive",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(GROUND_TRUTH_ROWS)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--cases-a", type=int, default=200, help="Number of group A cases.")
    parser.add_argument("--cases-b", type=int, default=200, help="Number of group B cases.")
    parser.add_argument("--cases-c", type=int, default=200, help="Number of group C cases.")
    parser.add_argument("--cases-d", type=int, default=200, help="Number of group D cases.")
    args = parser.parse_args()

    cases = generate_synthetic_cases(
        seed=args.seed,
        cases_a=args.cases_a,
        cases_b=args.cases_b,
        cases_c=args.cases_c,
        cases_d=args.cases_d,
    )

    xes_path = write_xes(cases, SYNTHETIC_ROOT / "temporal_synthetic_log.xes")
    ground_truth_path = write_ground_truth(SYNTHETIC_ROOT / "ground_truth.csv")

    print(f"[OK] Wrote {len(cases)} temporal synthetic cases to {xes_path}")
    print(f"[OK] Wrote ground truth to {ground_truth_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
