#!/usr/bin/env python3
"""Generate a synthetic XES log with planted process-variant patterns."""

from __future__ import annotations

import argparse
import csv
import random
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_ROOT = REPO_ROOT / "data" / "synthetic" / "planted_patterns"


def _trace_a(case_id: str, rng: random.Random) -> list[tuple[str, int]]:
    return [
        ("Case Opened", 0),
        ("Assess Request", 2),
        ("Control Check", 5),
        ("Approve Request", 7),
        ("Process Payment", 10),
        ("Case Closed", 12),
    ]


def _trace_b(case_id: str, rng: random.Random) -> list[tuple[str, int]]:
    loops = rng.choice([1, 2])
    events = [("Case Opened", 0), ("Assess Request", 2), ("Control Check", 5)]
    minute = 7
    for _ in range(loops):
        events.append(("Escalate Review", minute))
        minute += 2
        events.append(("Escalation Follow-up", minute))
        minute += 2
    events.extend(
        [
            ("Approve Request", minute),
            ("Process Payment", minute + 3),
            ("Case Closed", minute + 5),
        ]
    )
    return events


def _trace_c(case_id: str, rng: random.Random) -> list[tuple[str, int]]:
    return [
        ("Case Opened", 0),
        ("Assess Request", 2),
        ("Approve Request", 5),
        ("Process Payment", 7),
        ("Case Closed", 9),
    ]


def _trace_d(case_id: str, rng: random.Random) -> list[tuple[str, int]]:
    return [
        ("Case Opened", 0),
        ("Assess Request", 2),
        ("Control Check", 5),
        ("Approve Request", 7),
        ("Process Payment", 24 * 60),
        ("Case Closed", 24 * 60 + 5),
    ]


GROUP_SPECS = {
    "A": {
        "label": "standard",
        "generator": _trace_a,
        "description": "Standard flow with the control step present.",
    },
    "B": {
        "label": "escalation_loop",
        "generator": _trace_b,
        "description": "Escalation loop before approval.",
    },
    "C": {
        "label": "missing_control_step",
        "generator": _trace_c,
        "description": "Control check removed before approval.",
    },
    "D": {
        "label": "temporal_deviation",
        "generator": _trace_d,
        "description": "Long delay between approval and payment.",
    },
}


GROUND_TRUTH_ROWS = [
    {
        "group_id": "A",
        "group_label": "standard",
        "pattern_family": "structural",
        "template": "Sequence",
        "activities": "['Control Check', 'Approve Request']",
        "benchmark_template": "Chain Response",
        "benchmark_activities": "['Control Check', 'Approve Request']",
        "exclusive": "false",
        "notes": "Baseline path shared with group D.",
    },
    {
        "group_id": "B",
        "group_label": "escalation_loop",
        "pattern_family": "structural",
        "template": "Loop",
        "activities": "['Escalate Review', 'Escalation Follow-up']",
        "benchmark_template": "Chain Response",
        "benchmark_activities": "['Escalate Review', 'Escalation Follow-up']",
        "exclusive": "true",
        "notes": "Exclusive escalation loop planted for group B.",
    },
    {
        "group_id": "C",
        "group_label": "missing_control_step",
        "pattern_family": "declare",
        "template": "Absence",
        "activities": "['Control Check']",
        "benchmark_template": "Absence",
        "benchmark_activities": "['Control Check']",
        "exclusive": "true",
        "notes": "Control step intentionally omitted only in group C.",
    },
    {
        "group_id": "D",
        "group_label": "temporal_deviation",
        "pattern_family": "temporal",
        "template": "Long Delay",
        "activities": "['Approve Request', 'Process Payment']",
        "benchmark_template": "Long Directly-Follows Delay",
        "benchmark_activities": "['Approve Request', 'Process Payment']",
        "exclusive": "true",
        "notes": "Payment delayed by roughly one day only in group D.",
    },
]


def generate_synthetic_cases(
    *,
    seed: int = 42,
    cases_a: int = 175,
    cases_b: int = 175,
    cases_c: int = 175,
    cases_d: int = 175,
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
    parser.add_argument("--cases-a", type=int, default=175, help="Number of group A cases.")
    parser.add_argument("--cases-b", type=int, default=175, help="Number of group B cases.")
    parser.add_argument("--cases-c", type=int, default=175, help="Number of group C cases.")
    parser.add_argument("--cases-d", type=int, default=175, help="Number of group D cases.")
    args = parser.parse_args()

    cases = generate_synthetic_cases(
        seed=args.seed,
        cases_a=args.cases_a,
        cases_b=args.cases_b,
        cases_c=args.cases_c,
        cases_d=args.cases_d,
    )

    xes_path = write_xes(cases, SYNTHETIC_ROOT / "synthetic_log.xes")
    ground_truth_path = write_ground_truth(SYNTHETIC_ROOT / "ground_truth.csv")

    print(f"[OK] Wrote {len(cases)} synthetic cases to {xes_path}")
    print(f"[OK] Wrote ground truth to {ground_truth_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
