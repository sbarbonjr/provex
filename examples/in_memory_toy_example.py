#!/usr/bin/env python3
"""Small in-memory ProVEx example using the current scoring and graph workflow."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.explanation.workflow import summarize_graph
from provex.graph.builder import (
    build_graph_data_from_explanations,
    build_nx_from_graph_data,
    compute_activity_frequency_by_variant,
)
from provex.scoring.rules import score_and_explain_variants


def _display_variant_label(community: object) -> object:
    if isinstance(community, int):
        return community + 1
    return community


def build_toy_rule_frame() -> pd.DataFrame:
    """Create a tiny rule-occurrence table with a few distinct communities."""

    return pd.DataFrame(
        [
            {
                "community_id": 0,
                "template": "Chain Response",
                "activities": "['Case Opened', 'Initial Review']",
            },
            {
                "community_id": 0,
                "template": "Chain Response",
                "activities": "['Case Opened', 'Initial Review']",
            },
            {
                "community_id": 0,
                "template": "Chain Response",
                "activities": "['Case Opened', 'Initial Review']",
            },
            {
                "community_id": 1,
                "template": "Chain Response",
                "activities": "['Case Opened', 'Initial Review']",
            },
            {
                "community_id": 1,
                "template": "Chain Response",
                "activities": "['Case Opened', 'Initial Review']",
            },
            {
                "community_id": 1,
                "template": "Chain Response",
                "activities": "['Case Opened', 'Initial Review']",
            },
            {
                "community_id": 0,
                "template": "Chain Response",
                "activities": "['Initial Review', 'Approve Request']",
            },
            {
                "community_id": 0,
                "template": "Chain Response",
                "activities": "['Initial Review', 'Approve Request']",
            },
            {
                "community_id": 0,
                "template": "Chain Response",
                "activities": "['Approve Request', 'Case Closed']",
            },
            {
                "community_id": 0,
                "template": "Chain Response",
                "activities": "['Approve Request', 'Case Closed']",
            },
            {
                "community_id": 1,
                "template": "Chain Response",
                "activities": "['Initial Review', 'Request Clarification']",
            },
            {
                "community_id": 1,
                "template": "Chain Response",
                "activities": "['Initial Review', 'Request Clarification']",
            },
            {
                "community_id": 1,
                "template": "Chain Response",
                "activities": "['Request Clarification', 'Case Closed']",
            },
            {
                "community_id": 1,
                "template": "Chain Response",
                "activities": "['Request Clarification', 'Case Closed']",
            },
            {
                "community_id": 2,
                "template": "Chain Response",
                "activities": "['Initial Review', 'Reject Request']",
            },
            {
                "community_id": 2,
                "template": "Chain Response",
                "activities": "['Initial Review', 'Reject Request']",
            },
            {
                "community_id": 2,
                "template": "Chain Response",
                "activities": "['Reject Request', 'Case Closed']",
            },
            {
                "community_id": 2,
                "template": "Chain Response",
                "activities": "['Reject Request', 'Case Closed']",
            },
        ]
    )


def main() -> int:
    rules = build_toy_rule_frame()
    explanations = score_and_explain_variants(rules, top_k=3, scorer="tfidf")
    display_explanations = explanations.copy()
    display_explanations["variant"] = display_explanations["community_id"].map(
        _display_variant_label
    )
    display_explanations = display_explanations.drop(columns=["community_id"])
    display_explanations = display_explanations[
        ["variant"] + [column for column in display_explanations.columns if column != "variant"]
    ]
    graph_data = build_graph_data_from_explanations(explanations)
    graph = build_nx_from_graph_data(graph_data)
    activity_frequency = compute_activity_frequency_by_variant(explanations)
    summary = summarize_graph(graph)
    display_activity_frequency = {
        _display_variant_label(community): frequencies
        for community, frequencies in activity_frequency.items()
    }

    print("== Ranked Explanations ==")
    print(display_explanations.to_string(index=False))
    print()
    print("== Graph Summary ==")
    print(summary)
    print()
    print("== Activity Frequency By Variant ==")
    print(display_activity_frequency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
