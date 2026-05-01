"""Graph builders extracted from the prototype notebooks."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict

import networkx as nx
import pandas as pd


def build_graph_data_from_explanations(df: pd.DataFrame) -> Dict[str, Dict[str, list]]:
    """Convert ranked rule explanations into the nested graph representation."""

    graph_data = defaultdict(lambda: defaultdict(list))

    for _, row in df.iterrows():
        template = str(row["rule"]).split("|")[0].strip()
        activities = re.findall(r"'([^']+)'", str(row["rule"]))
        time_value = None

        if len(activities) == 1:
            src = tgt = activities[0]
        elif len(activities) == 2:
            src, tgt = activities
        elif len(activities) == 3:
            time_value, src, tgt = activities
        else:
            continue

        graph_data[src][tgt].append(
            {
                "constraint": template,
                "score": row.get("tfidf_score", 1.0),
                "time": time_value,
                "community": row["community_id"],
            }
        )

    return {src: dict(targets) for src, targets in graph_data.items()}


def build_nx_from_graph_data(
    graph_data: Dict[str, Dict[str, list]],
    list_constraints: list[str] | set[str] | None = None,
) -> nx.DiGraph:
    """Build the directed ProVEx graph from structured rule data."""

    graph = nx.DiGraph()

    allowed_constraints = set(list_constraints) if list_constraints is not None else None

    for src, targets in graph_data.items():
        graph.add_node(src, node_type="activity", label=src)
        for tgt, rules in targets.items():
            graph.add_node(tgt, node_type="activity", label=tgt)
            for rule in rules:
                template = rule["constraint"].strip()

                if allowed_constraints is not None and template not in allowed_constraints:
                    continue

                score = rule.get("score", 1.0)
                time_value = rule.get("time")
                community = rule.get("community")
                constraint_name = f"{template} ({src}->{tgt}) [V{community}]"

                graph.add_node(
                    constraint_name,
                    node_type="constraint",
                    label=template,
                    weight=score,
                    time=time_value,
                    community=community,
                )
                graph.add_edge(src, constraint_name, weight=score)
                graph.add_edge(constraint_name, tgt, weight=score)

    return graph


def compute_activity_frequency_by_variant(df: pd.DataFrame) -> Dict[object, Dict[str, int]]:
    """Compute activity mention frequency per community from ranked rules."""

    variant_freq = defaultdict(Counter)

    for _, row in df.iterrows():
        rule_text = str(row["rule"])
        community = row["community_id"]
        activities = re.findall(r"'([^']+)'", rule_text)
        variant_freq[community].update(activities)

    return {community: dict(counter) for community, counter in variant_freq.items()}
