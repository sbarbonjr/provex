"""Markdown summaries for ProVEx explanation outputs."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd


def _display_variant_label(community: object) -> object:
    """Map zero-based numeric community ids to one-based display labels."""

    if isinstance(community, int):
        return community + 1
    return community


def summarize_explanations_markdown(
    explanations: pd.DataFrame,
    scorer: str,
    top_k: int,
    source_path: str | Path,
) -> str:
    """Build a compact markdown summary of the ranked explanations."""

    communities = sorted(explanations["community_id"].unique().tolist())
    rule_counter = Counter(explanations["community_id"])
    if "contrastive_score" in explanations.columns:
        score_column = "contrastive_score"
    elif "tfidf_score" in explanations.columns:
        score_column = "tfidf_score"
    else:
        score_column = "frequency_score"

    lines = [
        "# ProVEx Explanation Summary",
        "",
        f"- Source: `{source_path}`",
        f"- Scorer: `{scorer}`",
        f"- Top-k per community: `{top_k}`",
        f"- Communities covered: `{len(communities)}`",
        f"- Ranked explanations: `{len(explanations)}`",
        "",
        "## Per-Community Top Rules",
        "",
    ]

    for community in communities:
        subset = explanations[explanations["community_id"] == community].copy()
        subset = subset.sort_values(score_column, ascending=False)
        lines.append(f"### Variant {_display_variant_label(community)}")
        lines.append("")
        lines.append("| Rule | Count | Score |")
        lines.append("| --- | ---: | ---: |")
        for _, row in subset.iterrows():
            score_value = row.get(score_column, 0.0)
            count_value = row.get("count", "")
            lines.append(f"| `{row['rule']}` | {count_value} | {score_value:.4f} |")
        lines.append("")

    lines.extend(
        [
            "## Coverage",
            "",
            "| Variant | Ranked rules |",
            "| --- | ---: |",
        ]
    )
    for community in communities:
        lines.append(
            f"| {_display_variant_label(community)} | {rule_counter[community]} |"
        )
    lines.append("")

    return "\n".join(lines)
