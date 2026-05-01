"""Exact-variant extraction artifacts built from XES or flat event CSV files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from provex.data.logs import build_trace_table, load_xes_event_log
from provex.partitioning.base import Partition
from provex.partitioning.variants import (
    partition_by_exact_variant,
    partition_by_exact_variant_with_cutoff,
)


def _serialize_trace(activities: object) -> str:
    if isinstance(activities, tuple):
        return " > ".join(str(activity) for activity in activities) if activities else "(empty trace)"
    if isinstance(activities, list):
        return " > ".join(str(activity) for activity in activities) if activities else "(empty trace)"
    return str(activities)


@dataclass(frozen=True)
class ExactVariantExtraction:
    """Materialized exact-trace-variant extraction result."""

    source_path: Path
    traces: pd.DataFrame
    partition: Partition
    case_id_col: str = "case_id"
    activities_col: str = "activities"

    def summary_frame(self) -> pd.DataFrame:
        """Return one row per extracted exact-variant group."""

        trace_columns = [self.case_id_col, self.activities_col]
        if "trace_length" in self.traces.columns:
            trace_columns.append("trace_length")

        merged = self.partition.to_frame().merge(
            self.traces[trace_columns],
            left_on="case_id",
            right_on=self.case_id_col,
            how="left",
        )

        rows: list[dict[str, Any]] = []
        for (group_id, group_label), group_df in merged.groupby(
            ["group_id", "group_label"],
            sort=True,
            dropna=False,
        ):
            variant_keys = group_df[self.activities_col].apply(tuple).drop_duplicates().tolist()
            if len(variant_keys) == 1:
                representative = _serialize_trace(variant_keys[0])
            else:
                representative = "(multiple variants)"

            rows.append(
                {
                    "group_id": int(group_id),
                    "group_label": group_label,
                    "num_cases": int(len(group_df)),
                    "num_unique_traces": int(len(variant_keys)),
                    "representative_trace": representative,
                    "trace_length_median": float(group_df["trace_length"].median())
                    if "trace_length" in group_df.columns
                    else None,
                }
            )

        return pd.DataFrame(rows).sort_values(["group_id"], kind="stable").reset_index(drop=True)

    def write(self, output_dir: str | Path) -> dict[str, Path]:
        """Persist the extracted exact variants, trace table, and metadata."""

        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)

        trace_table = self.traces.copy()
        if self.activities_col in trace_table.columns:
            trace_table[self.activities_col] = trace_table[self.activities_col].apply(_serialize_trace)

        trace_table_path = output_root / "trace_table.csv"
        trace_table.to_csv(trace_table_path, index=False)

        partition_path = self.partition.to_csv(output_root / "variant_assignments.csv")

        summary = self.summary_frame()
        summary_path = output_root / "variant_summary.csv"
        summary.to_csv(summary_path, index=False)

        metadata = {
            "source_path": str(self.source_path),
            "strategy": self.partition.strategy,
            "parameters": self.partition.parameters,
            "metadata": self.partition.metadata,
            "num_cases": self.partition.num_cases,
            "num_groups": self.partition.num_groups,
        }
        metadata_path = output_root / "variant_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

        return {
            "trace_table": trace_table_path,
            "variant_assignments": partition_path,
            "variant_summary": summary_path,
            "variant_metadata": metadata_path,
        }


def extract_exact_variants_from_traces(
    traces: pd.DataFrame,
    *,
    source_path: str | Path = "<trace-table>",
    case_id_col: str = "case_id",
    activities_col: str = "activities",
    top_k: int | None = None,
    min_cases: int | None = None,
    other_label: str = "OTHER",
    include_other: bool = True,
) -> ExactVariantExtraction:
    """Materialize exact trace variants from an existing trace table."""

    if top_k is None and min_cases is None:
        partition = partition_by_exact_variant(
            traces,
            case_id_col=case_id_col,
            activities_col=activities_col,
        )
    else:
        partition = partition_by_exact_variant_with_cutoff(
            traces,
            case_id_col=case_id_col,
            activities_col=activities_col,
            top_k=top_k,
            min_cases=min_cases,
            other_label=other_label,
            include_other=include_other,
        )

    return ExactVariantExtraction(
        source_path=Path(source_path),
        traces=traces.copy(),
        partition=partition,
        case_id_col=case_id_col,
        activities_col=activities_col,
    )


def extract_exact_variants_from_event_csv(
    path: str | Path,
    *,
    case_id_col: str | None = None,
    activity_col: str | None = None,
    timestamp_col: str | None = None,
    trace_attribute_cols: list[str] | None = None,
    top_k: int | None = None,
    min_cases: int | None = None,
    other_label: str = "OTHER",
    include_other: bool = True,
) -> ExactVariantExtraction:
    """Load a flat event CSV, build traces, and extract exact variants."""

    source_path = Path(path)
    events = pd.read_csv(source_path)
    traces = build_trace_table(
        events,
        case_id_col=case_id_col,
        activity_col=activity_col,
        timestamp_col=timestamp_col,
        trace_attribute_cols=trace_attribute_cols,
    )
    return extract_exact_variants_from_traces(
        traces,
        source_path=source_path,
        case_id_col="case_id",
        activities_col="activities",
        top_k=top_k,
        min_cases=min_cases,
        other_label=other_label,
        include_other=include_other,
    )


def extract_exact_variants_from_xes(
    path: str | Path,
    *,
    case_id_col: str | None = None,
    activity_col: str | None = None,
    timestamp_col: str | None = None,
    trace_attribute_cols: list[str] | None = None,
    top_k: int | None = None,
    min_cases: int | None = None,
    other_label: str = "OTHER",
    include_other: bool = True,
) -> ExactVariantExtraction:
    """Load an XES log, build traces, and extract exact variants."""

    source_path = Path(path)
    events = load_xes_event_log(source_path)
    traces = build_trace_table(
        events,
        case_id_col=case_id_col,
        activity_col=activity_col,
        timestamp_col=timestamp_col,
        trace_attribute_cols=trace_attribute_cols,
    )
    return extract_exact_variants_from_traces(
        traces,
        source_path=source_path,
        case_id_col="case_id",
        activities_col="activities",
        top_k=top_k,
        min_cases=min_cases,
        other_label=other_label,
        include_other=include_other,
    )
