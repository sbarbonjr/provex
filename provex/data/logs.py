"""Event-log loading and trace-extraction helpers for ProVEx."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
from pandas.api.types import is_numeric_dtype


DEFAULT_CASE_ID_COLUMNS = ("case_id", "case:concept:name")
DEFAULT_ACTIVITY_COLUMNS = ("concept:name", "activity")
DEFAULT_TIMESTAMP_COLUMNS = ("time:timestamp", "timestamp", "event_timestamp")


def _first_present_column(
    df: pd.DataFrame,
    candidates: tuple[str, ...],
    *,
    kind: str,
) -> str:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    raise ValueError(
        f"Unable to infer {kind} column. Tried: {list(candidates)}. "
        f"Available columns: {list(df.columns)}"
    )


def load_xes_event_log(path: str | Path) -> pd.DataFrame:
    """Load an XES file into a flat event dataframe.

    When available, ``pm4py`` is used for full XES support. A small built-in
    parser handles simple flat XES files so tests and toy examples remain
    runnable without optional dependencies.
    """

    try:
        import pm4py  # type: ignore
    except ImportError:
        return _load_simple_xes_event_log(path)

    event_log = pm4py.read_xes(str(path))
    df = pm4py.convert_to_dataframe(event_log)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("pm4py.convert_to_dataframe did not return a pandas DataFrame.")
    return df


def _strip_namespace(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _coerce_xes_value(element: ET.Element) -> object:
    tag = _strip_namespace(element.tag)
    value = element.attrib.get("value")

    if value is None:
        return None
    if tag == "int":
        return int(value)
    if tag == "float":
        return float(value)
    if tag == "boolean":
        return value.lower() == "true"
    return value


def _load_simple_xes_event_log(path: str | Path) -> pd.DataFrame:
    """Parse simple flat XES files without requiring pm4py."""

    tree = ET.parse(path)
    root = tree.getroot()
    rows: list[dict[str, object]] = []

    for trace in root.iter():
        if _strip_namespace(trace.tag) != "trace":
            continue

        trace_attributes: dict[str, object] = {}
        for child in trace:
            child_tag = _strip_namespace(child.tag)
            if child_tag == "event":
                continue
            key = child.attrib.get("key")
            if key:
                trace_attributes[f"case:{key}"] = _coerce_xes_value(child)

        for event in trace:
            if _strip_namespace(event.tag) != "event":
                continue

            row = dict(trace_attributes)
            for attribute in event:
                key = attribute.attrib.get("key")
                if key:
                    row[key] = _coerce_xes_value(attribute)
            rows.append(row)

    return pd.DataFrame(rows)


def build_trace_table(
    events: pd.DataFrame,
    *,
    case_id_col: str | None = None,
    activity_col: str | None = None,
    timestamp_col: str | None = None,
    trace_attribute_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Collapse an event dataframe into one row per trace."""

    if events.empty:
        columns = ["case_id", "activities", "trace_length"]
        if trace_attribute_cols:
            columns.extend(trace_attribute_cols)
        return pd.DataFrame(columns=columns)

    case_id_col = case_id_col or _first_present_column(
        events,
        DEFAULT_CASE_ID_COLUMNS,
        kind="case id",
    )
    activity_col = activity_col or _first_present_column(
        events,
        DEFAULT_ACTIVITY_COLUMNS,
        kind="activity",
    )

    if timestamp_col is None:
        for candidate in DEFAULT_TIMESTAMP_COLUMNS:
            if candidate in events.columns:
                timestamp_col = candidate
                break

    normalized = events.copy()
    if timestamp_col is not None:
        normalized = normalized.sort_values([case_id_col, timestamp_col], kind="stable")
    else:
        normalized = normalized.sort_values([case_id_col], kind="stable")

    if timestamp_col is not None:
        if is_numeric_dtype(normalized[timestamp_col]):
            normalized["_vexg_timestamp_value"] = pd.to_numeric(normalized[timestamp_col], errors="coerce")
            timestamp_mode = "numeric"
        else:
            normalized["_vexg_timestamp_value"] = pd.to_datetime(
                normalized[timestamp_col],
                errors="coerce",
                utc=True,
            )
            timestamp_mode = "datetime"
    else:
        timestamp_mode = None

    grouped = normalized.groupby(case_id_col, sort=False, dropna=False)

    trace_table = grouped[activity_col].agg(list).to_frame(name="activities")
    trace_table["activities"] = trace_table["activities"].apply(tuple)
    trace_table["trace_length"] = trace_table["activities"].apply(len)
    trace_table.index.name = "case_id"
    trace_table = trace_table.reset_index()

    if timestamp_col is not None:
        timestamp_lists = grouped["_vexg_timestamp_value"].agg(list).reset_index(name="event_timestamps")
        timestamp_lists["event_timestamps"] = timestamp_lists["event_timestamps"].apply(tuple)

        def _duration(values: tuple[object, ...]) -> float | None:
            valid = [value for value in values if pd.notna(value)]
            if len(valid) < 2:
                return 0.0 if valid else None
            if timestamp_mode == "datetime":
                return float((valid[-1] - valid[0]).total_seconds())
            return float(valid[-1] - valid[0])

        def _mean_gap(values: tuple[object, ...]) -> float | None:
            valid = [value for value in values if pd.notna(value)]
            if len(valid) < 2:
                return 0.0 if valid else None
            if timestamp_mode == "datetime":
                deltas = [
                    float((valid[index + 1] - valid[index]).total_seconds())
                    for index in range(len(valid) - 1)
                ]
            else:
                deltas = [
                    float(valid[index + 1] - valid[index])
                    for index in range(len(valid) - 1)
                ]
            return float(sum(deltas) / len(deltas)) if deltas else 0.0

        timestamp_lists["case_duration_seconds"] = timestamp_lists["event_timestamps"].apply(_duration)
        timestamp_lists["mean_inter_event_seconds"] = timestamp_lists["event_timestamps"].apply(_mean_gap)
        if case_id_col != "case_id":
            timestamp_lists = timestamp_lists.rename(columns={case_id_col: "case_id"})
        trace_table = trace_table.merge(timestamp_lists, on="case_id", how="left")

    if trace_attribute_cols:
        attribute_columns: list[str] = []
        rename_columns: dict[str, str] = {}
        missing: list[str] = []

        for column in trace_attribute_cols:
            if column in normalized.columns:
                attribute_columns.append(column)
            elif f"case:{column}" in normalized.columns:
                actual = f"case:{column}"
                attribute_columns.append(actual)
                rename_columns[actual] = column
            else:
                missing.append(column)

        if missing:
            raise ValueError(
                f"Trace attribute columns not present in event dataframe: {missing}"
            )

        attributes = grouped[attribute_columns].first().reset_index()
        if rename_columns:
            attributes = attributes.rename(columns=rename_columns)
        if case_id_col != "case_id":
            attributes = attributes.rename(columns={case_id_col: "case_id"})
        trace_table = trace_table.merge(attributes, on="case_id", how="left")

    if case_id_col != "case_id":
        trace_table = trace_table.rename(columns={case_id_col: "case_id"})

    return trace_table
