#!/usr/bin/env python3
"""Prepare the CAiSE ProVEx paper datasets for local experimentation."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "data" / "raw"
INTERIM_ROOT = REPO_ROOT / "data" / "interim"
PROCESSED_ROOT = REPO_ROOT / "data" / "processed"


def infer_xes_value(tag_name: str, raw_value: str) -> str:
    if tag_name == "date":
        try:
            return datetime.fromisoformat(raw_value.replace("Z", "+00:00")).isoformat()
        except ValueError:
            return raw_value
    return raw_value


def parse_xes_attributes(elements: Iterable[ET.Element]) -> Dict[str, str]:
    attributes: Dict[str, str] = {}
    for element in elements:
        key = element.attrib.get("key")
        value = element.attrib.get("value")
        if key is None or value is None:
            continue
        tag_name = element.tag.rsplit("}", 1)[-1]
        attributes[key] = infer_xes_value(tag_name, value)
    return attributes


def xes_events(xes_gz_path: Path) -> Iterator[Dict[str, str]]:
    with gzip.open(xes_gz_path, "rb") as handle:
        tree = ET.parse(handle)

    root = tree.getroot()
    for trace in root.findall(".//{*}trace"):
        trace_attributes = parse_xes_attributes(list(trace))
        case_id = trace_attributes.get("concept:name", "")

        for event in trace.findall("{*}event"):
            event_attributes = parse_xes_attributes(list(event))
            row = dict(trace_attributes)
            row.update(event_attributes)
            row["case_id"] = case_id
            yield row


def write_rows_to_csv(rows: Iterable[Dict[str, str]], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    fieldnames: "OrderedDict[str, None]" = OrderedDict()
    buffered_rows: List[Dict[str, str]] = []

    for row in rows:
        buffered_rows.append(row)
        for key in row:
            fieldnames.setdefault(key, None)
        count += 1

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames.keys()))
        writer.writeheader()
        for row in buffered_rows:
            writer.writerow(row)

    return count


def prepare_bpi_request_for_payment(force: bool = False) -> Path:
    raw_path = (
        RAW_ROOT
        / "bpi_challenge_2020_request_for_payment"
        / "RequestForPayment.xes.gz"
    )
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing raw file: {raw_path}. Run scripts/download_paper_data.py first."
        )

    output_path = (
        INTERIM_ROOT
        / "bpi_challenge_2020_request_for_payment"
        / "request_for_payment_events.csv"
    )
    if output_path.exists() and not force:
        print(f"[SKIP] {output_path} already exists.")
        return output_path

    print(f"[PREP] Parsing {raw_path}")
    num_rows = write_rows_to_csv(xes_events(raw_path), output_path)
    print(f"[OK] Wrote {num_rows} events to {output_path}")
    return output_path


def require_pm4py():
    try:
        import pm4py  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Preparing the Order Management OCEL requires `pm4py`.\n"
            "Install it in the local environment with:\n"
            "  python -m pip install pm4py pandas"
        ) from exc
    return pm4py


def load_ocel_with_pm4py(pm4py_module, raw_path: Path):
    loaders = [
        lambda: pm4py_module.read_ocel(str(raw_path)),
        lambda: pm4py_module.read_ocel2(str(raw_path)),
        lambda: pm4py_module.read_ocel_json(str(raw_path)),
    ]

    for loader in loaders:
        try:
            return loader()
        except Exception:
            continue

    raise RuntimeError(
        f"Unable to load {raw_path} with the installed pm4py version."
    )


def flatten_order_management(force: bool = False) -> Path:
    raw_path = RAW_ROOT / "order_management" / "order-management.json"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing raw file: {raw_path}. Run scripts/download_paper_data.py first."
        )

    output_path = (
        INTERIM_ROOT / "order_management" / "order_management_flattened_order.csv"
    )
    if output_path.exists() and not force:
        print(f"[SKIP] {output_path} already exists.")
        return output_path

    pm4py_module = require_pm4py()
    ocel = load_ocel_with_pm4py(pm4py_module, raw_path)

    flatteners = [
        lambda: pm4py_module.ocel_flattening(ocel, "orders"),
        lambda: pm4py_module.flatten_ocel(ocel, "orders"),
        lambda: pm4py_module.ocel_flattening(ocel, "order"),
        lambda: pm4py_module.flatten_ocel(ocel, "order"),
    ]

    flattened = None
    for flattener in flatteners:
        try:
            flattened = flattener()
            break
        except Exception:
            continue

    if flattened is None:
        raise RuntimeError(
            "Unable to flatten the Order Management OCEL on object type `orders`."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(flattened, "to_csv"):
        flattened.to_csv(output_path, index=False)
    else:
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            for row in flattened:
                writer.writerow(row)

    print(f"[OK] Wrote flattened Order Management log to {output_path}")
    return output_path


def apply_manual_adjustment(spec_path: Path, force: bool = False) -> Optional[Path]:
    with spec_path.open("r", encoding="utf-8") as handle:
        spec = json.load(handle)

    source_csv = REPO_ROOT / spec["source_csv"]
    output_csv = REPO_ROOT / spec["output_csv"]
    operations = spec.get("operations", [])

    if not source_csv.exists():
        raise FileNotFoundError(
            f"Manual adjustment source file does not exist: {source_csv}"
        )
    if output_csv.exists() and not force:
        print(f"[SKIP] {output_csv} already exists.")
        return output_csv

    if operations:
        raise NotImplementedError(
            "The adjustment runner currently accepts the spec format, but the "
            "paper-specific mutation still needs to be formalized."
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_csv, output_csv)
    print(
        "[OK] No adjustment operations were defined; copied the flattened log to "
        f"{output_csv}"
    )
    return output_csv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["all", "order_management", "bpi_request_for_payment"],
        default="all",
        help="Dataset subset to prepare.",
    )
    parser.add_argument(
        "--manual-adjustment-spec",
        type=Path,
        help="Optional JSON specification for the paper-specific manual adjustment.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild outputs even if they already exist.",
    )
    args = parser.parse_args()

    if args.dataset in {"all", "bpi_request_for_payment"}:
        prepare_bpi_request_for_payment(force=args.force)

    if args.dataset in {"all", "order_management"}:
        flatten_order_management(force=args.force)
        if args.manual_adjustment_spec is not None:
            apply_manual_adjustment(args.manual_adjustment_spec, force=args.force)

    print("\nPreparation procedure completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
