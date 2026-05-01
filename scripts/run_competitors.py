#!/usr/bin/env python3
"""Run the implemented external competitors for the journal experiments."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="all",
        help="Dataset subset forwarded to the competitor runners.",
    )
    return parser.parse_args()


def _run(script_name: str, dataset: str) -> None:
    cmd = [str(REPO_ROOT / ".venv" / "bin" / "python"), str(REPO_ROOT / "scripts" / script_name), "--dataset", dataset]
    subprocess.run(cmd, check=True)


def main() -> int:
    args = parse_args()
    _run("run_competitor_flat_declare.py", args.dataset)
    _run("run_competitor_dfg.py", args.dataset)
    _run("run_competitor_c2_heatmap.py", args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
