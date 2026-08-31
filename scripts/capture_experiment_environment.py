#!/usr/bin/env python3
"""Record reproducibility and hardware metadata for an experiment run."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy
import pandas
import scipy
import sklearn


def _command_output(command: list[str]) -> str | None:
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def _physical_cores() -> int:
    value = _command_output(["lscpu", "-p=CORE,SOCKET"])
    if value:
        return len({line for line in value.splitlines() if line and not line.startswith("#")})
    return os.cpu_count() or 1


def environment_metadata() -> dict[str, object]:
    logical = os.cpu_count() or 1
    physical = _physical_cores()
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "logical_cpus": logical,
        "physical_cores": physical,
        "recommended_outer_workers": max(1, physical // 3),
        "recommended_inner_workers": min(3, physical),
        "memory": _command_output(["free", "-b"]),
        "cpu": _command_output(["lscpu"]),
        "git_revision": _command_output(["git", "rev-parse", "HEAD"]),
        "git_status": _command_output(["git", "status", "--short"]),
        "packages": {
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(environment_metadata(), indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
