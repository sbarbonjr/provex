#!/usr/bin/env python3
"""
Full evaluation orchestration for ProVEx paper competitors.

Runs:
1. All competitors (C1: DFG, C2: Heatmap, C3: Flat DECLARE)
2. Evaluation metrics (precision/recall/MRR, capability matrix, scalability)
3. Generates comparison tables for paper

Usage:
    python scripts/run_full_evaluation.py --dataset all --stage all
    python scripts/run_full_evaluation.py --dataset synthetic_log --stage run-competitors
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_command(cmd: list[str], label: str) -> int:
    """Execute a shell command with timing and error handling."""
    print(f"\n{'='*70}")
    print(f"[START] {label}")
    print(f"{'='*70}")
    start = time.perf_counter()
    try:
        result = subprocess.run(cmd, check=True)
        elapsed = time.perf_counter() - start
        print(f"[OK] {label} completed in {elapsed:.1f}s")
        return 0
    except subprocess.CalledProcessError as e:
        elapsed = time.perf_counter() - start
        print(f"[ERROR] {label} failed after {elapsed:.1f}s")
        return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        default="all",
        help="Dataset subset: 'all' or specific name (synthetic_log, road_fines, etc)",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "run-competitors", "evaluate", "build-tables"],
        default="all",
        help="Which stage(s) to run",
    )
    parser.add_argument(
        "--skip-competitors",
        action="store_true",
        help="Skip running competitors (only evaluate/build tables)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    all_stages = args.stage == "all"
    dataset_arg = ["--dataset", args.dataset]
    exit_code = 0

    print(f"""
╔════════════════════════════════════════════════════════════════╗
║         ProVEx Competitor Evaluation Pipeline                  ║
║                                                                ║
║  Dataset: {args.dataset:<44}║
║  Stages: {args.stage:<46}║
╚════════════════════════════════════════════════════════════════╝
    """)

    # Stage 1: Run Competitors
    if (all_stages or args.stage == "run-competitors") and not args.skip_competitors:
        # C1: DFG
        if exit_code == 0:
            cmd = [
                str(REPO_ROOT / ".venv" / "bin" / "python"),
                str(REPO_ROOT / "scripts" / "run_competitor_dfg.py"),
                *dataset_arg,
            ]
            exit_code = _run_command(cmd, f"C1 DFG ({args.dataset})")

        # C3: Flat DECLARE
        if exit_code == 0:
            cmd = [
                str(REPO_ROOT / ".venv" / "bin" / "python"),
                str(REPO_ROOT / "scripts" / "run_competitor_flat_declare.py"),
                *dataset_arg,
            ]
            exit_code = _run_command(cmd, f"C3 Flat DECLARE ({args.dataset})")

        # C2: Multiview Heatmap
        if exit_code == 0:
            cmd = [
                str(REPO_ROOT / ".venv" / "bin" / "python"),
                str(REPO_ROOT / "scripts" / "run_competitor_c2_heatmap.py"),
                *dataset_arg,
                "--top-k", "10",
            ]
            exit_code = _run_command(cmd, f"C2 Heatmap ({args.dataset})")

    # Stage 2: Evaluate Competitors
    if (all_stages or args.stage == "evaluate") and exit_code == 0:
        # C1 + C3 evaluation
        cmd = [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "scripts" / "evaluate_competitors.py"),
            *dataset_arg,
        ]
        exit_code = _run_command(cmd, f"Evaluate C1/C3 ({args.dataset})")

        # C2 evaluation
        if exit_code == 0:
            cmd = [
                str(REPO_ROOT / ".venv" / "bin" / "python"),
                str(REPO_ROOT / "scripts" / "evaluate_c2_heatmap.py"),
                *dataset_arg,
            ]
            exit_code = _run_command(cmd, f"Evaluate C2 ({args.dataset})")

    # Stage 3: Build Paper Tables
    if (all_stages or args.stage == "build-tables") and exit_code == 0:
        cmd = [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "scripts" / "build_paper_tables.py"),
        ]
        exit_code = _run_command(cmd, f"Build Paper Tables ({args.dataset})")

    # Summary
    print(f"\n{'='*70}")
    if exit_code == 0:
        print("[SUCCESS] Full evaluation completed successfully")
    else:
        print("[FAILED] Evaluation terminated with errors")
    print(f"{'='*70}\n")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
