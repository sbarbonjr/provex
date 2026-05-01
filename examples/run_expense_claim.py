#!/usr/bin/env python3
"""Run the ProVEx workflow on the expense claim compliance dataset.

Groups
------
  Variant 1 (community 0) — Standard path
      Submit Claim → Pre-Approve Claim → Approve Claim → Process Payment.
      All control gates are respected.

  Variant 2 (community 1) — Compliance bypass
      Submit Claim → Approve Claim → Process Payment.
      Pre-approval is absent (Absence constraint).  This group represents
      a potential compliance risk: claims are approved without the
      intermediate validation step.

  Variant 3 (community 2) — Resubmission loop
      Submit Claim → Pre-Approve Claim → Resubmit Claim → ...
      Claims cycle back for resubmission before reaching approval.
      Characterised by Existence(Resubmit Claim) and a Response loop.

  Variant 4 (community 3) — Rejected and escalated
      Submit Claim → Reject Claim → Escalate Claim.
      Claims do not reach payment; they are rejected and escalated.
      Characterised by Existence(Reject Claim) and Absence(Process Payment).

Motivation
----------
A standard DFG or variant list cannot easily answer: "Which behavioral
constraints distinguish the bypass group from the standard group?"
ProVEx ranks and graphs the discriminative constraints per group, making
the compliance deviation immediately visible.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.explanation.workflow import build_provex_run, summarize_graph, write_provex_artifacts


INPUT_PATH = REPO_ROOT / "data" / "expense_claim_rules.csv"
OUTPUT_DIR = REPO_ROOT / "examples" / "output" / "expense_claim"

PROCESS_DETAILS = "Expense Claim"


def main() -> int:
    run = build_provex_run(INPUT_PATH, top_k=3, scorer="tfidf")
    outputs = write_provex_artifacts(
        run,
        OUTPUT_DIR,
        title="ProVEx",
        include_plot=True,
        plot_view="figure",
        process_details=PROCESS_DETAILS,
        start_activities=["Submit Claim"],
        end_activities=["Process Payment", "Escalate Claim"],
    )
    summary = summarize_graph(run.graph)

    print(f"Input:            {INPUT_PATH}")
    print(f"Output directory: {OUTPUT_DIR}")
    for artifact_name, artifact_path in outputs.items():
        print(f"  {artifact_name}: {artifact_path}")
    print(f"Graph summary:    {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
