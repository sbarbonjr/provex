#!/usr/bin/env python3
"""Run the ProVEx workflow on the loan application outcome dataset.

Groups
------
  Variant 1 (community 0) — Fast approval
      Submit → Check Documents → Credit Check → Approve Loan →
      Issue Loan Offer → Process Disbursement.
      Risk assessment is absent (Absence constraint).  Applications are
      approved directly after the credit check, without an intermediate
      risk evaluation step.

  Variant 2 (community 1) — Standard approval with risk assessment
      Submit → Check Documents → Credit Check → Assess Risk →
      Approve Loan → Issue Loan Offer → Process Disbursement.
      Full control-flow is respected, including a mandatory risk
      assessment between credit check and approval.

  Variant 3 (community 2) — Slow / information-requesting path
      Submit → Check Documents → Credit Check → Request More Info →
      Credit Check → ... (loop).
      Applications in this group trigger a back-and-forth loop where
      additional information is requested and the credit check is
      repeated.  Characterised by Existence(Request More Info) and an
      AlternateResponse loop between Request More Info and Credit Check.

  Variant 4 (community 3) — Rejected
      Submit → Check Documents → Credit Check → Reject Application →
      Send Rejection Notice.
      Applications do not reach approval; they are rejected directly
      after the credit check.  Absence(Approve Loan) is the key marker.

Motivation
----------
An analyst looking at this process needs to answer: "What behavioral
pattern distinguishes fast-approved applications from those that go
through the full risk assessment?"  A DFG shows all paths mixed
together.  ProVEx ranks the discriminative constraints (e.g.,
ChainResponse(Credit Check, Approve Loan) vs.
ChainResponse(Credit Check, Assess Risk)) and places them in a
contrastive graph, making the structural difference immediately legible.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from provex.explanation.workflow import build_provex_run, summarize_graph, write_provex_artifacts


INPUT_PATH = REPO_ROOT / "data" / "loan_application_rules.csv"
OUTPUT_DIR = REPO_ROOT / "examples" / "output" / "loan_application"

PROCESS_DETAILS = "Loan Application"


def main() -> int:
    run = build_provex_run(INPUT_PATH, top_k=3, scorer="tfidf")
    outputs = write_provex_artifacts(
        run,
        OUTPUT_DIR,
        title="ProVEx",
        include_plot=True,
        plot_view="figure",
        process_details=PROCESS_DETAILS,
        start_activities=["Submit Application"],
        end_activities=["Issue Loan Offer", "Send Rejection Notice"],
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
