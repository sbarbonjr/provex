# Experiments

`EAAI_experiments.ipynb` is a lightweight, zero-download notebook that checks
the public API and produces a toy figure. The full experiment runner is
`scripts/run_revision_experiments.py`; the locked seed and resampling design is
in `protocols/resampling.json`.

The final paper workflow contains five work packages:

| ID | Question | Output |
| --- | --- | --- |
| E1 | How do five ranking policies compare? | `results/paper/E1/` |
| E2 | What do temporal candidates contribute? | `results/paper/E2/` |
| E3 | How stable are selections under resampling? | `results/paper/E3/` |
| E4 | How does bounded ranking differ from a DRVA-style filter? | `results/paper/E4/` |
| E5 | How sensitive are results to support and top-k? | `results/paper/E5/` |

Use [`docs/reproducibility.md`](../docs/reproducibility.md) for environment,
data, smoke-test, figure-only, and full-run commands.
