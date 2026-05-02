# ProVEx

ProVEx is a Python research package for contrastive explanations of process
variants. It turns rule occurrences or event-log-derived candidate constraints
into ranked explanations and process-aware visual artifacts.

The repository is organized as an installable package, with a public API under
`provex`, a `provex` command-line interface, runnable examples, tests, and an
EAAI reproducibility path.

## Install

```bash
python -m pip install -e ".[dev,experiments]"
```

For XES event-log loading and external DECLARE mining, install optional extras:

```bash
python -m pip install -e ".[xes,declare,experiments,dev]"
```

## Quick Start

Run the toy rule pipeline:

```bash
provex run \
  --input data/toy_rules.csv \
  --output-dir examples/output/toy_pipeline \
  --top-k 2 \
  --scorer tfidf \
  --view figure
```

Use the Python API:

```python
from provex import build_provex_run, write_provex_artifacts

run = build_provex_run("data/toy_rules.csv", top_k=2, scorer="tfidf")
write_provex_artifacts(run, "examples/output/toy_pipeline", plot_view="figure")
```

## Research Reproducibility

The notebook path for paper reproduction starts at:

```text
experiments/EAAI_experiments.ipynb
```

It runs a self-contained toy experiment by default, then points to the larger
benchmark scripts for Road Fines, Sepsis, BPI 2017, BPI 2020, and synthetic
logs. External event-log datasets are intentionally downloaded/prepared by
script rather than committed to Git.

Key commands:

```bash
python scripts/generate_synthetic_log.py
python scripts/generate_temporal_synthetic_log.py
python scripts/run_benchmark.py --dataset toy_pipeline
python scripts/run_full_evaluation.py --dataset road_fines --stage all
```

## GitHub Project Proposal

Recommended public repository layout:

```text
provex/
  candidates/       # candidate mining
  data/             # log/rule loading helpers
  evaluation/       # metrics and benchmark runner API
  explanation/      # end-to-end workflow objects
  graph/            # graph construction
  partitioning/     # cohorts, variants, clustering
  reporting/        # CSV and Markdown outputs
  scoring/          # frequency, TF-IDF, contrastive ranking
  visualization/    # Plotly and Matplotlib renderers
experiments/
  EAAI_experiments.ipynb
examples/
scripts/
tests/
ProVEx_EAAI/
```

Before making the repository public, replace the placeholder GitHub URLs in
`pyproject.toml`, choose a license, and decide whether generated artifacts under
`examples/output/` should stay in the repository or be attached as release
assets.
