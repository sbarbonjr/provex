# Examples

This directory collects runnable examples for the current ProVEx package.

The repository now exposes two example paths:

1. CSV rule examples for the current notebook-derived baseline pipeline
2. event-log examples built from `XES -> traces -> partition -> DECLARE candidates -> contrastive ranking -> graph`

Both styles write:

- `ranked_explanations.csv`
- `summary.md`
- `provex.svg`
- `provex.png`

## Examples

### `examples/in_memory_toy_example.py`

Builds a tiny rule-occurrence table in memory and prints:

- the ranked explanations
- a compact graph summary

Run it with:

```bash
.venv/bin/python examples/in_memory_toy_example.py
```

### `examples/run_toy_pipeline.py`

Runs the current package workflow on `data/toy_rules.csv` and writes:

- `ranked_explanations.csv`
- `summary.md`
- `provex.svg`
- `provex.png`

The figure example uses the Matplotlib swimlane view.

Run it with:

```bash
.venv/bin/python examples/run_toy_pipeline.py
```

The output is written under `examples/output/toy_pipeline/`.

### `examples/run_loan_application.py`

Runs the compact-axes ProVEx example for the loan application rule set and writes
the artifacts under `examples/output/loan_application/`.

Run it with:

```bash
.venv/bin/python examples/run_loan_application.py
```

### `examples/run_expense_claim.py`

Runs the compact-axes ProVEx example for the expense claim rule set and writes
the artifacts under `examples/output/expense_claim/`.

Run it with:

```bash
.venv/bin/python examples/run_expense_claim.py
```

### `examples/run_bpi_2017.py`

Runs the event-log pipeline on the prepared BPI 2017 event log using
literature-backed exact trace variants (Setting A). Because BPI 2017 has a long
variant tail, the example keeps only the most frequent exact variants and
buckets the rest into `Other Variants`. It writes artifacts under
`examples/output/bpi_2017/`, and it also materializes explicit variant artifacts
under `examples/output/bpi_2017/variants/`.

Prerequisite:

```bash
.venv/bin/python scripts/download_benchmark_data.py --dataset bpi_2017
.venv/bin/python scripts/prepare_benchmark_data.py --dataset bpi_2017
```

Run it with:

```bash
.venv/bin/python examples/run_bpi_2017.py
```

You can also extract exact variants directly from raw logs or prepared event
CSVs with:

```bash
.venv/bin/python scripts/extract_variants.py \
  --input data/interim/bpi_2017/bpi_2017_events.csv \
  --output-dir data/interim/bpi_2017/exact_variants \
  --top-k 6 \
  --min-cases 250 \
  --trace-attr outcome
```

### `examples/run_sepsis.py`

Runs the event-log pipeline on the Sepsis XES log, partitions traces by the
derived `outcome_group` column, and writes artifacts under
`examples/output/sepsis/`.

Prerequisite:

```bash
.venv/bin/python scripts/download_benchmark_data.py --dataset sepsis
.venv/bin/python scripts/prepare_benchmark_data.py --dataset sepsis
```

Run it with:

```bash
.venv/bin/python examples/run_sepsis.py
```

### `examples/run_request_for_payment.py`

Runs the event-log pipeline on the prepared BPI 2020 Request for Payment log,
partitions traces by the derived `decision_outcome` column, and writes artifacts
under `examples/output/request_for_payment/`.

Prerequisite:

```bash
.venv/bin/python scripts/download_benchmark_data.py --dataset bpi_2020
.venv/bin/python scripts/prepare_benchmark_data.py --dataset bpi_2020
```

Run it with:

```bash
.venv/bin/python examples/run_request_for_payment.py
```

### `examples/run_road_fines.py`

Runs the event-log pipeline on the prepared Road Fines log, partitions traces by
the derived `outcome_group` column, and writes artifacts under
`examples/output/road_fines/`.

Prerequisite:

```bash
.venv/bin/python scripts/download_benchmark_data.py --dataset road_fines
.venv/bin/python scripts/prepare_benchmark_data.py --dataset road_fines
```

Run it with:

```bash
.venv/bin/python examples/run_road_fines.py
```

### `examples/run_synthetic_log.py`

Runs the event-log pipeline on the planted-pattern synthetic XES log and writes
artifacts under `examples/output/synthetic_log/`.

Prerequisite:

```bash
.venv/bin/python scripts/generate_synthetic_log.py
```

Run it with:

```bash
.venv/bin/python examples/run_synthetic_log.py
```

### `examples/run_temporal_synthetic_log.py`

Runs the event-log pipeline on the temporal-pattern synthetic XES log and writes
artifacts under `examples/output/temporal_synthetic_log/`.

Prerequisite:

```bash
.venv/bin/python scripts/generate_temporal_synthetic_log.py
```

Run it with:

```bash
.venv/bin/python examples/run_temporal_synthetic_log.py
```

### `examples/run_declare4py_toy.py`

Runs a minimal in-memory `Declare4Py` sanity check with two tiny groups and
prints the mined `Init` / `End` / `Response` style candidates directly to the
terminal. This is useful as a fast regression check when changing the DECLARE
backend integration.

Run it with:

```bash
.venv/bin/python examples/run_declare4py_toy.py
```
