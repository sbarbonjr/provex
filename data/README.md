# Data Procedures

## Purpose

This directory contains the reproducible data procedures for the ProVEx journal
artifact. The goal is to recreate the event logs used in the CAiSE ProVEx paper
and prepare them in a form that can be consumed by the upcoming package and
tests.

The current procedures cover the two paper datasets:

- `OrderManagement OCEL`
- `BPI Challenge 2020: Request For Payment`

## Source Datasets

### 1. Order Management OCEL

- Paper dataset name: `OrderManagement OCEL`
- Current downloadable source: Zenodo record `8428112`
- DOI: `10.5281/zenodo.8428112`
- Raw file used here: `order-management.json`
- Download URL used by the script:
  `https://zenodo.org/records/8428112/files/order-management.json?download=1`

Note:
The CAiSE paper cites a Zenodo record in the `842811` range. The currently
working public record for `order-management.json` is `8428112`. The procedure
below uses the concrete downloadable file rather than the stale paper pointer.

### 2. BPI Challenge 2020: Request For Payment

- Paper dataset name: `BPI Challenge 2020: Request For Payment`
- Source: 4TU.ResearchData
- DOI: `10.4121/uuid:895b26fb-6f25-46eb-9e48-0dca26fcd030`
- Raw file used here: `RequestForPayment.xes.gz`
- Download endpoint used by the script:
  `https://data.4tu.nl/ndownloader/items/a6f651a7-5ce0-4bc6-8be1-a7747effa1cc/versions/1`

## Local Layout

```text
data/
├── README.md
├── order_management_manual_adjustment.example.json
├── raw/
│   ├── order_management/
│   │   └── order-management.json
│   └── bpi_challenge_2020_request_for_payment/
│       ├── source.zip
│       ├── README.txt
│       └── RequestForPayment.xes.gz
├── interim/
│   ├── order_management/
│   │   └── order_management_flattened_order.csv
│   └── bpi_challenge_2020_request_for_payment/
│       └── request_for_payment_events.csv
└── processed/
    └── order_management/
        └── order_management_flattened_order_adjusted.csv
```

`raw/` stores downloaded source files.

`interim/` stores deterministic conversions that are close to the source data.

`processed/` stores branch- or paper-specific derivatives, including the
manually adjusted Order Management variant if and when that transformation is
fully reconstructed.

## Requirements

The downloader only requires the Python standard library.

The preparation script has two modes:

- `BPI Request For Payment`: standard-library only
- `Order Management flattening`: requires `pm4py`

Recommended setup:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pm4py pandas
```

`pandas` is recommended because many `pm4py` flattening routines return a
DataFrame-like object and CSV export becomes simpler and more stable.

## Step 1. Download the Paper Data

Run:

```bash
python scripts/download_paper_data.py
```

This downloads:

- `data/raw/order_management/order-management.json`
- `data/raw/bpi_challenge_2020_request_for_payment/source.zip`
- `data/raw/bpi_challenge_2020_request_for_payment/README.txt`
- `data/raw/bpi_challenge_2020_request_for_payment/RequestForPayment.xes.gz`

## Step 2. Prepare the BPI Request For Payment Log

Run:

```bash
python scripts/prepare_paper_data.py --dataset bpi_request_for_payment
```

This creates:

- `data/interim/bpi_challenge_2020_request_for_payment/request_for_payment_events.csv`

The exported CSV is a flat event table parsed from the XES file. It keeps the
case identifier and all event attributes that can be read from the source log.

## Step 3. Prepare the Order Management OCEL

Run:

```bash
python scripts/prepare_paper_data.py --dataset order_management
```

If `pm4py` is available, the script:

- loads `order-management.json`
- flattens the OCEL on object type `orders`
- exports the flattened event table to
  `data/interim/order_management/order_management_flattened_order.csv`

This matches the paper statement that the Order Management OCEL was flattened
on the order object before analysis. In the concrete OCEL file, the actual
object type label is `orders`, plural.

## Step 4. Manual Adjustment for the Paper Example

The paper states that one Order Management variant was manually adjusted to
increase the visible variability in the example. The exact mutation is not
described in enough detail to reconstruct it faithfully from the paper alone.

For that reason, this repository provides a reproducible hook rather than a
guessed transformation:

```bash
python scripts/prepare_paper_data.py \
  --dataset order_management \
  --manual-adjustment-spec data/order_management_manual_adjustment.example.json
```

The example JSON documents the expected schema for future reconstruction of the
paper-specific adjustment. Once the exact case mutation is known, the same
specification can be replayed deterministically.

## Expected Artefacts

### Raw

- `data/raw/order_management/order-management.json`
- `data/raw/bpi_challenge_2020_request_for_payment/RequestForPayment.xes.gz`

### Interim

- `data/interim/order_management/order_management_flattened_order.csv`
- `data/interim/bpi_challenge_2020_request_for_payment/request_for_payment_events.csv`

### Processed

- `data/processed/order_management/order_management_flattened_order_adjusted.csv`
  if a manual adjustment spec is supplied

## Reproducibility Notes

- The BPI procedure is fully automated.
- The Order Management flattening is automated once `pm4py` is installed.
- The paper-specific manual adjustment is intentionally not guessed. The script
  supports replaying it once the exact transformation is documented.
- These procedures are designed to feed future smoke tests and unit tests with
  stable local artefacts instead of notebook-only data handling.

## Smoke Tests

The repository includes a small smoke-test suite for these procedures in
`tests/test_data_procedures.py`.

Run it with:

```bash
python -m unittest discover -s tests -v
```

## Quick Visualization Demo

Once `plotly` is installed, you can render a small ProVEx example directly from
the toy rules CSV:

```bash
python scripts/render_provex.py \
  --input data/toy_rules.csv \
  --output data/processed/toy_provex.html \
  --top-k 3 \
  --scorer tfidf \
  --view compact-axes \
  --title ProVEx
```

This writes an interactive HTML figure to `data/processed/toy_provex.html`.

## Full Pipeline Demo

To generate the current report artifacts together:

```bash
python scripts/run_provex_pipeline.py \
  --input data/toy_rules.csv \
  --output-dir data/processed/provex_toy \
  --top-k 3 \
  --scorer tfidf \
  --view compact-axes \
  --title ProVEx
```

This writes:

- `data/processed/provex_toy/ranked_explanations.csv`
- `data/processed/provex_toy/summary.md`
- `data/processed/provex_toy/provex.html`
