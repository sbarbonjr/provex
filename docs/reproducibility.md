# Reproducibility guide

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
python -m pytest -q
```

The final worker, seed, and experiment settings are preserved in
`results/paper/run_configuration.json`. The public package uses bounded minimum
dependency versions for portability.

## 2. Zero-download checks

```bash
provex run --input data/toy_rules.csv --output-dir /tmp/provex-toy --skip-plot
python scripts/run_benchmark.py --dataset toy_pipeline --output-dir /tmp/provex-benchmark
python scripts/generate_synthetic_log.py
python scripts/generate_temporal_synthetic_log.py
```

## 3. External logs

Follow `data/README.md` to download and prepare BPI 2017, Road Fines, and
Sepsis. Check the resulting paths against `scripts/run_benchmark.py` before a
full run.

## 4. Regenerate paper case-study figures

The committed complete-support candidate tables allow the four main figures to
be regenerated without downloading the real event logs:

```bash
python scripts/regenerate_final_swimlanes.py \
  --assets /tmp/provex-paper-figures \
  --candidate-output results/case-studies/candidates \
  --artifact-output results/case-studies
```

This rewrites each figure, ranked-rule CSV, and Markdown summary from the
committed candidates.

## 5. Full repeated experiments

The full job is CPU-intensive and expects all prepared logs:

```bash
python scripts/capture_experiment_environment.py \
  --output results/local/environment.json

python scripts/run_revision_experiments.py \
  --output-root results/local/revision \
  --outer-workers 6 \
  --inner-workers 3
```

Worker counts may alter elapsed time but not the seed registry. The runner caps
nested parallelism against detected physical cores and limits BLAS/OpenMP
threads. Consult `python scripts/run_revision_experiments.py --help` because
available stage and resume flags are the authoritative interface.

Do not present deterministic reruns as independent trials. Synthetic
uncertainty comes from independent generation seeds; real-log uncertainty comes
from case-level resampling that preserves each trace as the sampling unit.
