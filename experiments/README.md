# Experiments

This directory contains the notebook entry point for reproducing the ProVEx
paper experiments.

- `EAAD_experiments.ipynb`: self-contained reproducibility notebook that runs
  the package API on `data/toy_rules.csv` and documents the larger benchmark
  commands.

The notebook is intentionally small enough to run without downloading protected
or large public event logs. Full-scale datasets are prepared through scripts in
`scripts/`.
