

https://github.com/user-attachments/assets/62495803-7d7b-47aa-882e-675ce1a85285

# ProVEx

[![Tests](https://github.com/sbarbonjr/provex/actions/workflows/tests.yml/badge.svg)](https://github.com/sbarbonjr/provex/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.engappai.2026.116919-blue.svg)](https://doi.org/10.1016/j.engappai.2026.116919)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25187707.svg)](https://doi.org/10.5281/zenodo.25187707)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbarbonjr/provex/blob/main/notebooks/provex_quickstart.ipynb)

**Process Variant Explanations (ProVEx)** compares groups of process executions,
mines declarative structural and temporal evidence, ranks that evidence under a
fixed explanation budget, and aligns the selected constraints in one swimlane
view.

This is the software and reproducibility repository for the paper
[**“Group-level process explanations with declarative
constraints,”**](https://doi.org/10.1016/j.engappai.2026.116919) published in
*Engineering Applications of Artificial Intelligence* (vol. 189, part 2,
article 116919, 2027). It contains the installable Python
package, command-line interface, tutorials, paper experiment code, final
aggregate results, and every ProVEx case-study figure used by the study.

![ProVEx on the Road Fines outcomes](results/case-studies/road_fines/provex.png)

https://github.com/user-attachments/assets/ada2bb56-f4a7-450c-ae4c-d7021e4aaa6c

## What is here

| Goal | Start here |
| --- | --- |
| Try ProVEx in the browser | [Colab quick-start notebook](https://colab.research.google.com/github/sbarbonjr/provex/blob/main/notebooks/provex_quickstart.ipynb) |
| Try ProVEx in two minutes | [Quick start](#quick-start) |
| Explain a CSV or XES event log | [CLI tutorial](docs/tutorial.md) |
| Understand the algorithm | [Technical method](docs/method.md) |
| Inspect every study-case plot | [Case-study gallery](results/case-studies/README.md) |
| Trace paper claims to files | [Paper/result crosswalk](docs/paper-crosswalk.md) |
| Reproduce the experiments | [Reproducibility guide](docs/reproducibility.md) |
| Download the public logs | [Data guide](data/README.md) |

## Quick start

ProVEx requires Python 3.10 or newer.

```bash
git clone https://github.com/sbarbonjr/provex.git
cd provex
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Run the self-contained rule-table example:

```bash
provex run \
  --input data/toy_rules.csv \
  --output-dir provex-output \
  --top-k 3 \
  --scorer contrastive \
  --view figure
```

The output directory contains:

- `ranked_explanations.csv`: exact rules, supports, scores, and ranks;
- `summary.md`: compact human-readable report;
- `provex.svg` and `provex.png`: static swimlane figures.

To explain an event CSV grouped by an existing trace attribute:

```bash
provex event-log \
  --input my_events.csv \
  --partition attribute \
  --group-column outcome \
  --candidate-family declare \
  --candidate-family structural \
  --candidate-family temporal \
  --min-support 0.60 \
  --top-k 3 \
  --output-dir provex-output
```

CSV inputs need case, activity, and optional timestamp columns. ProVEx recognizes
the usual names (`case_id` or `case:concept:name`, `activity` or `concept:name`,
and `timestamp` or `time:timestamp`); custom names can be passed explicitly.
XES loading is available through the `xes` extra.

## Python API

```python
from provex import build_provex_run, write_provex_artifacts

run = build_provex_run(
    "data/toy_rules.csv",
    scorer="contrastive",
    top_k=3,
)
write_provex_artifacts(
    run,
    "provex-output",
    plot_view="figure",
)
```

For event logs, the API separates trace construction, partitioning, candidate
mining, scoring, selection, and rendering. This makes the group definition and
all analytical choices explicit. See the [complete API tutorial](docs/tutorial.md).

## Installation options

```bash
# Core library, CLI, CSV workflows, internal candidate miner
python -m pip install -e .

# XES loading with pm4py
python -m pip install -e ".[xes]"

# External DECLARE discovery with Declare4Py
python -m pip install -e ".[declare]"

# Full paper reproduction and development environment
python -m pip install -e ".[all]"
```

The CLI defaults to the deterministic internal DECLARE implementation. Use
`--declare-backend declare4py` when the `declare` extra is installed and exact
alignment with the paper configuration is required.

## Paper results at a glance

The final run uses 30 independently generated realizations for each synthetic
benchmark and 200 stratified case-level bootstrap samples for each real log.
Values below are means from
[`results/paper/E1/aggregate_metrics.csv`](results/paper/E1/aggregate_metrics.csv).

| Dataset | ProVEx-Contrastive macro-F1 | ProVEx-MI macro-F1 | Contrastive top-3 stability |
| --- | ---: | ---: | ---: |
| BPI 2017 | 0.834 | 0.821 | 0.746 |
| Road Fines | 0.993 | 0.993 | 0.871 |
| Sepsis (clustered) | 0.848 | 0.854 | 0.591 |
| Synthetic (structural) | 1.000 | 1.000 | 1.000 |
| Synthetic (mixed temporal) | 1.000 | 1.000 | 1.000 |

Macro-F1 measures the discriminative information retained by the selected
constraints; it is not a direct measure of human interpretability or causal
importance. The moderate Sepsis stability means its displayed rules should be
treated as sample-sensitive representatives. See the
[result interpretation guide](docs/paper-crosswalk.md) for the full caveats.

## Repository map

```text
provex/                 Installable library and CLI
docs/                   Method, tutorial, and paper/result crosswalk
examples/               Small runnable workflows
notebooks/              Colab quick-start notebook
scripts/                Data, experiment, statistics, and figure pipelines
experiments/            Notebook and locked resampling protocol
data/synthetic/         Reproducible generated logs and ground truth
results/case-studies/   Figures, candidates, ranked rules, and summaries
results/paper/          Final repeated, aggregate, and paired-test tables
tests/                  Unit, integration, CLI, and rendering tests
```

Large third-party event logs and derived event-level CSV files are deliberately
not committed. The repository records their public source URLs and preparation
steps in [`data/README.md`](data/README.md).

## Reproducing the paper

The fastest integrity check is:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/check_paper_results.py
provex run --input data/toy_rules.csv --output-dir /tmp/provex-smoke --skip-plot
```

Full experiments are computationally substantial. Follow
[`docs/reproducibility.md`](docs/reproducibility.md), which distinguishes:

- `E1`: five scorer policies;
- `E2`: structural-only versus structural-plus-temporal candidates;
- `E3`: resampling and selection stability;
- `E4`: DRVA-style significance-filter comparison;
- `E5`: support and explanation-budget sensitivity.

The committed results are the final **complete-support, redundancy-aware
selection** run. Earlier development runs are intentionally excluded.

## Scope and limitations

ProVEx explains differences among observed groups. It does not establish that a
displayed rule is causal, operationally actionable, or clinically meaningful.
The candidate vocabulary does not encode every possible loop, concurrency,
gateway, resource-calendar, or causal mechanism. The mixed temporal synthetic
benchmark changes activity sequences as well as timing, so it is not a pure
temporal causal isolation.

## Citation

The paper is published in *Engineering Applications of Artificial
Intelligence*:

> Iuliana Malina Grigore, Azin Moradbeikie, Gabriel Marques Tavares, Paolo
> Ceravolo, Sylvio Barbon Junior. **Group-level process explanations with
> declarative constraints.** *Engineering Applications of Artificial
> Intelligence*, 189(Part 2):116919, 2027.
> [doi:10.1016/j.engappai.2026.116919](https://doi.org/10.1016/j.engappai.2026.116919)

If you use ProVEx, please cite:

```bibtex
@article{grigore2027provex,
  title   = {Group-level process explanations with declarative constraints},
  author  = {Grigore, Iuliana Malina and Moradbeikie, Azin and Tavares, Gabriel Marques and Ceravolo, Paolo and Barbon Junior, Sylvio},
  journal = {Engineering Applications of Artificial Intelligence},
  volume  = {189},
  pages   = {116919},
  year    = {2027},
  issn    = {0952-1976},
  doi     = {10.1016/j.engappai.2026.116919},
  url     = {https://www.sciencedirect.com/science/article/pii/S0952197626032033}
}
```

The software is archived on Zenodo:
[doi:10.5281/zenodo.25187707](https://doi.org/10.5281/zenodo.25187707) (all
versions; v1.0.0 is
[doi:10.5281/zenodo.25187708](https://doi.org/10.5281/zenodo.25187708)).

The same paper and software metadata are in [`CITATION.cff`](CITATION.cff);
GitHub exposes them through its “Cite this repository” control.

## License

The code and repository-authored documentation are released under the
[MIT License](LICENSE). External datasets remain subject to their source terms;
they are not redistributed here.
