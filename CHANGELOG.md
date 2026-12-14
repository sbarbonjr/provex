# Changelog

All notable changes to ProVEx are documented here. The project follows
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-14

First stable release, accompanying the published paper:

> I. M. Grigore, A. Moradbeikie, G. M. Tavares, P. Ceravolo, S. Barbon Junior.
> *Group-level process explanations with declarative constraints.*
> Engineering Applications of Artificial Intelligence, 189 (Part 2), 116919, 2027.
> <https://doi.org/10.1016/j.engappai.2026.116919>

### Added

- Paper reference, DOI badge, and BibTeX entry in the README; full journal
  metadata in `CITATION.cff`.
- Colab quick-start notebook (`notebooks/provex_quickstart.ipynb`) that runs
  without external data.
- Video overview (`ProVEx.mp4`) linked from the README.
- `Paper`, `Documentation`, and `Changelog` links in the package metadata.

### Changed

- Figure and HTML outputs are written only as `provex.svg`, `provex.png`, and
  `provex.html`; the returned `svg`, `png`, and `html` keys point to them.
- `scripts/regenerate_final_swimlanes.py` writes `<dataset>_provex.png`.
- Development status raised to Beta.

### Deprecated

- `write_vexg_artifacts`, `plot_vexg_swimlane`, and `save_vexg_figure` now emit
  a `DeprecationWarning`. Use `write_provex_artifacts`, `plot_provex_swimlane`,
  and `save_provex_figure`. The aliases will be removed in 2.0.

### Removed

- Duplicate `vexg.svg`, `vexg.png`, and `vexg.html` outputs and the
  `svg_legacy`, `png_legacy`, and `html_legacy` output keys.
- Wrapper scripts `scripts/render_vexg.py` and `scripts/run_vexg_pipeline.py`;
  use `scripts/render_provex.py` and `scripts/run_provex_pipeline.py`.

## [0.2.0] - 2026-08-31

Initial public release of the ProVEx implementation, experiment code, and
paper results.

[1.0.0]: https://github.com/sbarbonjr/provex/releases/tag/v1.0.0
[0.2.0]: https://github.com/sbarbonjr/provex/commits/main
