# ProVEx case-study gallery

Each directory contains the displayed `provex.png`/`provex.svg`, the exact
`ranked_explanations.csv`, and a compact `summary.md`. The `candidates/`
directory preserves the complete-support tables needed to regenerate the four
main manuscript figures without redistributing third-party logs.

## Synthetic structural patterns

[![Synthetic structural ProVEx](synthetic_log/provex.png)](synthetic_log/provex.png)

Four planted groups exercise ordered paths, repetition, absence, and delay.
Recovery claims distinguish literal matches from mapped vocabulary proxies.

## Mixed structural-temporal synthetic patterns

[![Mixed temporal ProVEx](temporal_synthetic_log/provex.png)](temporal_synthetic_log/provex.png)

This benchmark contains timing differences and group-dependent activity
sequences. It demonstrates mixed evidence, not pure temporal isolation.

## BPI Challenge 2017

[![BPI 2017 ProVEx](bpi_2017/provex.png)](bpi_2017/provex.png)

Six frequent exact trace variants; 18 selected constraints under a top-three
per-group budget.

## Road Traffic Fine Management

[![Road Fines ProVEx](road_fines/provex.png)](road_fines/provex.png)

Four outcome groups; 12 selected constraints. This is the most stable real-log
contrastive case study in the final experiment (mean top-three Jaccard 0.871).

## Clustered Sepsis

[![Clustered Sepsis ProVEx](sepsis_clustered/provex.png)](sepsis_clustered/provex.png)

Three activity-profile clusters; nine selected constraints. The contrastive
selection is only moderately stable under case resampling (0.591), so the plot
is illustrative rather than a unique clinical explanation.
