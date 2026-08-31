# ProVEx Explanation Summary

- Source: `results/case-studies/candidates/sepsis_clustered.csv`
- Scorer: `contrastive`
- Top-k per community: `3`
- Communities covered: `3`
- Ranked explanations: `9`

## Per-Community Top Rules

### Variant 1

| Rule | Count | Score |
| --- | ---: | ---: |
| `Directly Follows | ['Leucocytes', 'Leucocytes']` | 170 | 0.3281 |
| `Directly Follows | ['CRP', 'Leucocytes']` | 253 | 0.2209 |
| `Repeated Activity | ['Leucocytes']` | 262 | 0.1526 |

### Variant 2

| Rule | Count | Score |
| --- | ---: | ---: |
| `Response | ['Leucocytes', 'Release A']` | 471 | 0.0476 |
| `Response | ['CRP', 'Release A']` | 471 | 0.0458 |
| `Existence | ['Release A']` | 471 | 0.0386 |

### Variant 3

| Rule | Count | Score |
| --- | ---: | ---: |
| `Short Case Duration | ['case_duration_seconds']` | 223 | 0.8245 |
| `Short Mean Inter-Event Time | ['mean_inter_event_seconds']` | 220 | 0.7980 |
| `Precedence | ['CRP', 'LacticAcid']` | 186 | 0.0815 |

## Coverage

| Variant | Ranked rules |
| --- | ---: |
| 1 | 3 |
| 2 | 3 |
| 3 | 3 |
