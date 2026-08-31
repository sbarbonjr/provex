# ProVEx Explanation Summary

- Source: `results/case-studies/candidates/bpi_2017.csv`
- Scorer: `contrastive`
- Top-k per community: `3`
- Communities covered: `6`
- Ranked explanations: `18`

## Per-Community Top Rules

### Variant 1

| Rule | Count | Score |
| --- | ---: | ---: |
| `Chain Precedence | ['A_Accepted', 'O_Create Offer']` | 1056 | 0.0000 |
| `Chain Response | ['A_Concept', 'W_Complete application']` | 1056 | 0.0000 |
| `Precedence | ['A_Submitted', 'A_Cancelled']` | 1056 | 0.0000 |

### Variant 2

| Rule | Count | Score |
| --- | ---: | ---: |
| `Chain Response | ['A_Create Application', 'W_Complete application']` | 1021 | 1.0000 |
| `Long Mean Inter-Event Time | ['mean_inter_event_seconds']` | 913 | 0.6777 |
| `Short Directly-Follows Delay | ['W_Complete application', 'W_Complete application']` | 769 | 0.5673 |

### Variant 3

| Rule | Count | Score |
| --- | ---: | ---: |
| `Short Directly-Follows Delay | ['W_Call after offers', 'A_Complete']` | 465 | 0.0003 |
| `Chain Precedence | ['W_Complete application', 'A_Accepted']` | 734 | 0.0000 |
| `Chain Response | ['A_Create Application', 'A_Submitted']` | 734 | 0.0000 |

### Variant 4

| Rule | Count | Score |
| --- | ---: | ---: |
| `Long Directly-Follows Delay | ['W_Complete application', 'W_Complete application']` | 363 | 0.0430 |
| `Short Mean Inter-Event Time | ['mean_inter_event_seconds']` | 340 | 0.0232 |
| `Chain Precedence | ['A_Accepted', 'O_Create Offer']` | 451 | 0.0000 |

### Variant 5

| Rule | Count | Score |
| --- | ---: | ---: |
| `Long Directly-Follows Delay | ['A_Concept', 'A_Accepted']` | 305 | 0.7866 |
| `Chain Precedence | ['A_Cancelled', 'O_Cancelled']` | 332 | 0.0000 |
| `Chain Response | ['A_Create Application', 'A_Submitted']` | 332 | 0.0000 |

### Variant 6

| Rule | Count | Score |
| --- | ---: | ---: |
| `Long Case Duration | ['case_duration_seconds']` | 181 | 0.0704 |
| `Long Directly-Follows Delay | ['W_Complete application', 'A_Accepted']` | 195 | 0.0202 |
| `Chain Precedence | ['A_Accepted', 'O_Create Offer']` | 298 | 0.0000 |

## Coverage

| Variant | Ranked rules |
| --- | ---: |
| 1 | 3 |
| 2 | 3 |
| 3 | 3 |
| 4 | 3 |
| 5 | 3 |
| 6 | 3 |
