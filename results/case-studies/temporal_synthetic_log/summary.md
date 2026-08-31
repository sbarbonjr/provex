# ProVEx Explanation Summary

- Source: `results/case-studies/candidates/temporal_synthetic_log.csv`
- Scorer: `contrastive`
- Top-k per community: `3`
- Communities covered: `4`
- Ranked explanations: `12`

## Per-Community Top Rules

### Variant 1

| Rule | Count | Score |
| --- | ---: | ---: |
| `Chain Response | ['Initial Assessment', 'Escalated']` | 200 | 1.0000 |
| `Directly Follows | ['Urgent Review', 'Decision Made']` | 200 | 1.0000 |
| `Long Mean Inter-Event Time | ['mean_inter_event_seconds']` | 200 | 1.0000 |

### Variant 2

| Rule | Count | Score |
| --- | ---: | ---: |
| `Directly Follows | ['Documentation Collected', 'Decision Made']` | 200 | 1.0000 |
| `Short Case Duration | ['case_duration_seconds']` | 200 | 1.0000 |
| `Short Directly-Follows Delay | ['Notification Sent', 'Case Closed']` | 200 | 1.0000 |

### Variant 3

| Rule | Count | Score |
| --- | ---: | ---: |
| `Directly Follows | ['Review Completed', 'Review Initiated']` | 200 | 1.0000 |
| `Long Case Duration | ['case_duration_seconds']` | 200 | 1.0000 |
| `Long Directly-Follows Delay | ['Decision Made', 'Notification Sent']` | 200 | 1.0000 |

### Variant 4

| Rule | Count | Score |
| --- | ---: | ---: |
| `Chain Response | ['Decision Made', 'Notification Sent']` | 200 | 0.0000 |
| `Directly Follows | ['Documentation Collected', 'Review Initiated']` | 200 | 0.0000 |
| `End | ['Case Closed']` | 200 | 0.0000 |

## Coverage

| Variant | Ranked rules |
| --- | ---: |
| 1 | 3 |
| 2 | 3 |
| 3 | 3 |
| 4 | 3 |
