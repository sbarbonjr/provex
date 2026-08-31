# ProVEx Explanation Summary

- Source: `results/case-studies/candidates/road_fines.csv`
- Scorer: `contrastive`
- Top-k per community: `3`
- Communities covered: `4`
- Ranked explanations: `12`

## Per-Community Top Rules

### Variant 1

| Rule | Count | Score |
| --- | ---: | ---: |
| `Existence | ['Insert Date Appeal to Prefecture']` | 3906 | 0.8761 |
| `Response | ['Create Fine', 'Insert Date Appeal to Prefecture']` | 3906 | 0.8761 |
| `Response | ['Create Fine', 'Send Appeal to Prefecture']` | 3859 | 0.8550 |

### Variant 2

| Rule | Count | Score |
| --- | ---: | ---: |
| `End | ['Send Fine']` | 20385 | 0.9892 |
| `Chain Response | ['Insert Fine Notification', 'Insert Date Appeal to Prefecture']` | 20385 | 0.1187 |
| `Precedence | ['Insert Date Appeal to Prefecture', 'Add penalty']` | 20385 | 0.1112 |

### Variant 3

| Rule | Count | Score |
| --- | ---: | ---: |
| `Existence | ['Payment']` | 66820 | 0.6875 |
| `Response | ['Create Fine', 'Payment']` | 66820 | 0.6875 |
| `End | ['Payment']` | 66457 | 0.6871 |

### Variant 4

| Rule | Count | Score |
| --- | ---: | ---: |
| `Existence | ['Send for Credit Collection']` | 59013 | 1.0000 |
| `Response | ['Create Fine', 'Send for Credit Collection']` | 59013 | 1.0000 |
| `End | ['Send for Credit Collection']` | 58997 | 0.9995 |

## Coverage

| Variant | Ranked rules |
| --- | ---: |
| 1 | 3 |
| 2 | 3 |
| 3 | 3 |
| 4 | 3 |
