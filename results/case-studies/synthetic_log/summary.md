# ProVEx Explanation Summary

- Source: `/home/sbarbonjr/projects/vexg/data/synthetic/planted_patterns/synthetic_log.xes`
- Scorer: `contrastive`
- Top-k per community: `3`
- Communities covered: `4`
- Ranked explanations: `12`

## Per-Community Top Rules

### Variant 1

| Rule | Count | Score |
| --- | ---: | ---: |
| `Directly Follows | ['Control Check', 'Escalate Review']` | 175 | 1.0000 |
| `Precedence | ['Escalation Follow-up', 'Approve Request']` | 175 | 1.0000 |
| `Response | ['Assess Request', 'Escalate Review']` | 175 | 1.0000 |

### Variant 2

| Rule | Count | Score |
| --- | ---: | ---: |
| `Chain Response | ['Assess Request', 'Approve Request']` | 175 | 1.0000 |
| `Directly Follows | ['Assess Request', 'Approve Request']` | 175 | 1.0000 |
| `End | ['Case Closed']` | 175 | 0.0000 |

### Variant 3

| Rule | Count | Score |
| --- | ---: | ---: |
| `Chain Response | ['Approve Request', 'Process Payment']` | 175 | 0.0000 |
| `Directly Follows | ['Assess Request', 'Control Check']` | 175 | 0.0000 |
| `End | ['Case Closed']` | 175 | 0.0000 |

### Variant 4

| Rule | Count | Score |
| --- | ---: | ---: |
| `Long Directly-Follows Delay | ['Approve Request', 'Process Payment']` | 175 | 1.0000 |
| `Long Directly-Follows Delay | ['Process Payment', 'Case Closed']` | 175 | 1.0000 |
| `Chain Response | ['Case Opened', 'Assess Request']` | 175 | 0.0000 |

## Coverage

| Variant | Ranked rules |
| --- | ---: |
| 1 | 3 |
| 2 | 3 |
| 3 | 3 |
| 4 | 3 |
