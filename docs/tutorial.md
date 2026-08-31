# Tutorial: from event log to explanation

This tutorial uses a flat event CSV. XES files follow the same path after
installing `.[xes]`.

## Input shape

Each row is one event. At minimum, provide a case identifier and activity:

```csv
case_id,activity,timestamp,outcome
1,Request received,2026-01-01T09:00:00Z,approved
1,Review,2026-01-01T09:05:00Z,approved
1,Approve,2026-01-01T09:20:00Z,approved
2,Request received,2026-01-02T09:00:00Z,rejected
2,Escalate,2026-01-02T10:00:00Z,rejected
2,Reject,2026-01-02T12:00:00Z,rejected
```

Group attributes must be constant within a case because the partition is
trace-level.

## CLI workflow

```bash
provex event-log \
  --input events.csv \
  --partition attribute \
  --group-column outcome \
  --candidate-family declare \
  --candidate-family structural \
  --candidate-family temporal \
  --scorer contrastive \
  --min-support 0.50 \
  --top-k 3 \
  --output-dir explanation
```

Other partitions are available without changing the rest of the pipeline:

```bash
# Six most frequent exact variants
provex event-log --input events.csv --partition variant --variant-top-k 6 \
  --output-dir explanation-variants

# Three activity-profile clusters
provex event-log --input events.csv --partition cluster --clusters 3 \
  --output-dir explanation-clusters
```

Use explicit input column names when they differ from common process-mining
conventions:

```bash
provex event-log \
  --input events.csv \
  --case-id-column process_instance \
  --activity-column task_name \
  --timestamp-column completed_at \
  --partition attribute \
  --group-column outcome \
  --output-dir explanation
```

Run `provex event-log --help` for every option.

## Python workflow

```python
import pandas as pd

from provex import (
    build_trace_table,
    build_provex_run_from_traces,
    partition_by_attribute,
    write_provex_artifacts,
)

events = pd.read_csv("events.csv")
traces = build_trace_table(
    events,
    trace_attribute_cols=["outcome"],
)
partition = partition_by_attribute(traces, attribute="outcome")

run = build_provex_run_from_traces(
    traces,
    partition,
    candidate_families=("declare", "structural", "temporal"),
    min_support=0.50,
    scorer="contrastive",
    top_k=3,
)
write_provex_artifacts(
    run,
    "explanation",
    plot_view="figure",
    process_details="Approval outcomes",
)
```

For paper-aligned external discovery, install `.[declare]` and set
`candidate_backend="declare4py"`. Cache expensive candidate discovery with
`candidate_cache_dir=".cache/provex"`.

## Reading the result

Start with `ranked_explanations.csv`, not only the picture:

- `support` is the fraction of target-group traces satisfying the constraint;
- `comparison_support` is the strongest competing support for the default
  scorer;
- `support_gap` is their signed difference;
- `exclusivity` measures concentration in the target group;
- `contrastive_score` combines support, exclusivity, and positive margin;
- `selection_rank` records the redundancy-aware retained order.

A missing rule means it was not retained under the selected candidate
vocabulary, thresholds, scorer, and top-k budget. It does not mean the behavior
never occurs.
