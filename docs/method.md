# Technical method

ProVEx takes an event log and an explicit partition of its traces into groups.
Its output is a bounded set of group-distinctive declarative constraints and a
single aligned graph.

## Pipeline

```text
events -> traces -> partition -> candidate supports -> scorer -> MMR selection -> graph/artifacts
```

### 1. Trace table and partition

Events are collapsed into one row per case with an ordered activity tuple,
trace length, optional timestamps, duration features, and requested trace-level
attributes. A `Partition` maps each case to exactly one group. The package
supports:

- an existing categorical attribute or outcome;
- exact trace variants, optionally retaining only frequent variants;
- deterministic activity-profile clustering;
- a user-supplied assignment table.

Partition selection is part of the analytical question. ProVEx does not infer
that outcome groups, variants, and clusters have the same semantics.

### 2. Candidate generation

Candidates have a common long-table schema: group, template, activity
arguments, satisfied cases, total cases, support, and candidate family. The
implemented families are:

- `declare`: occurrence and ordering constraints such as Init, End, Existence,
  Absence, Response, Precedence, and chain relations;
- `structural`: directly-follows and repeated-activity evidence;
- `temporal`: short/long case duration, mean inter-event time, and
  directly-follows delay evidence;
- `attributes`: equality and high/low trace-attribute evidence.

Every retained candidate is completed across every group, including explicit
zero-support rows. This complete support matrix is essential for valid
group-versus-rest and strongest-competitor comparisons.

### 3. Ranking policies

For candidate `c` and target group `k`, let `s_k(c)` be within-group support and
`b_k(c)` the maximum support among competing groups. The default contrastive
policy computes:

```text
margin      = s_k(c) - b_k(c)
exclusivity = s_k(c) / (s_k(c) + b_k(c) + epsilon)
score       = s_k(c) * exclusivity * max(margin, 0)
```

This score is auditable on the support scale. ProVEx also offers:

- mutual information for target-versus-rest association;
- a Haldane-Anscombe-corrected odds ratio;
- TF-IDF;
- within-group frequency;
- mean-competitor contrastive ranking as a diagnostic alternative.

No scorer is assumed to dominate every dataset. The paper treats contrastive
and mutual-information policies as complementary.

### 4. Redundancy-aware top-k selection

Ranking is followed by a maximal-marginal-relevance-style selection stage. It
balances scorer relevance against Jaccard overlap between the trace-level
satisfaction sets of already selected constraints. This prevents a small
explanation budget from being filled by near-duplicate evidence.

### 5. Unified graph and artifacts

The output is a labelled bipartite multigraph with activity nodes and one
constraint node per selected group/constraint pair. The static swimlane view
places activity context in the upper band and one aligned explanation lane per
group below it. Exact direction, supports, scores, and rule arguments remain in
`ranked_explanations.csv`; the figure is a compact overview, not a replacement
for the table.

## Interpretation boundary

ProVEx describes observed group differences. It does not prove causality,
business importance, or human interpretability. Candidate vocabulary limits
what can be expressed, and soft partitions can yield sample-sensitive
selections. Report stability alongside clustered-group case studies.
