#!/usr/bin/env python3
"""Run the EAAI ProVEx E3/E1/E2/E5 protocol and the independent E4 comparison."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from provex.candidates import (
    candidates_to_rule_occurrences,
    filter_candidate_universe,
    mine_candidates,
)
from provex.data.logs import build_trace_table, load_xes_event_log
from provex.evaluation.benchmark import (
    BenchmarkContext,
    SCORERS,
    SCORE_COLUMNS,
    _build_run_for_scorer,
    _full_scored_for_scorer,
    _normalize_scored_reference,
    _reference_frame_for_scorer,
    _resample_partitioned_traces,
)
from provex.evaluation.metrics import (
    _build_trace_feature_matrix,
    compute_ground_truth_recovery,
    compute_selection_metrics,
    compute_trace_level_metrics,
    enrich_explanations_with_reference,
)
from provex.evaluation.statistics import (
    ResamplingProtocol,
    aggregate_repeated_metrics,
    paired_wilcoxon_comparisons,
)
from provex.partitioning import Partition
from provex.scoring.base import rank_scored_rules
from provex.scoring.contrastive import score_candidates_contrastively
from scripts.generate_synthetic_log import generate_synthetic_cases as generate_structural_cases
from scripts.generate_temporal_synthetic_log import generate_synthetic_cases as generate_temporal_cases
from scripts.run_benchmark import DATASET_SPECS


DEFAULT_OUTPUT = REPO_ROOT / "results" / "local" / "revision_experiments"
PROTOCOL_PATH = REPO_ROOT / "experiments" / "protocols" / "resampling.json"
BENCHMARK_DATASETS = ("synthetic_log", "temporal_synthetic_log", "bpi_2017", "road_fines", "sepsis_clustered")
SYNTHETIC_DATASETS = {"synthetic_log", "temporal_synthetic_log"}
REAL_DATASETS = {"bpi_2017", "road_fines", "sepsis_clustered"}
TEMPORAL_TEMPLATES = (
    "Long Case Duration",
    "Short Case Duration",
    "Long Mean Inter-Event Time",
    "Short Mean Inter-Event Time",
    "Long Directly-Follows Delay",
    "Short Directly-Follows Delay",
)
SUPPORT_GRID = (0.50, 0.60, 0.70)
TOP_K_GRID = (2, 3, 4)
METRIC_COLUMNS = (
    "m1_exclusivity",
    "m2_contrast_strength",
    "m3_macro_f1",
    "m3_balanced_accuracy",
    "m4_top_k_compactness",
    "m6_redundancy",
    "m10_precision_recovered_patterns",
    "m11_recall_recovered_patterns",
    "m12_mean_rank_planted_patterns",
    "candidate_count",
    "ranking_runtime_seconds",
    "candidate_mining_runtime_seconds",
)


def _set_thread_limits() -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/provex-matplotlib")


def _protocol() -> ResamplingProtocol:
    raw = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    return ResamplingProtocol(
        master_seed=int(raw["master_seed"]),
        synthetic_repetitions=int(raw["synthetic"]["repetitions"]),
        real_bootstrap_repetitions=int(raw["real_logs"]["repetitions"]),
        confidence_level=float(raw["inference"]["confidence_level"]),
    )


def _cases_to_traces(cases: list[dict[str, object]]) -> tuple[pd.DataFrame, Partition]:
    trace_rows: list[dict[str, object]] = []
    assignment_rows: list[dict[str, object]] = []
    labels = sorted({str(case["group_label"]) for case in cases})
    label_ids = {label: index for index, label in enumerate(labels)}
    for case in cases:
        events = list(case["events"])
        activities = tuple(str(event["activity"]) for event in events)
        timestamps = tuple(pd.Timestamp(event["timestamp"]) for event in events)
        duration = float((timestamps[-1] - timestamps[0]).total_seconds()) if len(timestamps) > 1 else 0.0
        gaps = [float((timestamps[i + 1] - timestamps[i]).total_seconds()) for i in range(len(timestamps) - 1)]
        label = str(case["group_label"])
        trace_rows.append(
            {
                "case_id": str(case["case_id"]),
                "activities": activities,
                "trace_length": len(activities),
                "event_timestamps": timestamps,
                "case_duration_seconds": duration,
                "mean_inter_event_seconds": float(np.mean(gaps)) if gaps else 0.0,
                "group_label": label,
            }
        )
        assignment_rows.append(
            {"case_id": str(case["case_id"]), "group_id": label_ids[label], "group_label": label}
        )
    return pd.DataFrame(trace_rows), Partition(
        assignments=pd.DataFrame(assignment_rows),
        strategy="planted-label",
        parameters={"generated": True},
    )


def _load_real_base(dataset: str) -> tuple[pd.DataFrame, Partition]:
    spec = DATASET_SPECS[dataset]
    if spec.source_path.suffix.lower() == ".csv":
        events = pd.read_csv(spec.source_path)
    else:
        events = load_xes_event_log(spec.source_path)
    traces = build_trace_table(events, trace_attribute_cols=list(spec.trace_attribute_cols) or None)
    if spec.partition_builder is None:
        raise ValueError(f"Missing partition builder for {dataset}")
    return traces, spec.partition_builder(traces)


def _replicate_data(dataset: str, seed: int, real_base: tuple[pd.DataFrame, Partition] | None) -> tuple[pd.DataFrame, Partition]:
    if dataset == "synthetic_log":
        return _cases_to_traces(generate_structural_cases(seed=seed))
    if dataset == "temporal_synthetic_log":
        return _cases_to_traces(generate_temporal_cases(seed=seed))
    if real_base is None:
        raise ValueError("Real bootstrap requires a loaded base log")
    return _resample_partitioned_traces(real_base[0], real_base[1], random_state=seed)


def _uniform_full_spec(dataset: str, inner_workers: int):
    base = DATASET_SPECS[dataset]
    families = tuple(dict.fromkeys((*base.candidate_families, "temporal")))
    kwargs = dict(base.declare_backend_kwargs or {})
    kwargs["n_jobs"] = inner_workers
    kwargs["silence_discovery_output"] = True
    return replace(
        base,
        candidate_families=families,
        temporal_templates=TEMPORAL_TEMPLATES,
        min_support=min(SUPPORT_GRID),
        candidate_cache_dir=None,
        declare_backend_kwargs=kwargs,
        stability_resamples=0,
    )


def _mine_replicate_candidates(dataset: str, traces: pd.DataFrame, partition: Partition, inner_workers: int) -> tuple[object, pd.DataFrame, float]:
    spec = _uniform_full_spec(dataset, inner_workers)
    start = time.perf_counter()
    candidates = mine_candidates(
        traces,
        partition,
        candidate_families=spec.candidate_families,
        templates=list(spec.templates) or None,
        structural_templates=list(spec.structural_templates) or None,
        temporal_templates=list(spec.temporal_templates) or None,
        attribute_templates=list(spec.attribute_templates) or None,
        attribute_columns=list(spec.attribute_columns) or None,
        min_support=spec.min_support,
        declare_backend=spec.candidate_backend,
        declare_kwargs=spec.declare_backend_kwargs,
        cache_dir=None,
    )
    return spec, candidates, time.perf_counter() - start


def _context(spec, traces: pd.DataFrame, partition: Partition, candidates: pd.DataFrame) -> BenchmarkContext:
    group_map = candidates[["group_id", "group_label"]].drop_duplicates().rename(columns={"group_id": "community_id"})
    return BenchmarkContext(
        spec=spec,
        rule_occurrences=candidates_to_rule_occurrences(candidates),
        reference_frame=_normalize_scored_reference(
            score_candidates_contrastively(candidates),
            group_label_map=group_map,
        ),
        traces=traces,
        partition=partition,
        candidates=candidates,
    )


def _metrics_for_configuration(
    *,
    dataset: str,
    spec,
    traces: pd.DataFrame,
    partition: Partition,
    candidates: pd.DataFrame,
    scorer: str,
    top_k: int,
    replicate_id: int,
    seed: int,
    sampling_kind: str,
    mining_runtime: float,
) -> dict[str, object]:
    configured_spec = replace(spec, name=dataset, top_k=top_k)
    context = _context(configured_spec, traces, partition, candidates)
    start = time.perf_counter()
    run = _build_run_for_scorer(context, scorer)
    reference = _reference_frame_for_scorer(context, scorer)
    full_scored = _full_scored_for_scorer(context, scorer)
    full_scored = rank_scored_rules(
        full_scored,
        SCORE_COLUMNS[scorer],
        top_k=len(full_scored),
    )
    enriched = enrich_explanations_with_reference(run.explanations, reference)
    row: dict[str, object] = {
        "dataset": dataset,
        "replicate_id": replicate_id,
        "seed": seed,
        "sampling_kind": sampling_kind,
        "configuration": scorer,
        "scorer": scorer,
        "top_k": top_k,
        "min_support": configured_spec.min_support,
        "candidate_count": len(
            candidates.drop_duplicates(["candidate_family", "template", "activities"])
        ),
        "candidate_mining_runtime_seconds": mining_runtime,
    }
    row.update(compute_selection_metrics(enriched, run.graph))
    row.update(compute_trace_level_metrics(enriched, traces, partition.to_frame()))
    row.update(compute_ground_truth_recovery(enriched, full_scored, configured_spec.ground_truth_path))
    row["ranking_runtime_seconds"] = time.perf_counter() - start
    return row


def _run_one_replicate(dataset: str, replicate_id: int, seed: int, real_base, inner_workers: int) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    traces, partition = _replicate_data(dataset, seed, real_base)
    spec, all_candidates, mining_runtime = _mine_replicate_candidates(dataset, traces, partition, inner_workers)
    sampling_kind = "independent_generation" if dataset in SYNTHETIC_DATASETS else "stratified_case_bootstrap"
    base_support = DATASET_SPECS[dataset].min_support
    base_candidates = filter_candidate_universe(all_candidates, base_support)

    e1_rows = [
        _metrics_for_configuration(
            dataset=dataset,
            spec=replace(spec, min_support=base_support),
            traces=traces,
            partition=partition,
            candidates=base_candidates,
            scorer=scorer,
            top_k=DATASET_SPECS[dataset].top_k,
            replicate_id=replicate_id,
            seed=seed,
            sampling_kind=sampling_kind,
            mining_runtime=mining_runtime,
        )
        for scorer in SCORERS
    ]

    e2_rows: list[dict[str, object]] = []
    for configuration, keep_temporal in (("structural_only", False), ("structural_plus_temporal", True)):
        candidates = base_candidates if keep_temporal else base_candidates[base_candidates["candidate_family"] != "temporal"].copy()
        row = _metrics_for_configuration(
            dataset=dataset,
            spec=replace(spec, min_support=base_support),
            traces=traces,
            partition=partition,
            candidates=candidates.reset_index(drop=True),
            scorer="contrastive",
            top_k=DATASET_SPECS[dataset].top_k,
            replicate_id=replicate_id,
            seed=seed,
            sampling_kind=sampling_kind,
            mining_runtime=mining_runtime,
        )
        row["configuration"] = configuration
        row["temporal_enabled"] = keep_temporal
        e2_rows.append(row)

    e5_rows: list[dict[str, object]] = []
    for support in SUPPORT_GRID:
        filtered = filter_candidate_universe(all_candidates, support)
        for top_k in TOP_K_GRID:
            row = _metrics_for_configuration(
                dataset=dataset,
                spec=replace(spec, min_support=support),
                traces=traces,
                partition=partition,
                candidates=filtered,
                scorer="contrastive",
                top_k=top_k,
                replicate_id=replicate_id,
                seed=seed,
                sampling_kind=sampling_kind,
                mining_runtime=mining_runtime,
            )
            row["configuration"] = f"support_{support:.2f}__top_{top_k}"
            e5_rows.append(row)
    return e1_rows, e2_rows, e5_rows


def _run_shard(dataset: str, shard_id: int, replicate_ids: list[int], seeds: list[int], output_root: str, inner_workers: int) -> str:
    _set_thread_limits()
    root = Path(output_root) / "shards" / dataset
    root.mkdir(parents=True, exist_ok=True)
    done = root / f"shard_{shard_id:02d}.done.json"
    if done.exists():
        return str(done)
    real_base = _load_real_base(dataset) if dataset in REAL_DATASETS else None
    replicate_root = Path(output_root) / "replicates" / dataset
    replicate_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for replicate_id, seed in zip(replicate_ids, seeds):
        replicate_done = replicate_root / f"replicate_{replicate_id:03d}.done.json"
        if replicate_done.exists():
            print(f"[{dataset} shard={shard_id}] replicate {replicate_id} already complete", flush=True)
            continue
        a, b, c = _run_one_replicate(dataset, replicate_id, seed, real_base, inner_workers)
        pd.DataFrame(a).to_csv(replicate_root / f"E1_replicate_{replicate_id:03d}.csv", index=False)
        pd.DataFrame(b).to_csv(replicate_root / f"E2_replicate_{replicate_id:03d}.csv", index=False)
        pd.DataFrame(c).to_csv(replicate_root / f"E5_replicate_{replicate_id:03d}.csv", index=False)
        replicate_done.write_text(
            json.dumps({"dataset": dataset, "replicate_id": replicate_id, "seed": seed}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[{dataset} shard={shard_id}] replicate {replicate_id} complete", flush=True)
    done.write_text(json.dumps({"dataset": dataset, "shard": shard_id, "replicates": replicate_ids, "elapsed_seconds": time.time() - started}, indent=2) + "\n", encoding="utf-8")
    return str(done)


def _seed_registry(protocol: ResamplingProtocol) -> pd.DataFrame:
    rows = []
    for dataset in BENCHMARK_DATASETS:
        repetitions = protocol.synthetic_repetitions if dataset in SYNTHETIC_DATASETS else protocol.real_bootstrap_repetitions
        kind = "synthetic_generation" if dataset in SYNTHETIC_DATASETS else "bootstrap"
        for replicate_id, seed in enumerate(protocol.seeds(dataset, kind, repetitions)):
            rows.append({"dataset": dataset, "replicate_id": replicate_id, "seed": seed, "sampling_kind": kind})
    return pd.DataFrame(rows)


def _combine_and_analyse(output_root: Path, registry: pd.DataFrame) -> None:
    for experiment in ("E1", "E2", "E5"):
        files = sorted((output_root / "replicates").glob(f"*/{experiment}_replicate_*.csv"))
        if not files:
            raise RuntimeError(f"No {experiment} shard outputs found")
        raw = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
        raw = raw.sort_values(["dataset", "replicate_id", "configuration"], kind="stable")
        experiment_root = output_root / experiment
        experiment_root.mkdir(parents=True, exist_ok=True)
        raw.to_csv(experiment_root / "repeated_metrics.csv", index=False)
        metrics = [column for column in METRIC_COLUMNS if column in raw.columns]
        aggregate_repeated_metrics(raw, metric_columns=metrics).to_csv(experiment_root / "aggregate_metrics.csv", index=False)
        reference = "contrastive" if experiment == "E1" else ("structural_plus_temporal" if experiment == "E2" else "support_0.60__top_3")
        paired_wilcoxon_comparisons(raw, metric_columns=metrics, reference=reference).to_csv(experiment_root / "paired_tests.csv", index=False)
    registry.to_csv(output_root / "E3_seed_registry.csv", index=False)


def _selection_rows(dataset: str, replicate_id: int, seed: int, real_base, inner_workers: int) -> list[dict[str, object]]:
    traces, partition = _replicate_data(dataset, seed, real_base)
    spec, all_candidates, _ = _mine_replicate_candidates(dataset, traces, partition, inner_workers)
    base_support = DATASET_SPECS[dataset].min_support
    base_candidates = filter_candidate_universe(all_candidates, base_support)
    rows: list[dict[str, object]] = []
    context = _context(replace(spec, name=dataset, min_support=base_support), traces, partition, base_candidates)
    for scorer in SCORERS:
        selected = _build_run_for_scorer(context, scorer).explanations
        for group_id, group in selected.groupby("community_id", sort=True):
            rows.append(
                {
                    "experiment": "E1",
                    "dataset": dataset,
                    "replicate_id": replicate_id,
                    "seed": seed,
                    "configuration": scorer,
                    "group_id": int(group_id),
                    "selected_rules": json.dumps(sorted(group["rule"].astype(str).tolist())),
                }
            )
    for configuration, candidates in (
        ("structural_only", base_candidates[base_candidates["candidate_family"] != "temporal"].copy()),
        ("structural_plus_temporal", base_candidates),
    ):
        ablation_context = _context(
            replace(spec, name=dataset, min_support=base_support),
            traces,
            partition,
            candidates.reset_index(drop=True),
        )
        selected = _build_run_for_scorer(ablation_context, "contrastive").explanations
        for group_id, group in selected.groupby("community_id", sort=True):
            rows.append(
                {
                    "experiment": "E2",
                    "dataset": dataset,
                    "replicate_id": replicate_id,
                    "seed": seed,
                    "configuration": configuration,
                    "group_id": int(group_id),
                    "selected_rules": json.dumps(sorted(group["rule"].astype(str).tolist())),
                }
            )
    return rows


def _run_selection_shard(dataset: str, shard_id: int, replicate_ids: list[int], seeds: list[int], output_root: str, inner_workers: int) -> str:
    _set_thread_limits()
    root = Path(output_root) / "stability_replicates" / dataset
    root.mkdir(parents=True, exist_ok=True)
    real_base = _load_real_base(dataset) if dataset in REAL_DATASETS else None
    for replicate_id, seed in zip(replicate_ids, seeds):
        output = root / f"replicate_{replicate_id:03d}.csv"
        done = root / f"replicate_{replicate_id:03d}.done.json"
        if done.exists():
            continue
        pd.DataFrame(_selection_rows(dataset, replicate_id, seed, real_base, inner_workers)).to_csv(output, index=False)
        done.write_text(json.dumps({"dataset": dataset, "replicate_id": replicate_id, "seed": seed}, indent=2) + "\n", encoding="utf-8")
        print(f"[stability {dataset} shard={shard_id}] replicate {replicate_id} complete", flush=True)
    shard_done = root / f"shard_{shard_id:02d}.done.json"
    shard_done.write_text(json.dumps({"dataset": dataset, "shard": shard_id, "replicates": replicate_ids}, indent=2) + "\n", encoding="utf-8")
    return str(shard_done)


def _aggregate_stability(output_root: Path) -> None:
    files = sorted((output_root / "stability_replicates").glob("*/replicate_*.csv"))
    selections = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    selections.to_csv(output_root / "E3_selection_sets.csv", index=False)
    rows: list[dict[str, object]] = []
    for keys, group in selections.groupby(["experiment", "dataset", "configuration", "group_id"], sort=True):
        sets = [set(json.loads(value)) for value in group.sort_values("replicate_id")["selected_rules"]]
        scores = []
        for left, right in combinations(sets, 2):
            union = left | right
            scores.append(len(left & right) / len(union) if union else 1.0)
        rows.append(
            {
                "experiment": keys[0],
                "dataset": keys[1],
                "configuration": keys[2],
                "group_id": keys[3],
                "n_replicates": len(sets),
                "n_pairs": len(scores),
                "mean_pairwise_top_k_jaccard": float(np.mean(scores)) if scores else float("nan"),
                "std_pairwise_top_k_jaccard": float(np.std(scores, ddof=1)) if len(scores) > 1 else float("nan"),
                "median_pairwise_top_k_jaccard": float(np.median(scores)) if scores else float("nan"),
                "ci_low": float(np.quantile(scores, 0.025)) if scores else float("nan"),
                "ci_high": float(np.quantile(scores, 0.975)) if scores else float("nan"),
            }
        )
    detail = pd.DataFrame(rows)
    e3_root = output_root / "E3"
    e3_root.mkdir(parents=True, exist_ok=True)
    detail.to_csv(e3_root / "top_k_jaccard_by_group.csv", index=False)
    summary = (
        detail.groupby(["experiment", "dataset", "configuration"], as_index=False)
        .agg(
            num_groups=("group_id", "nunique"),
            mean_top_k_jaccard=("mean_pairwise_top_k_jaccard", "mean"),
            min_group_top_k_jaccard=("mean_pairwise_top_k_jaccard", "min"),
            max_group_top_k_jaccard=("mean_pairwise_top_k_jaccard", "max"),
        )
    )
    summary.to_csv(e3_root / "top_k_jaccard_summary.csv", index=False)


def run_stability(output_root: Path, outer_workers: int, inner_workers: int, datasets: tuple[str, ...]) -> None:
    registry = _seed_registry(_protocol())
    for dataset in datasets:
        selected = registry[registry["dataset"] == dataset].reset_index(drop=True)
        shards = [[] for _ in range(min(outer_workers, len(selected)))]
        for index, row in selected.iterrows():
            shards[index % len(shards)].append((int(row["replicate_id"]), int(row["seed"])))
        print(f"[START stability] {dataset}: {len(selected)} replicates across {len(shards)} workers", flush=True)
        with ProcessPoolExecutor(max_workers=len(shards)) as executor:
            futures = [
                executor.submit(
                    _run_selection_shard,
                    dataset,
                    shard_id,
                    [item[0] for item in shard],
                    [item[1] for item in shard],
                    str(output_root),
                    inner_workers,
                )
                for shard_id, shard in enumerate(shards)
            ]
            for future in as_completed(futures):
                print(f"[OK] {future.result()}", flush=True)
    _aggregate_stability(output_root)


def run_e3_e1_e2_e5(output_root: Path, outer_workers: int, inner_workers: int, datasets: tuple[str, ...]) -> None:
    protocol = _protocol()
    registry = _seed_registry(protocol)
    output_root.mkdir(parents=True, exist_ok=True)
    registry.to_csv(output_root / "E3_seed_registry.csv", index=False)
    metadata = {
        "protocol": json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")),
        "datasets": list(datasets),
        "outer_workers": outer_workers,
        "inner_workers": inner_workers,
        "support_grid": SUPPORT_GRID,
        "top_k_grid": TOP_K_GRID,
    }
    (output_root / "run_configuration.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    for dataset in datasets:
        selected = registry[registry["dataset"] == dataset].reset_index(drop=True)
        shards = [[] for _ in range(min(outer_workers, len(selected)))]
        for index, row in selected.iterrows():
            shards[index % len(shards)].append((int(row["replicate_id"]), int(row["seed"])))
        print(f"[START] {dataset}: {len(selected)} replicates across {len(shards)} workers", flush=True)
        with ProcessPoolExecutor(max_workers=len(shards)) as executor:
            futures = [
                executor.submit(
                    _run_shard,
                    dataset,
                    shard_id,
                    [item[0] for item in shard],
                    [item[1] for item in shard],
                    str(output_root),
                    inner_workers,
                )
                for shard_id, shard in enumerate(shards)
            ]
            for future in as_completed(futures):
                print(f"[OK] {future.result()}", flush=True)
    _combine_and_analyse(output_root, registry[registry["dataset"].isin(datasets)])


def run_e4(output_root: Path, permutations: int = 1000) -> None:
    """Run a DRVA-style pairwise permutation comparison on the common Sepsis clustering."""

    protocol = _protocol()
    traces, partition = _load_real_base("sepsis_clustered")
    spec, candidates, _ = _mine_replicate_candidates("sepsis_clustered", traces, partition, inner_workers=3)
    candidates = filter_candidate_universe(
        candidates,
        DATASET_SPECS["sepsis_clustered"].min_support,
    )
    context = _context(replace(spec, min_support=DATASET_SPECS["sepsis_clustered"].min_support), traces, partition, candidates)
    provex_run = _build_run_for_scorer(context, "contrastive")
    provex_sets = provex_run.explanations.groupby("community_id")["rule"].apply(set).to_dict()

    unique_rules = pd.DataFrame({"rule": sorted(context.reference_frame["rule"].unique())})
    X, labels = _build_trace_feature_matrix(traces, partition.to_frame(), unique_rules)
    group_ids = partition.to_frame().set_index("case_id").loc[traces["case_id"], "group_id"].to_numpy()
    rng = np.random.default_rng(protocol.seeds("sepsis_clustered", "cecconi_permutation", 1)[0])
    rows: list[dict[str, object]] = []
    summary: list[dict[str, object]] = []
    values = X.to_numpy(float)
    for group_id in sorted(np.unique(group_ids)):
        mask = group_ids == group_id
        observed_left = values[mask].mean(axis=0)
        observed_right = values[~mask].mean(axis=0)
        observed_diff = np.abs(observed_left - observed_right)
        eligible = (observed_diff >= 0.01) & (np.maximum(observed_left, observed_right) >= 0.0)
        exceedances = np.ones(values.shape[1], dtype=int)
        for _ in range(permutations):
            shuffled = rng.permutation(mask)
            permuted_diff = np.abs(values[shuffled].mean(axis=0) - values[~shuffled].mean(axis=0))
            exceedances += permuted_diff >= observed_diff
        p_values = np.minimum(1.0, exceedances / permutations)
        significant = eligible & (p_values <= 0.01)
        group_label = partition.to_frame().loc[partition.to_frame()["group_id"] == group_id, "group_label"].iloc[0]
        significant_rules = set(unique_rules.loc[significant, "rule"])
        provex_rules = provex_sets.get(int(group_id), set())
        for index in np.flatnonzero(significant):
            rows.append(
                {
                    "group_id": int(group_id),
                    "group_label": group_label,
                    "rule": unique_rules.iloc[index]["rule"],
                    "measure_group": observed_left[index],
                    "measure_rest": observed_right[index],
                    "absolute_difference": observed_diff[index],
                    "p_value": p_values[index],
                    "in_provex_top_m": unique_rules.iloc[index]["rule"] in provex_rules,
                }
            )
        summary.append(
            {
                "group_id": int(group_id),
                "group_label": group_label,
                "provex_output_size": len(provex_rules),
                "significance_filtered_size": len(significant_rules),
                "overlap_size": len(provex_rules & significant_rules),
                "provex_unique_size": len(provex_rules - significant_rules),
                "significance_unique_size": len(significant_rules - provex_rules),
                "jaccard": len(provex_rules & significant_rules) / len(provex_rules | significant_rules) if provex_rules | significant_rules else 1.0,
            }
        )
    e4_root = output_root / "E4"
    e4_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values(["group_id", "absolute_difference"], ascending=[True, False]).to_csv(e4_root / "significance_filtered_constraints.csv", index=False)
    pd.DataFrame(summary).to_csv(e4_root / "comparison_summary.csv", index=False)
    (e4_root / "method.json").write_text(json.dumps({
        "design": "DRVA-style one-group-versus-rest adaptation on the fixed k=3 Sepsis partition",
        "measure": "trace-level constraint satisfaction proportion",
        "permutations": permutations,
        "alpha": 0.01,
        "minimum_difference": 0.01,
        "minimum_measure": 0.0,
        "ranking": "none imposed on significance-filtered set",
        "limitations": ["Common ProVEx DECLARE vocabulary used", "No DECLARE hierarchy simplification", "One-versus-rest adaptation of the original pairwise procedure"],
        "primary_method": "Cecconi, Augusto, and Di Ciccio (2021), DOI 10.1007/978-3-030-85440-9_5",
    }, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--outer-workers", type=int, default=6)
    parser.add_argument("--inner-workers", type=int, default=3)
    parser.add_argument("--dataset", action="append", choices=BENCHMARK_DATASETS)
    parser.add_argument("--stage", choices=("all", "main", "stability", "e4"), default="all")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _set_thread_limits()
    physical = os.cpu_count() or 1
    if args.outer_workers * args.inner_workers > physical:
        raise ValueError("outer_workers * inner_workers exceeds available logical CPUs")
    datasets = tuple(args.dataset or BENCHMARK_DATASETS)
    if args.stage in {"all", "main"}:
        run_e3_e1_e2_e5(args.output_root, args.outer_workers, args.inner_workers, datasets)
    if args.stage in {"all", "stability"}:
        run_stability(args.output_root, args.outer_workers, args.inner_workers, datasets)
    if args.stage in {"all", "e4"}:
        run_e4(args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
