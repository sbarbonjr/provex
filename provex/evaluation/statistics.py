"""Reproducible aggregation and paired inference for repeated experiments."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class ResamplingProtocol:
    """Shared seed and inference settings for scorer and ablation experiments."""

    master_seed: int = 20260821
    synthetic_repetitions: int = 30
    real_bootstrap_repetitions: int = 200
    confidence_level: float = 0.95
    zero_method: str = "pratt"
    correction: str = "holm"

    def seeds(self, dataset: str, resampling_kind: str, repetitions: int) -> tuple[int, ...]:
        """Derive stable dataset-specific seeds independent of execution order."""

        namespace = f"{self.master_seed}:{dataset}:{resampling_kind}".encode("utf-8")
        namespace_seed = int.from_bytes(hashlib.sha256(namespace).digest()[:8], "big")
        sequence = np.random.SeedSequence([self.master_seed, namespace_seed])
        return tuple(
            int(child.generate_state(1, dtype=np.uint32)[0])
            for child in sequence.spawn(repetitions)
        )


def aggregate_repeated_metrics(
    repeated: pd.DataFrame,
    *,
    metric_columns: Iterable[str],
    group_columns: tuple[str, ...] = ("dataset", "configuration"),
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """Aggregate independent realizations or bootstraps with percentile intervals."""

    alpha = 1.0 - confidence_level
    rows: list[dict[str, object]] = []
    for keys, group in repeated.groupby(list(group_columns), sort=True, dropna=False):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(group_columns, key_values))
        for metric in metric_columns:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(float)
            if not len(values):
                continue
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "n": int(len(values)),
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                    "median": float(np.median(values)),
                    "q1": float(np.quantile(values, 0.25)),
                    "q3": float(np.quantile(values, 0.75)),
                    "ci_low": float(np.quantile(values, alpha / 2.0)),
                    "ci_high": float(np.quantile(values, 1.0 - alpha / 2.0)),
                    "confidence_level": confidence_level,
                }
            )
    return pd.DataFrame(rows)


def _rank_biserial_from_differences(differences: np.ndarray) -> float:
    nonzero = differences[differences != 0.0]
    if not len(nonzero):
        return 0.0
    absolute = np.abs(nonzero)
    ranks = pd.Series(absolute).rank(method="average").to_numpy(float)
    positive = float(ranks[nonzero > 0.0].sum())
    negative = float(ranks[nonzero < 0.0].sum())
    denominator = positive + negative
    return (positive - negative) / denominator if denominator else 0.0


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    """Return Holm family-wise-error-adjusted p-values in original order."""

    values = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(len(values), np.nan, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(values))
    if not len(finite_indices):
        return adjusted.tolist()

    ordered = finite_indices[np.argsort(values[finite_indices])]
    running_max = 0.0
    total = len(ordered)
    for rank, index in enumerate(ordered):
        candidate = min(1.0, float(values[index]) * (total - rank))
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted.tolist()


def paired_wilcoxon_comparisons(
    repeated: pd.DataFrame,
    *,
    metric_columns: Iterable[str],
    reference: str = "contrastive",
    dataset_column: str = "dataset",
    configuration_column: str = "configuration",
    replicate_column: str = "replicate_id",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compare each configuration with a reference using paired replicate IDs."""

    rows: list[dict[str, object]] = []
    for dataset, dataset_frame in repeated.groupby(dataset_column, sort=True):
        configurations = sorted(set(dataset_frame[configuration_column]) - {reference})
        for metric in metric_columns:
            for configuration in configurations:
                subset = dataset_frame[
                    dataset_frame[configuration_column].isin([reference, configuration])
                ]
                paired = subset.pivot_table(
                    index=replicate_column,
                    columns=configuration_column,
                    values=metric,
                    aggfunc="first",
                )
                if reference not in paired.columns or configuration not in paired.columns:
                    continue
                paired = paired.dropna(subset=[reference, configuration])
                if paired.empty:
                    continue
                differences = (
                    paired[reference].to_numpy(float)
                    - paired[configuration].to_numpy(float)
                )
                if np.all(differences == 0.0):
                    statistic, p_value = 0.0, 1.0
                else:
                    result = wilcoxon(
                        paired[reference],
                        paired[configuration],
                        zero_method="pratt",
                        alternative="two-sided",
                    )
                    statistic, p_value = float(result.statistic), float(result.pvalue)
                rows.append(
                    {
                        "dataset": dataset,
                        "metric": metric,
                        "reference": reference,
                        "comparison": configuration,
                        "n_pairs": int(len(paired)),
                        "mean_difference": float(np.mean(differences)),
                        "median_difference": float(np.median(differences)),
                        "rank_biserial": _rank_biserial_from_differences(differences),
                        "wilcoxon_statistic": statistic,
                        "p_value": p_value,
                    }
                )

    comparisons = pd.DataFrame(rows)
    if comparisons.empty:
        return comparisons
    comparisons["p_value_adjusted"] = holm_adjust(comparisons["p_value"])
    comparisons["alpha"] = alpha
    comparisons["reject_adjusted"] = comparisons["p_value_adjusted"] < alpha
    return comparisons
