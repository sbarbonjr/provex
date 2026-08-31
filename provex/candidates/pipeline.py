"""Composable candidate-generation pipeline with optional caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from provex.candidates.base import ensure_candidate_frame
from provex.candidates.attributes.miner import mine_attribute_candidates
from provex.candidates.declare.miner import mine_declare_candidates
from provex.candidates.structural.miner import mine_structural_candidates
from provex.candidates.support import complete_candidate_supports, has_complete_support_matrix
from provex.candidates.temporal.miner import mine_temporal_candidates
from provex.partitioning import Partition


def _frame_fingerprint(frame: pd.DataFrame, *, columns: list[str]) -> str:
    normalized = frame[columns].copy()
    for column in normalized.columns:
        normalized[column] = normalized[column].apply(
            lambda value: list(value) if isinstance(value, tuple) else value
        )
    payload = normalized.to_json(orient="records")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_candidate_cache_key(
    traces: pd.DataFrame,
    partition: Partition,
    *,
    activities_col: str,
    case_id_col: str,
    candidate_families: tuple[str, ...],
    templates: tuple[str, ...] | None,
    structural_templates: tuple[str, ...] | None,
    temporal_templates: tuple[str, ...] | None,
    attribute_templates: tuple[str, ...] | None,
    attribute_columns: tuple[str, ...] | None,
    min_support: float,
    declare_backend: str,
    declare_kwargs: dict[str, object] | None,
) -> str:
    payload = {
        "candidate_cache_schema": 3,
        "trace_fingerprint": _frame_fingerprint(traces, columns=[case_id_col, activities_col]),
        "partition_fingerprint": _frame_fingerprint(
            partition.to_frame(),
            columns=["case_id", "group_id", "group_label"],
        ),
        "candidate_families": list(candidate_families),
        "templates": list(templates) if templates is not None else None,
        "structural_templates": list(structural_templates) if structural_templates is not None else None,
        "temporal_templates": list(temporal_templates) if temporal_templates is not None else None,
        "attribute_templates": list(attribute_templates) if attribute_templates is not None else None,
        "attribute_columns": list(attribute_columns) if attribute_columns is not None else None,
        "min_support": min_support,
        "declare_backend": declare_backend,
        "declare_kwargs": declare_kwargs or {},
        "partition_strategy": partition.strategy,
        "partition_parameters": partition.parameters,
    }
    serialized = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def mine_candidates(
    traces: pd.DataFrame,
    partition: Partition,
    *,
    activities_col: str = "activities",
    case_id_col: str = "case_id",
    candidate_families: tuple[str, ...] | list[str] = ("declare",),
    templates: list[str] | tuple[str, ...] | None = None,
    structural_templates: list[str] | tuple[str, ...] | None = None,
    temporal_templates: list[str] | tuple[str, ...] | None = None,
    attribute_templates: list[str] | tuple[str, ...] | None = None,
    attribute_columns: list[str] | tuple[str, ...] | None = None,
    min_support: float = 0.5,
    declare_backend: str = "internal",
    declare_kwargs: dict[str, object] | None = None,
    cache_dir: str | Path | None = None,
    cache_key: str | None = None,
) -> pd.DataFrame:
    """Mine candidate families and optionally cache the result to disk."""

    selected_families = tuple(candidate_families)
    invalid_families = sorted(set(selected_families) - {"declare", "structural", "temporal", "attributes"})
    if invalid_families:
        raise ValueError(
            f"Unsupported candidate families: {invalid_families}. "
            "Supported families: ['attributes', 'declare', 'structural', 'temporal']"
        )

    if cache_dir is not None:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        effective_cache_key = cache_key or build_candidate_cache_key(
            traces,
            partition,
            activities_col=activities_col,
            case_id_col=case_id_col,
            candidate_families=selected_families,
            templates=tuple(templates) if templates is not None else None,
            structural_templates=tuple(structural_templates) if structural_templates is not None else None,
            temporal_templates=tuple(temporal_templates) if temporal_templates is not None else None,
            attribute_templates=tuple(attribute_templates) if attribute_templates is not None else None,
            attribute_columns=tuple(attribute_columns) if attribute_columns is not None else None,
            min_support=min_support,
            declare_backend=declare_backend,
            declare_kwargs=declare_kwargs,
        )
        cache_path = cache_root / f"{effective_cache_key}.csv"
        if cache_path.exists():
            cached = ensure_candidate_frame(cache_path)
            if (
                not has_complete_support_matrix(cached)
                or "eligible_for_group" not in cached.columns
            ):
                cached = complete_candidate_supports(
                    cached,
                    traces,
                    partition,
                    activities_col=activities_col,
                    case_id_col=case_id_col,
                    eligibility_threshold=min_support,
                )
                cached.to_csv(cache_path, index=False)
            return cached
    else:
        cache_path = None

    frames: list[pd.DataFrame] = []
    if "declare" in selected_families:
        frames.append(
            mine_declare_candidates(
                traces,
                partition,
                activities_col=activities_col,
                case_id_col=case_id_col,
                templates=templates,
                min_support=min_support,
                backend=declare_backend,
                **(declare_kwargs or {}),
            )
        )
    if "structural" in selected_families:
        frames.append(
            mine_structural_candidates(
                traces,
                partition,
                activities_col=activities_col,
                case_id_col=case_id_col,
                templates=structural_templates,
                min_support=min_support,
            )
        )
    if "temporal" in selected_families:
        frames.append(
            mine_temporal_candidates(
                traces,
                partition,
                activities_col=activities_col,
                case_id_col=case_id_col,
                templates=temporal_templates,
                min_support=min_support,
            )
        )
    if "attributes" in selected_families:
        frames.append(
            mine_attribute_candidates(
                traces,
                partition,
                case_id_col=case_id_col,
                attribute_columns=attribute_columns,
                templates=attribute_templates,
                min_support=min_support,
            )
        )

    candidates = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not candidates.empty:
        candidates = candidates.sort_values(
            ["group_id", "template", "support", "activity_signature" if "activity_signature" in candidates.columns else "activities"],
            ascending=[True, True, False, True],
            kind="stable",
        ).reset_index(drop=True)

    if cache_path is not None:
        candidates.to_csv(cache_path, index=False)

    return candidates
