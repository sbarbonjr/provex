"""Reusable partition objects for ProVEx group definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_PARTITION_COLUMNS = {"case_id", "group_id", "group_label"}


def _normalize_assignments(assignments: pd.DataFrame) -> pd.DataFrame:
    normalized = assignments.copy()
    missing = REQUIRED_PARTITION_COLUMNS - set(normalized.columns)
    if missing:
        raise ValueError(
            "Partition assignments must contain columns "
            f"{sorted(REQUIRED_PARTITION_COLUMNS)}. Missing: {sorted(missing)}"
        )

    normalized = normalized.sort_values(["group_id", "case_id"], kind="stable").reset_index(
        drop=True
    )
    if normalized["case_id"].duplicated().any():
        duplicates = sorted(normalized.loc[normalized["case_id"].duplicated(), "case_id"].tolist())
        raise ValueError(f"Each case_id must appear once in a partition. Duplicates: {duplicates}")

    return normalized


@dataclass(frozen=True)
class Partition:
    """First-class trace partition artifact."""

    assignments: pd.DataFrame
    strategy: str
    parameters: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "assignments", _normalize_assignments(self.assignments))

    @property
    def num_cases(self) -> int:
        return int(len(self.assignments))

    @property
    def num_groups(self) -> int:
        return int(self.assignments["group_id"].nunique())

    def group_sizes(self) -> pd.DataFrame:
        counts = (
            self.assignments.groupby(["group_id", "group_label"], dropna=False)
            .size()
            .reset_index(name="num_cases")
        )
        return counts.sort_values(["group_id", "group_label"], kind="stable").reset_index(
            drop=True
        )

    def labels_by_case(self) -> dict[Any, Any]:
        return dict(zip(self.assignments["case_id"], self.assignments["group_label"]))

    def to_frame(self) -> pd.DataFrame:
        return self.assignments.copy()

    def to_csv(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.assignments.to_csv(output_path, index=False)
        return output_path

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        strategy: str,
        parameters: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "Partition":
        assignments = pd.read_csv(path)
        return cls(
            assignments=assignments,
            strategy=strategy,
            parameters=parameters or {},
            metadata=metadata or {},
        )
