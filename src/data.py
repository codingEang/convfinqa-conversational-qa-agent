"""Dataset loading and profiling utilities."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ValidationError

from src.models import ConvFinQARecord

DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "convfinqa_dataset.json"


class DatasetLoadError(RuntimeError):
    """Raised when the cleaned ConvFinQA dataset cannot be loaded."""


class SplitRecord(BaseModel):
    """Record plus its dataset split."""

    split: str
    record: ConvFinQARecord


class ConvFinQADataset:
    """Typed wrapper around the cleaned ConvFinQA JSON file."""

    def __init__(self, records_by_split: dict[str, list[ConvFinQARecord]]) -> None:
        self.records_by_split = records_by_split
        self._records_by_id = {
            record.id: SplitRecord(split=split, record=record)
            for split, records in records_by_split.items()
            for record in records
        }

    @classmethod
    def load(cls, path: Path = DEFAULT_DATASET_PATH) -> ConvFinQADataset:
        """Load and validate the dataset from disk."""
        try:
            raw = json.loads(path.read_text())
        except OSError as exc:
            raise DatasetLoadError(f"Could not read dataset at {path}") from exc
        except json.JSONDecodeError as exc:
            raise DatasetLoadError(f"Dataset is not valid JSON: {path}") from exc

        if not isinstance(raw, dict):
            raise DatasetLoadError("Expected dataset root to be a split dictionary")

        records_by_split: dict[str, list[ConvFinQARecord]] = {}
        for split, rows in raw.items():
            if not isinstance(rows, list):
                raise DatasetLoadError(f"Expected split {split!r} to contain a list")
            try:
                records_by_split[split] = [ConvFinQARecord.model_validate(row) for row in rows]
            except ValidationError as exc:
                raise DatasetLoadError(f"Invalid record in split {split!r}") from exc

        return cls(records_by_split)

    def get(self, record_id: str) -> SplitRecord:
        """Return a record by id."""
        try:
            return self._records_by_id[record_id]
        except KeyError as exc:
            raise KeyError(f"Unknown record id: {record_id}") from exc

    def iter_split(self, split: str) -> list[ConvFinQARecord]:
        """Return all records for a split."""
        if split not in self.records_by_split:
            raise KeyError(f"Unknown split {split!r}; available: {sorted(self.records_by_split)}")
        return self.records_by_split[split]

    def profile(self) -> dict[str, object]:
        """Return lightweight dataset statistics for reporting."""
        all_records = [
            record for records in self.records_by_split.values() for record in records
        ]
        turn_counts = Counter(record.features.num_dialogue_turns for record in all_records)
        questions = sum(record.features.num_dialogue_turns for record in all_records)
        return {
            "splits": {
                split: len(records) for split, records in self.records_by_split.items()
            },
            "records": len(all_records),
            "questions": questions,
            "turn_counts": dict(sorted(turn_counts.items())),
            "type2_conversations": sum(
                record.features.has_type2_question for record in all_records
            ),
            "duplicate_column_records": sum(
                record.features.has_duplicate_columns for record in all_records
            ),
            "non_numeric_records": sum(
                record.features.has_non_numeric_values for record in all_records
            ),
        }
