"""GSM8K data loading, prompt formatting, and numeric answer parsing."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

from topoevo.config import dataset_dir
from topoevo.datasets.svamp_dataset import svamp_get_predict, svamp_numeric_match


DATA_DIR = dataset_dir("GSM8K")
VALID_SPLITS = {"train", "test", "train_socratic", "test_socratic"}


def load_gsm8k_rows(split: str = "train") -> List[Dict[str, Any]]:
    """Load GSM8K rows from the local grade-school-math repository."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported GSM8K split: {split}")
    path = DATA_DIR / f"{split}.jsonl"
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["source_split"] = split
            row["task"] = format_gsm8k_task(row)
            row["target"] = gsm8k_extract_gold_answer(row.get("answer", ""))
            rows.append(row)
    return rows


def format_gsm8k_task(row: Dict[str, Any]) -> str:
    """Build the model-facing GSM8K question text."""
    if row.get("task"):
        return str(row["task"]).strip()
    return str(row.get("question", "")).strip()


def gsm8k_extract_gold_answer(answer: Any) -> str:
    """Extract the final numeric gold answer from GSM8K rationale text."""
    text = str(answer or "")
    if "####" in text:
        text = text.split("####")[-1]
    return svamp_get_predict(text)


class GSM8KDataset:
    """Lightweight GSM8K dataset wrapper for TaskAdapter implementations."""

    def __init__(self, split: str = "train", rows: Sequence[Dict[str, Any]] | None = None) -> None:
        self._split = split
        self._rows = list(rows) if rows is not None else load_gsm8k_rows(split)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._rows[index]

    @property
    def rows(self) -> List[Dict[str, Any]]:
        return list(self._rows)

    @staticmethod
    def record_to_input(record: Dict[str, Any]) -> Dict[str, str]:
        return {"task": format_gsm8k_task(record)}

    @staticmethod
    def record_to_target_answer(record: Dict[str, Any]) -> str:
        return str(record.get("target", gsm8k_extract_gold_answer(record.get("answer", ""))))

    @staticmethod
    def postprocess_answer(answer: Any) -> str:
        return svamp_get_predict(answer)


__all__ = [
    "DATA_DIR",
    "VALID_SPLITS",
    "GSM8KDataset",
    "format_gsm8k_task",
    "gsm8k_extract_gold_answer",
    "load_gsm8k_rows",
    "svamp_numeric_match",
]
