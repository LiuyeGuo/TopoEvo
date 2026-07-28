"""AQuA-RAT data loading and answer extraction utilities."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Sequence

from topoevo.config import dataset_dir


DATA_DIR = dataset_dir("AQuA")
VALID_SPLITS = {"train", "dev", "test"}


def load_aqua_rows(split: str = "train") -> List[Dict[str, Any]]:
    """Read an AQuA-RAT JSONL file."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported AQuA split: {split}")
    path = DATA_DIR / f"{split}.json"
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def format_aqua_task(row: Dict[str, Any]) -> str:
    """Format one AQuA record as task text."""
    question = str(row["question"]).strip()
    options = row.get("options", []) or []
    return question + " Choices:" + "".join(f" {option}" for option in options)


def aqua_data_process(dataset: Iterable[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Normalize fields for compatibility with the existing pipeline."""
    list_data_dict: List[Dict[str, str]] = []
    for data in dataset:
        list_data_dict.append(
            {
                "task": format_aqua_task(data),
                "step": str(data["rationale"]),
                "answer": str(data["correct"]).strip().upper()[:1],
            }
        )
    return list_data_dict


def filter_train_rows_against_questions(
    train_rows: Sequence[Dict[str, Any]],
    blocked_questions: Sequence[str],
) -> List[Dict[str, Any]]:
    """Filter training samples by their original question text."""
    blocked = {str(question) for question in blocked_questions}
    return [row for row in train_rows if str(row.get("question", "")) not in blocked]


def aqua_get_predict(pred_str: Any) -> str:
    """Extract a final A-E option from free-form text."""
    if isinstance(pred_str, list):
        pred_str = pred_str[0] if pred_str else ""
    pred = str(pred_str or "")
    for marker in ("The answer is ", "the answer is ", "Answer is ", "answer is "):
        if marker in pred:
            tail = pred.split(marker)[-1].strip()
            matches = re.findall(r"[A-E]", tail.upper())
            if matches:
                return matches[0]
    matches = re.findall(r"[A-E]", pred.upper())
    return matches[-1] if matches else ""


class AQuADataset:
    """Lightweight AQuA dataset wrapper."""

    def __init__(self, split: str = "train", rows: Sequence[Dict[str, Any]] | None = None) -> None:
        self._split = split
        self._rows = list(rows) if rows is not None else load_aqua_rows(split)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._rows[index]

    @property
    def rows(self) -> List[Dict[str, Any]]:
        return list(self._rows)

    @staticmethod
    def record_to_input(record: Dict[str, Any]) -> Dict[str, str]:
        return {"task": format_aqua_task(record)}

    @staticmethod
    def record_to_target_answer(record: Dict[str, Any]) -> str:
        return str(record["correct"]).strip().upper()[:1]

    @staticmethod
    def postprocess_answer(answer: Any) -> str:
        return aqua_get_predict(answer)
