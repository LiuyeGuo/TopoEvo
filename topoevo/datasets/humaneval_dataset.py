"""HumanEval data loading and code-extraction helpers."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

from topoevo.config import dataset_dir


DATA_PATH = dataset_dir("HumanEval") / "humaneval-py.jsonl"


def load_humaneval_rows(path: str | Path = DATA_PATH) -> List[Dict[str, Any]]:
    """Load HumanEval rows from the local JSONL file."""
    file_path = Path(path)
    rows: List[Dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["task"] = format_humaneval_task(row)
            rows.append(row)
    return rows


def split_humaneval_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    seed: int,
    train_size: int = 50,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Shuffle HumanEval rows with a fixed seed, then split into train/test."""
    items = list(rows)
    if train_size < 0 or train_size > len(items):
        raise ValueError(f"Invalid train_size={train_size} for dataset size {len(items)}")
    rng = random.Random(seed)
    rng.shuffle(items)
    train_rows = items[:train_size]
    test_rows = items[train_size:]
    return train_rows, test_rows


def format_humaneval_task(row: Dict[str, Any]) -> str:
    """Build the model-facing HumanEval prompt text."""
    return str(row.get("prompt", "")).rstrip() + "\n"


def humaneval_extract_code(answer: Any) -> str:
    """Extract Python code from a model answer."""
    if isinstance(answer, list):
        answer = answer[0] if answer else ""
    text = str(answer or "").strip()
    match = re.search(r"```python\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\s*(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


class HumanEvalDataset:
    """Lightweight HumanEval dataset wrapper."""

    def __init__(self, rows: Sequence[Dict[str, Any]] | None = None, path: str | Path = DATA_PATH) -> None:
        self._rows = list(rows) if rows is not None else load_humaneval_rows(path)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._rows[index]

    @property
    def rows(self) -> List[Dict[str, Any]]:
        return list(self._rows)

    @staticmethod
    def record_to_input(record: Dict[str, Any]) -> Dict[str, str]:
        return {"task": format_humaneval_task(record)}

    @staticmethod
    def record_to_target(record: Dict[str, Any]) -> Dict[str, str]:
        return {
            "name": str(record.get("name", "")),
            "entry_point": str(record.get("entry_point", "")),
            "test": str(record.get("test", "")),
        }

    @staticmethod
    def postprocess_answer(answer: Any) -> str:
        return humaneval_extract_code(answer)
