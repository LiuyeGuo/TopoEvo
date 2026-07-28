"""MAWPS arithmetic/algebraic word-problem loading and deterministic splitting."""
from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Sequence, Tuple

from topoevo.config import dataset_dir
from topoevo.datasets.svamp_dataset import svamp_get_predict, svamp_numeric_match


DATA_DIR = dataset_dir("MAWPS")
VALID_DATASETS = {"MultiArith", "SingleOp", "AddSub"}


def load_mawps_rows(dataset: str = "MultiArith") -> List[Dict[str, Any]]:
    """Load one MAWPS-style subset from the Algebraic-Word-Problem-Solver repo."""
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unsupported MAWPS dataset: {dataset}")
    path = DATA_DIR / f"{dataset}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    for row in raw:
        item = dict(row)
        item["dataset"] = dataset
        item["task"] = format_mawps_task(item)
        item["target"] = mawps_extract_gold_answer(item)
        rows.append(item)
    return rows


def split_mawps_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
    train_size: int = 10,
    test_size: int = 100,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically shuffle once, then take first train_size and next test_size rows."""
    total_needed = max(0, train_size) + max(0, test_size)
    if total_needed > len(rows):
        raise ValueError(
            f"Requested train_size+test_size={total_needed}, but dataset has only {len(rows)} rows."
        )
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    shuffled = [dict(rows[idx]) for idx in order]
    train_rows = shuffled[:train_size]
    test_rows = shuffled[train_size : train_size + test_size]
    for row in train_rows:
        row["source_split"] = "train"
    for row in test_rows:
        row["source_split"] = "test"
    return train_rows, test_rows


def format_mawps_task(row: Dict[str, Any]) -> str:
    """Build the model-facing MAWPS task text."""
    if row.get("task"):
        return str(row["task"]).strip()
    return str(row.get("sQuestion", "")).strip()


def mawps_extract_gold_answer(row: Dict[str, Any]) -> str:
    """Extract the first numeric solution from MAWPS row structure."""
    solutions = row.get("lSolutions", []) or []
    if solutions:
        return svamp_get_predict(str(solutions[0]))
    equations = row.get("lEquations", []) or []
    if equations:
        return svamp_get_predict(str(equations[0]))
    return ""


class MAWPSDataset:
    """Lightweight deterministic MAWPS dataset wrapper."""

    def __init__(
        self,
        dataset: str = "MultiArith",
        split: str = "train",
        *,
        rows: Sequence[Dict[str, Any]] | None = None,
        split_seed: int = 42,
        train_size: int = 10,
        test_size: int = 100,
    ) -> None:
        self._dataset = dataset
        self._split = split
        if rows is not None:
            self._rows = list(rows)
            return
        all_rows = load_mawps_rows(dataset)
        train_rows, test_rows = split_mawps_rows(
            all_rows,
            seed=split_seed,
            train_size=train_size,
            test_size=test_size,
        )
        if split == "train":
            self._rows = train_rows
        elif split == "test":
            self._rows = test_rows
        elif split == "all":
            self._rows = all_rows
        else:
            raise ValueError(f"Unsupported MAWPS split: {split}")

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._rows[index]

    @property
    def rows(self) -> List[Dict[str, Any]]:
        return list(self._rows)

    @staticmethod
    def record_to_input(record: Dict[str, Any]) -> Dict[str, str]:
        return {"task": format_mawps_task(record)}

    @staticmethod
    def record_to_target_answer(record: Dict[str, Any]) -> str:
        return str(record.get("target", mawps_extract_gold_answer(record)))

    @staticmethod
    def postprocess_answer(answer: Any) -> str:
        return svamp_get_predict(answer)


__all__ = [
    "DATA_DIR",
    "VALID_DATASETS",
    "MAWPSDataset",
    "format_mawps_task",
    "load_mawps_rows",
    "mawps_extract_gold_answer",
    "split_mawps_rows",
    "svamp_numeric_match",
]
