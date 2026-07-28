"""SVAMP data loading, prompt formatting, and numeric answer parsing."""
from __future__ import annotations

import csv
import json
import math
import re
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Sequence

from topoevo.config import dataset_dir


DATA_DIR = dataset_dir("SVAMP")
CSV_SOURCE_DIR = DATA_DIR / "data" / "mawps-asdiv-a_svamp"
VALID_SPLITS = {"train", "dev", "test", "challenge"}
NUMBER_RE = re.compile(r"number(\d+)")


def load_svamp_rows(split: str = "train") -> List[Dict[str, Any]]:
    """Load SVAMP rows from the agreed train/dev CSV source or challenge JSON."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported SVAMP split: {split}")
    if split in {"test", "challenge"}:
        return _load_challenge_rows()
    path = CSV_SOURCE_DIR / f"{split}.csv"
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            row = dict(row)
            row["source_split"] = split
            row["task"] = format_svamp_task(row)
            row["Answer"] = _coerce_answer(row.get("Answer", ""))
            rows.append(row)
    return rows


def _load_challenge_rows() -> List[Dict[str, Any]]:
    path = DATA_DIR / "SVAMP.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    for row in raw:
        item = dict(row)
        item["source_split"] = "challenge"
        item["task"] = format_svamp_task(item)
        item["Answer"] = _coerce_answer(item.get("Answer", ""))
        rows.append(item)
    return rows


def format_svamp_task(row: Dict[str, Any]) -> str:
    """Build the model-facing SVAMP word problem text."""
    if row.get("task"):
        return str(row["task"]).strip()
    if "Question" in row and "Numbers" in row:
        return _replace_number_placeholders(str(row["Question"]).strip(), row.get("Numbers", ""))
    body = str(row.get("Body", "")).strip()
    question = str(row.get("Question") or row.get("Ques") or "").strip()
    return " ".join(part for part in (body, question) if part).strip()


def svamp_data_process(dataset: Iterable[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Compatibility helper matching the older math dataset shape."""
    out: List[Dict[str, str]] = []
    for row in dataset:
        out.append(
            {
                "task": format_svamp_task(row),
                "step": str(row.get("Equation", "")),
                "answer": str(_coerce_answer(row.get("Answer", ""))),
            }
        )
    return out


def svamp_get_predict(pred_str: Any) -> str:
    """Extract the final numeric prediction from free-form model output."""
    if isinstance(pred_str, list):
        pred_str = pred_str[0] if pred_str else ""
    text = str(pred_str or "")
    marker_match = re.search(r"(?:the\s+answer\s+is|answer\s+is)\s*[:=]?\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
    if marker_match:
        value = _extract_number(marker_match.group(1))
        if value:
            return value
    return _extract_number(text)


def svamp_numeric_match(pred: Any, gold: Any, *, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    """Compare predicted and gold numeric answers with tight tolerance."""
    pred_num = _to_float(svamp_get_predict(pred))
    gold_num = _to_float(gold)
    if pred_num is None or gold_num is None:
        return False
    return math.isclose(pred_num, gold_num, rel_tol=rel_tol, abs_tol=abs_tol)


class SVAMPDataset:
    """Lightweight SVAMP dataset wrapper for TaskAdapter implementations."""

    def __init__(self, split: str = "train", rows: Sequence[Dict[str, Any]] | None = None) -> None:
        self._split = split
        self._rows = list(rows) if rows is not None else load_svamp_rows(split)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._rows[index]

    @property
    def rows(self) -> List[Dict[str, Any]]:
        return list(self._rows)

    @staticmethod
    def record_to_input(record: Dict[str, Any]) -> Dict[str, str]:
        return {"task": format_svamp_task(record)}

    @staticmethod
    def record_to_target_answer(record: Dict[str, Any]) -> str:
        return str(_coerce_answer(record.get("Answer", "")))

    @staticmethod
    def postprocess_answer(answer: Any) -> str:
        return svamp_get_predict(answer)


def _replace_number_placeholders(text: str, numbers: Any) -> str:
    values = str(numbers or "").split()

    def replace(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        return values[idx] if 0 <= idx < len(values) else match.group(0)

    return NUMBER_RE.sub(replace, text)


def _extract_number(text: str) -> str:
    text = text.replace(",", "")
    pattern = r"[-+]?\d+(?:\.\d+)?\s*/\s*[-+]?\d+(?:\.\d+)?|[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?"
    matches = list(re.finditer(pattern, text))
    return matches[-1].group(0).replace(" ", "") if matches else ""


def _coerce_answer(value: Any) -> float | str:
    number = _to_float(value)
    return number if number is not None else str(value).strip()


def _to_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value or "").strip().replace(",", "")
    if not text:
        return None
    try:
        if "/" in text and not re.search(r"[A-Za-z]", text):
            return float(Fraction(text))
        return float(text)
    except (ValueError, ZeroDivisionError):
        extracted = _extract_number(text)
        if extracted and extracted != text:
            return _to_float(extracted)
    return None
