"""Generic TaskCard need encoding shared across datasets."""
from __future__ import annotations

from typing import Dict, List

from topoevo.validation.records import TaskCard
from topoevo.validation.task_card_llm import ANSWER_FORMAT_LABELS, CAPABILITY_VOCAB, QUESTION_STYLE_LABELS


def encode_need(card: TaskCard) -> List[float]:
    """Build a compact generic need vector from TaskCard core fields."""
    return (
        _encode_capabilities(card)
        + _encode_style(card)
        + _encode_answer_format(card)
        + _encode_scalars(card)
    )


def _encode_capabilities(card: TaskCard) -> List[float]:
    scores: Dict[str, float] = {name: 0.05 for name in CAPABILITY_VOCAB}
    for name in card.required_capabilities:
        if name in scores:
            scores[name] = 0.9
    if card.question_style in {"calculation", "symbolic"}:
        scores["mathematical_reasoning"] = max(scores["mathematical_reasoning"], 0.75)
        scores["step_by_step_reasoning"] = max(scores["step_by_step_reasoning"], 0.7)
    if card.question_style == "logical":
        scores["verification"] = max(scores["verification"], 0.75)
        scores["error_checking"] = max(scores["error_checking"], 0.65)
    if card.answer_format.startswith("multiple_choice"):
        scores["option_elimination"] = max(scores["option_elimination"], 0.65)
    return [scores[name] for name in CAPABILITY_VOCAB]


def _encode_style(card: TaskCard) -> List[float]:
    return [0.95 if card.question_style == name else 0.05 for name in QUESTION_STYLE_LABELS]


def _encode_answer_format(card: TaskCard) -> List[float]:
    return [0.95 if card.answer_format == name else 0.05 for name in ANSWER_FORMAT_LABELS]


def _encode_scalars(card: TaskCard) -> List[float]:
    return [
        _clamp(card.reasoning_depth),
        _clamp(card.verification_need),
        _clamp(card.decomposition_need),
        _clamp(card.constraint_complexity),
    ]


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
