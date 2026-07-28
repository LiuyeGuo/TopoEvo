"""Rule-based need vector encoding for MMLU High School tasks."""
from __future__ import annotations

from typing import Dict, List

from topoevo.validation.records import TaskCard


ROLE_DIMS = [
    "mmlu_ke",
    "mmlu_critic",
    "mmlu_math",
    "mmlu_psy",
    "mmlu_hist",
    "mmlu_coder",
    "mmlu_elim",
]

COMPLEXITY_DIMS = [
    "reasoning_depth",
    "decomposition_need",
    "uncertainty_level",
    "verification_need",
    "collaboration_need",
]

TOOL_DIMS = [
    "web_search_need",
    "calculator_need",
    "code_executor_need",
    "file_reader_need",
]


def encode_need(card: TaskCard) -> List[float]:
    """Build z_need = z_role + z_complexity + z_tool."""
    return encode_role_need(card) + encode_complexity_need(card) + encode_tool_need(card)


def encode_role_need(card: TaskCard) -> List[float]:
    scores: Dict[str, float] = {name: 0.05 for name in ROLE_DIMS}
    for role in card.expected_agent_roles:
        if role in scores:
            scores[role] = max(scores[role], 0.75)
    subject = card.subject
    style = card.question_style
    scores["mmlu_ke"] = max(scores["mmlu_ke"], 0.65)
    scores["mmlu_elim"] = max(scores["mmlu_elim"], 0.55)
    if style in {"comparison", "logical", "calculation"}:
        scores["mmlu_critic"] = max(scores["mmlu_critic"], 0.75)
    if subject in {"high_school_mathematics", "high_school_physics", "high_school_statistics"}:
        scores["mmlu_math"] = max(scores["mmlu_math"], 0.9)
        scores["mmlu_coder"] = max(scores["mmlu_coder"], 0.45)
    if subject == "high_school_computer_science":
        scores["mmlu_coder"] = max(scores["mmlu_coder"], 0.85)
        scores["mmlu_math"] = max(scores["mmlu_math"], 0.55)
    if "history" in subject or subject in {"high_school_government_and_politics", "high_school_geography"}:
        scores["mmlu_hist"] = max(scores["mmlu_hist"], 0.85)
    if subject == "high_school_psychology":
        scores["mmlu_psy"] = max(scores["mmlu_psy"], 0.9)
    return [_clamp(scores[name]) for name in ROLE_DIMS]


def encode_complexity_need(card: TaskCard) -> List[float]:
    uncertainty = 0.35
    if card.question_style in {"comparison", "logical"}:
        uncertainty = 0.55
    collaboration = max(card.verification_need, card.reasoning_depth) * 0.75
    values = {
        "reasoning_depth": card.reasoning_depth,
        "decomposition_need": card.decomposition_need,
        "uncertainty_level": uncertainty,
        "verification_need": card.verification_need,
        "collaboration_need": collaboration,
    }
    return [_clamp(values[name]) for name in COMPLEXITY_DIMS]


def encode_tool_need(card: TaskCard) -> List[float]:
    tools = set(card.tool_requirement)
    values = {
        "web_search_need": 0.0,
        "calculator_need": 0.65 if "calculator" in tools else 0.05,
        "code_executor_need": 0.65 if "code_executor" in tools else 0.05,
        "file_reader_need": 0.0,
    }
    return [_clamp(values[name]) for name in TOOL_DIMS]


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))

