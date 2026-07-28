"""Shared prompt fragments for combining task context and retrieved material."""
from typing import Any, Dict


def get_combine_materials(materials: Dict[str, Any], avoid_vague: bool = True) -> str:
    """Combine task text with supporting material and optional clarity guidance."""
    question = materials.get("task", "No problem provided")

    for key, value in materials.items():
        if "No useful information from WebSearch" in value:
            continue
        if isinstance(value, list):
            value = "\n".join(value)
        if not (isinstance(value, str) and isinstance(key, str)):
            continue
        value = value.strip("\n").strip()
        if key != "task" and value:
            question += (
                f"\n\nReference information for {key}:"
                "\n----------------------------------------------\n"
                f"{value}"
                "\n----------------------------------------------\n\n"
            )

    if avoid_vague:
        question += (
            "\nProvide a specific answer. For questions with known answers, ensure accurate factual responses. "
            "Avoid vague responses that don't contribute to a definitive answer."
        )

    return question
