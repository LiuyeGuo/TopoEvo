"""Prompt-based generic TaskCard extraction with DeepSeek and a small fallback path."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from topoevo.llm.format import Message
from topoevo.llm.llm_registry import LLMRegistry
from topoevo.validation.records import TaskCard


QUESTION_STYLE_LABELS = (
    "factual",
    "conceptual",
    "comparison",
    "logical",
    "calculation",
    "multi_step",
    "symbolic",
    "procedural",
)

CAPABILITY_VOCAB = (
    "domain_reasoning",
    "mathematical_reasoning",
    "symbolic_manipulation",
    "programmatic_reasoning",
    "option_elimination",
    "verification",
    "error_checking",
    "step_by_step_reasoning",
)

ANSWER_FORMAT_LABELS = (
    "multiple_choice_single",
    "multiple_choice_multi",
    "numeric",
    "free_form",
    "boolean",
    "unknown",
)


class TaskCardCache:
    """Very small JSON cache keyed by deterministic text signatures."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._data: Dict[str, Dict[str, Any]] = {}
        if self.path and self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}

    def get(self, key: str) -> TaskCard | None:
        data = self._data.get(key)
        return TaskCard.from_dict(data) if data else None

    def set(self, key: str, card: TaskCard) -> None:
        self._data[key] = card.to_dict()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")


class PromptTaskCardBuilder:
    """Build generic TaskCards from prompts using the configured chat backend."""

    def __init__(
        self,
        model_name: str = "deepseek-chat",
        cache_path: str | Path | None = None,
    ) -> None:
        import topoevo.llm.gpt_chat  # noqa: F401

        self.model_name = model_name
        self.cache = TaskCardCache(cache_path)
        self.llm = LLMRegistry.get(model_name)

    async def build_for_query(
        self,
        query: str,
        *,
        task_domain: str,
        task_type_hint: str,
        answer_format_hint: str,
        dataset_hint: str = "",
    ) -> TaskCard:
        cache_key = self._cache_key(
            mode="single",
            task_domain=task_domain,
            task_type_hint=task_type_hint,
            answer_format_hint=answer_format_hint,
            dataset_hint=dataset_hint,
            payload=query,
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        card = await self._extract_card(
            query=query,
            task_domain=task_domain,
            task_type_hint=task_type_hint,
            answer_format_hint=answer_format_hint,
            dataset_hint=dataset_hint,
        )
        self.cache.set(cache_key, card)
        return card

    async def build_for_queries(
        self,
        queries: Sequence[str],
        *,
        task_domain: str,
        task_type_hint: str,
        answer_format_hint: str,
        dataset_hint: str = "",
        label: str = "",
    ) -> TaskCard:
        merged = "\n\n".join(f"[sample {i + 1}]\n{query}" for i, query in enumerate(queries))
        prefix = f"batch_label={label}\n" if label else ""
        cache_key = self._cache_key(
            mode="batch",
            task_domain=task_domain,
            task_type_hint=task_type_hint,
            answer_format_hint=answer_format_hint,
            dataset_hint=dataset_hint,
            payload=prefix + merged,
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        card = await self._extract_card(
            query=prefix + merged,
            task_domain=task_domain,
            task_type_hint=task_type_hint,
            answer_format_hint=answer_format_hint,
            dataset_hint=dataset_hint,
        )
        self.cache.set(cache_key, card)
        return card

    async def _extract_card(
        self,
        *,
        query: str,
        task_domain: str,
        task_type_hint: str,
        answer_format_hint: str,
        dataset_hint: str,
    ) -> TaskCard:
        messages = [
            Message(role="system", content=_system_prompt()),
            Message(
                role="user",
                content=_user_prompt(
                    query=query,
                    task_domain=task_domain,
                    task_type_hint=task_type_hint,
                    answer_format_hint=answer_format_hint,
                    dataset_hint=dataset_hint,
                ),
            ),
        ]
        try:
            raw = await self.llm.agen(messages)
            data = _parse_json_object(str(raw))
            return _normalize_task_card(data, query, task_domain, task_type_hint, answer_format_hint)
        except Exception:
            return _fallback_task_card(
                query,
                task_domain=task_domain,
                task_type_hint=task_type_hint,
                answer_format_hint=answer_format_hint,
            )

    @staticmethod
    def _cache_key(
        *,
        mode: str,
        task_domain: str,
        task_type_hint: str,
        answer_format_hint: str,
        dataset_hint: str,
        payload: str,
    ) -> str:
        return json.dumps(
            {
                "mode": mode,
                "task_domain": task_domain,
                "task_type_hint": task_type_hint,
                "answer_format_hint": answer_format_hint,
                "dataset_hint": dataset_hint,
                "payload": payload,
            },
            sort_keys=True,
            ensure_ascii=False,
        )


def _system_prompt() -> str:
    return (
        "You are a TaskCard extractor.\n"
        "Read the task text and return one strict JSON object only.\n"
        "Do not include markdown fences, explanations, or extra text.\n"
        "The JSON must contain exactly these keys:\n"
        "task_domain, answer_format, question_style, required_capabilities, "
        "reasoning_depth, verification_need, decomposition_need, constraint_complexity.\n"
        f"question_style must be one of: {', '.join(QUESTION_STYLE_LABELS)}.\n"
        f"answer_format must be one of: {', '.join(ANSWER_FORMAT_LABELS)}.\n"
        f"required_capabilities must be a JSON array using only: {', '.join(CAPABILITY_VOCAB)}.\n"
        "Choose 1 to 5 capabilities.\n"
        "reasoning_depth, verification_need, decomposition_need, and constraint_complexity "
        "must be numbers in [0, 1]."
    )


def _user_prompt(
    *,
    query: str,
    task_domain: str,
    task_type_hint: str,
    answer_format_hint: str,
    dataset_hint: str,
) -> str:
    parts = [
        f"task_domain_hint: {task_domain}",
        f"answer_format_hint: {answer_format_hint}",
    ]
    if dataset_hint:
        parts.append(f"dataset_hint: {dataset_hint}")
    parts.append("task_text:")
    parts.append(query)
    return "\n".join(parts)


def _parse_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in TaskCard response.")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("TaskCard response is not a JSON object.")
    return data


def _normalize_task_card(
    data: Dict[str, Any],
    query: str,
    task_domain: str,
    task_type_hint: str,
    answer_format_hint: str,
) -> TaskCard:
    capabilities = [str(item) for item in (data.get("required_capabilities", []) or [])]
    normalized_capabilities = [item for item in capabilities if item in CAPABILITY_VOCAB][:5]
    if not normalized_capabilities:
        normalized_capabilities = _fallback_capabilities(query)
    style = str(data.get("question_style", "")).strip().lower()
    if style not in QUESTION_STYLE_LABELS:
        style = _fallback_style(query)
    answer_format = str(data.get("answer_format", "")).strip().lower()
    if answer_format not in ANSWER_FORMAT_LABELS:
        answer_format = answer_format_hint if answer_format_hint in ANSWER_FORMAT_LABELS else "unknown"
    return TaskCard(
        task_domain=str(data.get("task_domain", task_domain) or task_domain),
        answer_format=answer_format,
        question_style=style,
        required_capabilities=normalized_capabilities,
        reasoning_depth=_clamp01(data.get("reasoning_depth", 0.5)),
        verification_need=_clamp01(data.get("verification_need", 0.5)),
        decomposition_need=_clamp01(data.get("decomposition_need", _fallback_decomposition_need(query))),
        constraint_complexity=_clamp01(data.get("constraint_complexity", _fallback_constraint_complexity(query))),
        task_type=task_type_hint,
        original_query=query,
    )


def _fallback_task_card(
    query: str,
    *,
    task_domain: str,
    task_type_hint: str,
    answer_format_hint: str,
) -> TaskCard:
    return TaskCard(
        task_domain=task_domain,
        answer_format=answer_format_hint if answer_format_hint in ANSWER_FORMAT_LABELS else "unknown",
        question_style=_fallback_style(query),
        required_capabilities=_fallback_capabilities(query),
        reasoning_depth=_fallback_reasoning_depth(query),
        verification_need=_fallback_verification_need(query),
        decomposition_need=_fallback_decomposition_need(query),
        constraint_complexity=_fallback_constraint_complexity(query),
        task_type=task_type_hint,
        original_query=query,
    )


def _fallback_style(query: str) -> str:
    text = query.lower()
    if any(token in text for token in ("calculate", "how many", "probability", "percent", "ratio")):
        return "calculation"
    if any(token in text for token in ("equation", "variable", "solve for", "expression")):
        return "symbolic"
    if any(token in text for token in ("if ", "then ", "therefore", "must", "always")):
        return "logical"
    if any(token in text for token in ("which of the following", "best", "most likely", "except")):
        return "comparison"
    if len(text.split()) > 90:
        return "multi_step"
    return "conceptual"


def _fallback_capabilities(query: str) -> List[str]:
    text = query.lower()
    caps = ["domain_reasoning"]
    if any(token in text for token in ("option", "choices:", "a)", "b)", "c)", "d)")):
        caps.append("option_elimination")
    if any(token in text for token in ("calculate", "probability", "ratio", "integer", "sum", "equation")):
        caps.extend(["mathematical_reasoning", "step_by_step_reasoning"])
    if any(token in text for token in ("equation", "variable", "expression")):
        caps.append("symbolic_manipulation")
    if any(token in text for token in ("algorithm", "program", "iterate", "enumerate", "case")):
        caps.append("programmatic_reasoning")
    if any(token in text for token in ("verify", "check", "must", "except", "closest")):
        caps.extend(["verification", "error_checking"])
    return list(dict.fromkeys(cap for cap in caps if cap in CAPABILITY_VOCAB))[:5]


def _fallback_reasoning_depth(query: str) -> float:
    text = query.lower()
    depth = 0.45
    if len(text.split()) > 60:
        depth += 0.15
    if any(token in text for token in ("calculate", "probability", "ratio", "equation", "integer")):
        depth += 0.2
    if any(token in text for token in ("if ", "therefore", "must")):
        depth += 0.1
    return _clamp01(depth)


def _fallback_verification_need(query: str) -> float:
    text = query.lower()
    need = 0.4
    if any(token in text for token in ("which of the following", "closest", "except", "best")):
        need += 0.2
    if any(token in text for token in ("probability", "ratio", "equation", "integer")):
        need += 0.15
    return _clamp01(need)


def _fallback_decomposition_need(query: str) -> float:
    text = query.lower()
    need = 0.2
    if len(text.split()) > 50:
        need += 0.15
    if any(token in text for token in ("if ", "then ", "after", "before", "each", "respectively")):
        need += 0.2
    if any(token in text for token in ("ratio", "probability", "equation", "integer", "work", "speed")):
        need += 0.15
    return _clamp01(need)


def _fallback_constraint_complexity(query: str) -> float:
    text = query.lower()
    complexity = 0.25
    if any(token in text for token in ("equation", "system", "variable", "expression")):
        complexity += 0.2
    if any(token in text for token in ("probability", "arrangement", "combination", "permutation", "integer")):
        complexity += 0.2
    if any(token in text for token in ("at least", "at most", "exactly", "distinct", "consecutive")):
        complexity += 0.2
    return _clamp01(complexity)


def _clamp01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    return max(0.0, min(1.0, number))


def join_queries(queries: Iterable[str]) -> str:
    return "\n\n".join(str(query) for query in queries if str(query).strip())
