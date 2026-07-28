"""MMLU High School task loading and Task Card construction."""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from topoevo.validation.records import TaskCard


HIGH_SCHOOL_SUBJECTS = {
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "high_school_european_history",
    "high_school_geography",
    "high_school_government_and_politics",
    "high_school_macroeconomics",
    "high_school_mathematics",
    "high_school_microeconomics",
    "high_school_physics",
    "high_school_psychology",
    "high_school_statistics",
    "high_school_us_history",
    "high_school_world_history",
}


@dataclass
class MMLURow:
    """Single MMLU row with subject retained."""

    index: int
    subject: str
    question: str
    option_a: str
    option_b: str
    option_c: str
    option_d: str
    correct_answer: str


@dataclass
class ValidationTaskInput:
    """Minimal task input shape consumed by Graph.run."""

    task: str
    metadata: Dict[str, Any] | None = None


class MMLUValidationRows:
    """MMLU loader that mirrors existing shuffle behavior while preserving subject."""

    def __init__(self, split: str = "val", subset: str = "high_school") -> None:
        self.split = split
        self.subset = subset
        self.rows = self._load(split, subset)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> MMLURow:
        return self.rows[index]

    def task_input(self, index: int) -> ValidationTaskInput:
        row = self.rows[index]
        return ValidationTaskInput(task=format_mmlu_query(row), metadata={"subject": row.subject})

    def target_label(self, index: int) -> str:
        return self.rows[index].correct_answer

    @staticmethod
    def postprocess_prediction(raw_answer: Any) -> str:
        if isinstance(raw_answer, list):
            raw_answer = raw_answer[0] if raw_answer else ""
        if not isinstance(raw_answer, str):
            raw_answer = str(raw_answer)
        answer = raw_answer.strip()
        pos = answer.lower().find("answer is")
        if pos != -1:
            answer = answer[pos + len("answer is") :].strip(":").strip().strip("Option").strip()
        return answer[:1].upper() if answer else ""

    @staticmethod
    def _load(split: str, subset: str) -> List[MMLURow]:
        pattern = os.path.join("datasets", "MMLU", "data", split, "*.csv")
        paths = sorted(glob.glob(pattern))
        if subset == "high_school":
            paths = [p for p in paths if _subject_from_path(p) in HIGH_SCHOOL_SUBJECTS]
        if not paths:
            raise FileNotFoundError(f"No MMLU files found for split={split!r}, subset={subset!r}")

        frames = []
        names = ["question", "A", "B", "C", "D", "correct_answer"]
        for path in paths:
            frame = pd.read_csv(path, header=None, names=names, encoding="utf-8")
            frame["subject"] = _subject_from_path(path)
            frames.append(frame)
        total = pd.concat(frames).reset_index(drop=True)
        rng = np.random.default_rng(0)
        total = total.reindex(rng.permutation(total.index)).reset_index(drop=True)
        rows: List[MMLURow] = []
        for idx, record in total.iterrows():
            rows.append(
                MMLURow(
                    index=int(idx),
                    subject=str(record["subject"]),
                    question=str(record["question"]),
                    option_a=str(record["A"]),
                    option_b=str(record["B"]),
                    option_c=str(record["C"]),
                    option_d=str(record["D"]),
                    correct_answer=str(record["correct_answer"]),
                )
            )
        return rows


def format_mmlu_query(row: MMLURow) -> str:
    return (
        f"{row.question}\n"
        f"Option A: {row.option_a}\n"
        f"Option B: {row.option_b}\n"
        f"Option C: {row.option_c}\n"
        f"Option D: {row.option_d}\n"
    )


def build_task_card(row: MMLURow) -> TaskCard:
    style = infer_question_style(row)
    roles = expected_roles(row.subject, style)
    capabilities = required_capabilities(row.subject, style)
    return TaskCard(
        task_domain="mmlu",
        answer_format="multiple_choice_single",
        subject=row.subject,
        question_style=style,
        required_capabilities=capabilities,
        reasoning_depth=reasoning_depth(row.subject, style),
        decomposition_need=0.15 if style in {"calculation", "logical"} else 0.08,
        verification_need=0.7 if style in {"calculation", "logical", "comparison"} else 0.45,
        constraint_complexity=constraint_complexity(row.subject, style),
        task_type="multiple_choice_qa",
        tool_requirement=tool_requirements(row.subject, style),
        expected_agent_roles=roles,
        original_query=format_mmlu_query(row),
    )


def build_batch_task_card(rows: Sequence[MMLURow], label: str) -> TaskCard:
    subjects = sorted({r.subject for r in rows})
    styles = [infer_question_style(r) for r in rows]
    dominant_style = max(set(styles), key=styles.count) if styles else "conceptual"
    joined_query = "\n\n".join(format_mmlu_query(r) for r in rows[:5])
    roles: List[str] = []
    capabilities: List[str] = []
    for row in rows:
        roles.extend(expected_roles(row.subject, infer_question_style(row)))
        capabilities.extend(required_capabilities(row.subject, infer_question_style(row)))
    return TaskCard(
        task_domain="mmlu",
        answer_format="multiple_choice_single",
        subject=",".join(subjects) or label,
        question_style=dominant_style,
        required_capabilities=sorted(set(capabilities)),
        reasoning_depth=max([reasoning_depth(r.subject, infer_question_style(r)) for r in rows] or [0.4]),
        decomposition_need=0.2,
        verification_need=max([0.7 if infer_question_style(r) in {"calculation", "logical"} else 0.45 for r in rows] or [0.45]),
        constraint_complexity=max([constraint_complexity(r.subject, infer_question_style(r)) for r in rows] or [0.35]),
        task_type="multiple_choice_qa_batch",
        tool_requirement=sorted({tool for r in rows for tool in tool_requirements(r.subject, infer_question_style(r))}),
        expected_agent_roles=sorted(set(roles)),
        original_query=joined_query,
    )


def infer_question_style(row: MMLURow) -> str:
    text = f"{row.question} {row.option_a} {row.option_b} {row.option_c} {row.option_d}".lower()
    if row.subject in {"high_school_mathematics", "high_school_physics", "high_school_statistics"}:
        return "calculation"
    if any(token in text for token in ["calculate", "solve", "equation", "probability", "percent", "ratio"]):
        return "calculation"
    if any(token in text for token in ["which of the following", "best explains", "most likely", "except"]):
        return "comparison"
    if any(token in text for token in ["if ", "therefore", "implies", "logic", "algorithm"]):
        return "logical"
    if any(token in text for token in ["date", "war", "president", "treaty", "century"]):
        return "factual"
    return "conceptual"


def expected_roles(subject: str, style: str) -> List[str]:
    roles = ["mmlu_ke", "mmlu_elim"]
    if subject in {"high_school_mathematics", "high_school_physics", "high_school_statistics"}:
        roles.extend(["mmlu_math", "mmlu_coder", "mmlu_critic"])
    elif subject in {"high_school_computer_science"}:
        roles.extend(["mmlu_coder", "mmlu_math", "mmlu_critic"])
    elif subject in {
        "high_school_european_history",
        "high_school_us_history",
        "high_school_world_history",
        "high_school_government_and_politics",
        "high_school_geography",
        "high_school_macroeconomics",
        "high_school_microeconomics",
    }:
        roles.extend(["mmlu_hist", "mmlu_critic"])
    elif subject in {"high_school_psychology"}:
        roles.extend(["mmlu_psy", "mmlu_critic"])
    elif subject in {"high_school_biology", "high_school_chemistry"}:
        roles.extend(["mmlu_math", "mmlu_critic"])
    if style in {"comparison", "logical", "calculation"}:
        roles.append("mmlu_critic")
    return sorted(set(roles))


def required_capabilities(subject: str, style: str) -> List[str]:
    caps = ["domain_reasoning", "option_elimination"]
    if style in {"comparison", "logical"}:
        caps.extend(["verification", "counterfactual_checking"])
    if style == "calculation":
        caps.extend(["mathematical_reasoning", "step_by_step_reasoning"])
    if "history" in subject or "government" in subject:
        caps.append("historical_context")
    if "computer_science" in subject:
        caps.append("programmatic_reasoning")
    return sorted(set(caps))


def reasoning_depth(subject: str, style: str) -> float:
    base = {
        "factual": 0.35,
        "conceptual": 0.45,
        "comparison": 0.55,
        "logical": 0.7,
        "calculation": 0.75,
    }.get(style, 0.45)
    if subject in {"high_school_physics", "high_school_mathematics", "high_school_statistics"}:
        return min(1.0, base + 0.1)
    return base


def tool_requirements(subject: str, style: str) -> List[str]:
    tools: List[str] = []
    if style == "calculation":
        tools.append("calculator")
    if subject == "high_school_computer_science" or style == "logical":
        tools.append("code_executor")
    return tools


def constraint_complexity(subject: str, style: str) -> float:
    base = {
        "factual": 0.15,
        "conceptual": 0.25,
        "comparison": 0.4,
        "logical": 0.65,
        "calculation": 0.7,
    }.get(style, 0.3)
    if subject in {"high_school_mathematics", "high_school_physics", "high_school_statistics"}:
        return min(1.0, base + 0.1)
    if subject == "high_school_computer_science":
        return min(1.0, base + 0.05)
    return base


def _subject_from_path(path: str) -> str:
    name = os.path.basename(path)
    return re.sub(r"_(dev|val|test)\.csv$", "", name)
