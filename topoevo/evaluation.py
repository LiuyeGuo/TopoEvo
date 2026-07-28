"""Task-level metrics and task-wise Pareto objective vectors."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


def mmlu_choice_match(pred: str, gold: str) -> bool:
    """Check whether an MMLU prediction matches the target option letter."""
    p = (pred or "").strip().upper()[:1]
    g = (gold or "").strip().upper()[:1]
    return p == g and p in ("A", "B", "C", "D")


def accuracy_from_hits(hits: int, total: int) -> float:
    """Compute accuracy from correct and total counts."""
    return hits / total if total else 0.0


def objectives_from_run(
    correct: bool,
    cost: Optional[Any],
) -> List[float]:
    """Return one run's objectives: accuracy, negative API cost, and negative edge count."""
    acc = 1.0 if correct else 0.0
    if cost is None:
        return [acc, 0.0, 0.0]
    return [acc, -float(cost.api_cost), -float(cost.num_spatial_edges)]


def aggregate_objectives(rows: List[List[float]]) -> List[float]:
    """Preserve the legacy interface by averaging each objective dimension."""
    if not rows:
        return [0.0, 0.0, 0.0]
    m = len(rows[0])
    return [sum(r[i] for r in rows) / len(rows) for i in range(m)]


def taskwise_objectives(rows: List[List[float]]) -> List[float]:
    """Keep task-wise hits and append mean cost and edge objectives."""
    if not rows:
        return []
    accs = [float(r[0]) for r in rows]
    mean_cost = sum(float(r[1]) for r in rows) / len(rows)
    mean_edges = sum(float(r[2]) for r in rows) / len(rows)
    return accs + [mean_cost, mean_edges]


def mean_accuracy_from_objectives(objectives: Sequence[float], task_count: int) -> float:
    """Recover mean accuracy from a task-wise objective vector."""
    if task_count <= 0 or not objectives:
        return 0.0
    usable = min(task_count, len(objectives))
    if usable <= 0:
        return 0.0
    return sum(float(objectives[i]) for i in range(usable)) / usable


def score_objectives(objectives: Sequence[float], task_count: int) -> float:
    """Provide a stable scalar score for elite and best-individual reporting."""
    if not objectives:
        return float("-inf")
    mean_acc = mean_accuracy_from_objectives(objectives, task_count)
    extras = objectives[task_count:]
    cost_term = float(extras[0]) if len(extras) >= 1 else 0.0
    edge_term = float(extras[1]) if len(extras) >= 2 else 0.0
    return mean_acc + 0.01 * cost_term + 0.002 * edge_term


def summarize_objectives(objectives: Sequence[float], task_count: int) -> Dict[str, float]:
    """Summarize a task-wise objective vector for logging and serialization."""
    mean_acc = mean_accuracy_from_objectives(objectives, task_count)
    extras = objectives[task_count:]
    mean_neg_cost = float(extras[0]) if len(extras) >= 1 else 0.0
    mean_neg_edges = float(extras[1]) if len(extras) >= 2 else 0.0
    return {
        "mean_acc": mean_acc,
        "mean_api_cost": -mean_neg_cost,
        "mean_num_edges": -mean_neg_edges,
    }


__all__ = [
    "mmlu_choice_match",
    "accuracy_from_hits",
    "objectives_from_run",
    "aggregate_objectives",
    "taskwise_objectives",
    "mean_accuracy_from_objectives",
    "score_objectives",
    "summarize_objectives",
]
