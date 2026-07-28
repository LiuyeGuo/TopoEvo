"""Execution memory, generation statistics, and mutation guidance summaries."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from topoevo.graph.execution_types import RunResult
from topoevo.individual.individual import Genotype


@dataclass
class ExecutionMemory:
    """Store task execution results and metadata for analysis and guidance."""

    entries: List[Dict[str, Any]] = field(default_factory=list)

    def append(self, task_id: str, result: RunResult, meta: Dict[str, Any] | None = None) -> None:
        """Append a task ID, run result, and optional execution metadata."""
        row = {
            "task_id": task_id,
            "answer": result.answer,
            "trace": result.trace,
            "cost": result.cost,
            "meta": meta or {},
        }
        self.entries.append(row)

    def recent(self, k: int = 10) -> List[Dict[str, Any]]:
        """Return the most recent ``k`` raw records."""
        return self.entries[-k:]


@dataclass
class EvolutionMemory:
    """Store aggregate statistics by generation."""

    generations: List[Dict[str, Any]] = field(default_factory=list)

    def record_generation(self, gen: int, stats: Dict[str, Any]) -> None:
        """Record one generation number and its statistics."""
        self.generations.append({"generation": gen, **stats})

    def last(self) -> Dict[str, Any] | None:
        """Return the latest generation record, if available."""
        return self.generations[-1] if self.generations else None


class MessagePool:
    """Container combining execution and evolution memory."""

    def __init__(self) -> None:
        self.execution = ExecutionMemory()
        self.evolution = EvolutionMemory()


Edge = Tuple[int, int]


@dataclass
class EvolutionGuidance:
    """Guidance used to bias topology mutations and node prompt hints."""

    edge_weights: Dict[Edge, float] = field(default_factory=dict)
    fault_slots: Dict[int, float] = field(default_factory=dict)
    enabled: bool = True


def summarize_for_guidance(
    pool: MessagePool,
    population: Sequence[Genotype],
    objectives: Sequence[Sequence[float]],
    generation: int,
    top_fraction: float = 0.5,
) -> EvolutionGuidance:
    """Derive edge weights and failing-agent-slot counts from execution memory."""
    if not pool.execution.entries:
        return EvolutionGuidance(enabled=False)

    rows = [e for e in pool.execution.entries if e.get("meta", {}).get("generation") == generation]
    if not rows:
        return EvolutionGuidance(enabled=False)

    n_pop = len(population)
    if n_pop == 0:
        return EvolutionGuidance(enabled=False)

    accs = [float(objectives[i][0]) for i in range(n_pop)]
    idx_sorted = sorted(range(n_pop), key=lambda i: accs[i], reverse=True)
    k = max(1, int(n_pop * top_fraction + 0.999))
    top_idx = set(idx_sorted[:k])

    edge_count: Dict[Edge, int] = defaultdict(int)
    fault: Dict[int, float] = defaultdict(float)

    for e in rows:
        meta: Mapping[str, Any] = e.get("meta") or {}
        gi = meta.get("genotype_index")
        if gi is None:
            continue
        se = meta.get("spatial_edges")
        if isinstance(se, list) and gi in top_idx:
            for edge in se:
                if isinstance(edge, (list, tuple)) and len(edge) == 2:
                    edge_count[(int(edge[0]), int(edge[1]))] += 1
        if meta.get("correct") is False:
            n_agents = int(meta.get("n_agents", 0) or 0)
            for s in range(max(n_agents, 0)):
                fault[s] += 1.0

    if not edge_count and not fault:
        return EvolutionGuidance(enabled=True)

    max_c = max(edge_count.values(), default=1)
    w = {ed: float(c) / max_c for ed, c in edge_count.items()}

    return EvolutionGuidance(edge_weights=w, fault_slots=dict(fault), enabled=True)


__all__ = [
    "ExecutionMemory",
    "EvolutionMemory",
    "MessagePool",
    "EvolutionGuidance",
    "summarize_for_guidance",
]
