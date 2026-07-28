"""Runtime types for task inputs, executable individuals, results, and costs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TaskInput:
    """One task whose text is exposed to nodes as ``raw_inputs['task']``."""

    task: str
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class Individual:
    """
    Minimal executable multi-agent-system description derived from a genotype.
    Prompt and role variations are carried through ``node_kwargs``.
    """

    agent_names: List[str]
    decision_method: str = "FinalRefer"
    node_kwargs: Optional[List[Dict[str, Any]]] = None
    fixed_spatial_masks: Optional[List[List[int]]] = None
    fixed_temporal_masks: Optional[List[List[int]]] = None
    optimized_spatial: bool = False
    optimized_temporal: bool = False
    initial_spatial_probability: float = 0.5
    initial_temporal_probability: float = 0.5
    num_rounds: int = 3
    max_tries: int = 3
    max_time: int = 6000


@dataclass
class RunCost:
    """Token, monetary, and structural costs for one graph execution."""

    prompt_tokens: float = 0.0
    completion_tokens: float = 0.0
    api_cost: float = 0.0
    num_spatial_edges: int = 0
    num_rounds: int = 0


@dataclass
class RunTrace:
    """Compact multi-round trace with node outputs and optional graph log probabilities."""

    round_outputs: List[Dict[str, Any]] = field(default_factory=list)
    log_prob: float = 0.0
    graph_id: str = ""
    decision_raw: List[Any] = field(default_factory=list)


@dataclass
class RunResult:
    """Result of one complete graph execution."""

    answer: List[Any]
    trace: RunTrace
    cost: Optional[RunCost] = None
