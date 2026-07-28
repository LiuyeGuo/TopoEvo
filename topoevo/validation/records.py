"""Shared dataclasses for validation topology retrieval."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from topoevo.individual.individual import Genotype


JSONDict = Dict[str, Any]


@dataclass
class TaskCard:
    """Structured task description used by semantic and need encoders."""

    task_domain: str = ""
    answer_format: str = "unknown"
    question_style: str = "conceptual"
    required_capabilities: List[str] = field(default_factory=list)
    reasoning_depth: float = 0.0
    verification_need: float = 0.0
    decomposition_need: float = 0.0
    constraint_complexity: float = 0.0
    # Legacy compatibility fields kept so the existing MMLU pipeline still loads.
    task_type: str = ""
    original_query: str = ""
    subject: str = ""
    tool_requirement: List[str] = field(default_factory=list)
    expected_agent_roles: List[str] = field(default_factory=list)

    def to_dict(self) -> JSONDict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: JSONDict) -> "TaskCard":
        return cls(
            task_domain=str(data.get("task_domain", "mmlu")),
            answer_format=str(data.get("answer_format", "unknown")),
            question_style=str(data.get("question_style", "conceptual")),
            required_capabilities=list(data.get("required_capabilities", []) or []),
            reasoning_depth=float(data.get("reasoning_depth", 0.0) or 0.0),
            verification_need=float(data.get("verification_need", 0.0) or 0.0),
            decomposition_need=float(data.get("decomposition_need", 0.0) or 0.0),
            constraint_complexity=float(data.get("constraint_complexity", 0.0) or 0.0),
            task_type=str(data.get("task_type", "multiple_choice_qa")),
            original_query=str(data.get("original_query", "")),
            subject=str(data.get("subject", "")),
            tool_requirement=list(data.get("tool_requirement", []) or []),
            expected_agent_roles=list(data.get("expected_agent_roles", []) or []),
        )

    def embedding_text(self, query_text: str = "") -> str:
        """Stable text used for semantic embedding."""
        lines = [
            f"domain: {self.task_domain}",
            f"answer_format: {self.answer_format}",
            f"style: {self.question_style}",
            f"capabilities: {', '.join(self.required_capabilities)}",
            f"reasoning_depth: {self.reasoning_depth:.3f}",
            f"verification_need: {self.verification_need:.3f}",
            f"decomposition_need: {self.decomposition_need:.3f}",
            f"constraint_complexity: {self.constraint_complexity:.3f}",
        ]
        if self.subject:
            lines.append(f"subject: {self.subject}")
        text = query_text or self.original_query
        if text:
            lines.append(f"query: {text}")
        return "\n".join(lines)


@dataclass
class CostProfile:
    """Historical or observed topology cost summary."""

    mean_api_cost: float = 0.0
    mean_num_edges: float = 0.0
    num_agents: int = 0
    num_edges: int = 0
    num_rounds: int = 0

    def to_dict(self) -> JSONDict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: JSONDict | None) -> "CostProfile":
        data = data or {}
        return cls(
            mean_api_cost=float(data.get("mean_api_cost", 0.0) or 0.0),
            mean_num_edges=float(data.get("mean_num_edges", 0.0) or 0.0),
            num_agents=int(data.get("num_agents", 0) or 0),
            num_edges=int(data.get("num_edges", 0) or 0),
            num_rounds=int(data.get("num_rounds", 0) or 0),
        )


@dataclass
class TopologyRecord:
    """A retrievable Pareto topology library record."""

    record_id: str
    source_dir: str
    source_kind: str
    genotype: "Genotype"
    agent_entry_ids: List[str]
    spatial_edges: List[List[int]]
    num_agents: int
    num_edges: int
    num_rounds: int
    decision_method: str
    fitness_vector: List[float]
    summary: JSONDict
    cost_profile: CostProfile
    task_card: Optional[TaskCard] = None
    z_sem: List[float] = field(default_factory=list)
    z_need: List[float] = field(default_factory=list)
    successful_cases: List[JSONDict] = field(default_factory=list)

    def to_dict(self) -> JSONDict:
        data = asdict(self)
        data["genotype"] = self.genotype.to_dict()
        data["cost_profile"] = self.cost_profile.to_dict()
        data["task_card"] = self.task_card.to_dict() if self.task_card else None
        return data

    @classmethod
    def from_dict(cls, data: JSONDict) -> "TopologyRecord":
        from topoevo.individual.individual import Genotype

        task_card_data = data.get("task_card")
        return cls(
            record_id=str(data["record_id"]),
            source_dir=str(data.get("source_dir", "")),
            source_kind=str(data.get("source_kind", "")),
            genotype=Genotype.from_dict(data["genotype"]),
            agent_entry_ids=list(data.get("agent_entry_ids", []) or []),
            spatial_edges=list(data.get("spatial_edges", []) or []),
            num_agents=int(data.get("num_agents", 0) or 0),
            num_edges=int(data.get("num_edges", 0) or 0),
            num_rounds=int(data.get("num_rounds", 0) or 0),
            decision_method=str(data.get("decision_method", "FinalRefer")),
            fitness_vector=[float(x) for x in (data.get("fitness_vector", []) or [])],
            summary=dict(data.get("summary", {}) or {}),
            cost_profile=CostProfile.from_dict(data.get("cost_profile")),
            task_card=TaskCard.from_dict(task_card_data) if task_card_data else None,
            z_sem=[float(x) for x in (data.get("z_sem", []) or [])],
            z_need=[float(x) for x in (data.get("z_need", []) or [])],
            successful_cases=list(data.get("successful_cases", []) or []),
        )


@dataclass
class RetrievalResult:
    """Selected topology plus score diagnostics."""

    record: TopologyRecord
    selected_score: float
    topk: List[Dict[str, float]]
    retrieval_scores: Dict[str, float]
    rerank_scores: Dict[str, float]
