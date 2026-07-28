"""Genetic-algorithm genotype representation and serialization."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

from topoevo.graph.execution_types import Individual as ExecutionIndividual
from topoevo.individual.topology import Edge, default_chain_edges, edges_to_adj

JSONDict = Dict[str, Any]


@dataclass
class Genotype:
    """Multi-agent genotype containing agents, topology, decision method, and execution settings."""

    agent_names: List[str]
    decision_method: str = "FinalRefer"
    agent_entry_ids: List[str] = field(default_factory=list)
    spatial_edges: List[Edge] = field(default_factory=list)
    temporal_full: bool = True
    temporal_edges: Optional[List[Edge]] = None
    node_kwargs: Optional[List[Dict[str, Any]]] = None
    optimized_spatial: bool = False
    optimized_temporal: bool = False
    initial_spatial_probability: float = 0.5
    initial_temporal_probability: float = 0.5
    num_rounds: int = 3
    max_tries: int = 3
    max_time: int = 6000
    prompt_overrides: JSONDict = field(default_factory=dict)
    pool_policy: JSONDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Fill missing chain edges and per-agent node keyword arguments."""
        n = len(self.agent_names)
        if not self.spatial_edges and n > 0:
            self.spatial_edges = default_chain_edges(n)
        if self.node_kwargs is None:
            self.node_kwargs = [{} for _ in self.agent_names]

    def clone(self) -> "Genotype":
        """Clone through a dictionary round trip."""
        return Genotype.from_dict(self.to_dict())

    def with_pool_resolved(self, pool: Any) -> "Genotype":
        """Synchronize registry names and default roles from the agent pool."""
        g = self.clone()
        if pool is None or not g.agent_entry_ids or len(g.agent_entry_ids) != len(g.agent_names):
            return g
        nk = g.node_kwargs or []
        while len(nk) < len(g.agent_names):
            nk.append({})
        g.node_kwargs = nk
        for i, eid in enumerate(g.agent_entry_ids):
            spec = pool.get(eid)
            g.agent_names[i] = spec.registry_name
            base = spec.node_kwargs()
            merged = dict(base)
            merged.update(g.node_kwargs[i])
            g.node_kwargs[i] = merged
        return g

    def to_execution_individual(self) -> ExecutionIndividual:
        """Convert into the executable individual representation used by ``Graph``."""
        n = len(self.agent_names)
        spatial_masks = edges_to_adj(n, self.spatial_edges)
        if self.temporal_full or not self.temporal_edges:
            temporal_masks = [[1 for _ in range(n)] for _ in range(n)]
        else:
            temporal_masks = edges_to_adj(n, self.temporal_edges)
        node_kwargs = copy.deepcopy(self.node_kwargs)
        if node_kwargs is None:
            node_kwargs = [{} for _ in self.agent_names]
        while len(node_kwargs) < len(self.agent_names):
            node_kwargs.append({})
        for i in range(len(self.agent_names)):
            hint = str((self.prompt_overrides or {}).get(f"agent_{i}_hint", "") or "").strip()
            if hint:
                merged_hint = str(node_kwargs[i].get("prompt_hint", "") or "").strip()
                node_kwargs[i]["prompt_hint"] = (
                    f"{merged_hint}\n{hint}".strip() if merged_hint else hint
                )
        return ExecutionIndividual(
            agent_names=list(self.agent_names),
            decision_method=self.decision_method,
            node_kwargs=node_kwargs,
            fixed_spatial_masks=spatial_masks,
            fixed_temporal_masks=temporal_masks,
            optimized_spatial=self.optimized_spatial,
            optimized_temporal=self.optimized_temporal,
            initial_spatial_probability=self.initial_spatial_probability,
            initial_temporal_probability=self.initial_temporal_probability,
            num_rounds=self.num_rounds,
            max_tries=self.max_tries,
            max_time=self.max_time,
        )

    def to_dict(self) -> JSONDict:
        """Serialize into a JSON-compatible dictionary."""
        d = asdict(self)
        d["spatial_edges"] = [list(e) for e in self.spatial_edges]
        if d.get("temporal_edges"):
            d["temporal_edges"] = [list(e) for e in self.temporal_edges]
        return d

    @classmethod
    def from_dict(cls, d: JSONDict) -> "Genotype":
        """Deserialize from a dictionary while ignoring unknown fields."""
        names = {f.name for f in fields(cls)}
        raw = {k: v for k, v in d.items() if k in names}
        se = raw.pop("spatial_edges", [])
        raw["spatial_edges"] = [tuple(e) for e in se]
        te = raw.pop("temporal_edges", None)
        if te is not None:
            raw["temporal_edges"] = [tuple(e) for e in te]
        return cls(**raw)

    def dumps(self) -> str:
        """Serialize to a readable JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def loads(cls, s: str) -> "Genotype":
        """Load a genotype from a JSON string."""
        return cls.from_dict(json.loads(s))
