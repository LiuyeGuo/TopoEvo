"""Genotype repair for agent bounds, pool alignment, and DAG constraints."""
from __future__ import annotations

from typing import Any, List, Sequence

from topoevo.constraints import EvolutionConstraints
from topoevo.individual.individual import Genotype
from topoevo.individual.topology import default_chain_edges, is_dag_edges, try_remove_edge


def repair_genotype(
    genotype: Genotype,
    rng,
    *,
    constraints: EvolutionConstraints,
    agent_pool: Any = None,
) -> Genotype:
    """Repair genotype lengths, agent bounds, edge validity, and acyclicity."""
    g = genotype.clone()
    _ensure_agent_lengths(g, constraints, agent_pool, rng)
    g.spatial_edges = _repair_edges_to_dag(len(g.agent_names), g.spatial_edges, rng, constraints)
    g.num_rounds = constraints.clamp_rounds(g.num_rounds)
    return g


def _ensure_agent_lengths(g: Genotype, constraints: EvolutionConstraints, agent_pool: Any, rng) -> None:
    n = len(g.agent_names)
    target_n = constraints.clamp_num_agents(n)
    if n == 0:
        if agent_pool is not None and agent_pool.ids():
            entry_id = agent_pool.ids()[0]
            spec = agent_pool.get(entry_id)
            g.agent_names = [spec.registry_name]
            g.agent_entry_ids = [entry_id]
            g.node_kwargs = [spec.node_kwargs()]
            n = 1
        else:
            g.agent_names = ["AnalyzeAgent"]
            g.agent_entry_ids = []
            g.node_kwargs = [{}]
            n = 1
    if n > target_n:
        g.agent_names = g.agent_names[:target_n]
        if g.agent_entry_ids:
            g.agent_entry_ids = g.agent_entry_ids[:target_n]
        if g.node_kwargs:
            g.node_kwargs = g.node_kwargs[:target_n]
    elif n < target_n and agent_pool is not None and agent_pool.ids():
        g.agent_entry_ids = list(g.agent_entry_ids or [])
        g.node_kwargs = list(g.node_kwargs or [])
        while len(g.agent_names) < target_n:
            eid = rng.choice(agent_pool.ids())
            spec = agent_pool.get(eid)
            g.agent_names.append(spec.registry_name)
            g.agent_entry_ids.append(eid)
            g.node_kwargs.append(spec.node_kwargs())
    if g.node_kwargs is None:
        g.node_kwargs = [{} for _ in g.agent_names]
    while len(g.node_kwargs) < len(g.agent_names):
        g.node_kwargs.append({})
    if g.agent_entry_ids and len(g.agent_entry_ids) > len(g.agent_names):
        g.agent_entry_ids = g.agent_entry_ids[: len(g.agent_names)]


def _repair_edges_to_dag(
    n_agents: int,
    edges: Sequence[tuple[int, int]],
    rng,
    constraints: EvolutionConstraints,
) -> List[tuple[int, int]]:
    valid: List[tuple[int, int]] = []
    seen = set()
    for edge in edges:
        if len(edge) != 2:
            continue
        a, b = int(edge[0]), int(edge[1])
        if a == b or a < 0 or b < 0 or a >= n_agents or b >= n_agents:
            continue
        if (a, b) in seen:
            continue
        seen.add((a, b))
        valid.append((a, b))
    while len(valid) > constraints.max_edges:
        valid = try_remove_edge(valid, rng)
    while valid and not is_dag_edges(n_agents, valid):
        valid = try_remove_edge(valid, rng)
    if not valid and n_agents > 1:
        return default_chain_edges(n_agents)
    return valid
