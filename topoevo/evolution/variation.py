"""Genotype crossover, structural mutation, and LLM-assisted prompt mutation."""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional

from topoevo.constraints import EvolutionConstraints
from topoevo.evolution.legality import repair_genotype
from topoevo.individual.individual import Genotype
from topoevo.individual.topology import (
    default_chain_edges,
    is_dag_edges,
    mutate_spatial_edges,
    remap_edges_after_vertex_swap,
)
from topoevo.llm.format import Message
from topoevo.llm.llm_registry import LLMRegistry

DECISION_METHODS = ["FinalRefer", "FinalDirect", "FinalMajorVote"]


def crossover_pair(a: Genotype, b: Genotype, rng) -> tuple[Genotype, Genotype]:
    """Exchange random structural segments between two parents."""
    child_a = a.clone()
    child_b = b.clone()
    child_a.spatial_edges, child_b.spatial_edges = _swap_edge_segments(a.spatial_edges, b.spatial_edges, rng)
    child_a.spatial_edges = _repair_edges(len(child_a.agent_names), child_a.spatial_edges)
    child_b.spatial_edges = _repair_edges(len(child_b.agent_names), child_b.spatial_edges)
    return child_a, child_b


def crossover(a: Genotype, b: Genotype, rng, edge_weights: Optional[Dict[tuple, float]] = None) -> Genotype:
    """Preserve the legacy interface by returning the first crossover child."""
    del edge_weights
    child_a, _ = crossover_pair(a, b, rng)
    return child_a


async def mutate_async(
    genotype: Genotype,
    rng,
    pool: Optional[Any] = None,
    guidance: Optional[Any] = None,
    constraints: Optional[EvolutionConstraints] = None,
    structure_only: bool = False,
    pool_guided: bool = True,
    llm_name: str = "deepseek-chat",
) -> Genotype:
    """Apply structural mutation and optional LLM prompt mutation."""
    g = genotype.clone()
    c = constraints or EvolutionConstraints()
    n = len(g.agent_names)
    edge_weights = None
    if pool_guided and guidance is not None and getattr(guidance, "enabled", False):
        edge_weights = getattr(guidance, "edge_weights", None) or None

    g.spatial_edges = mutate_spatial_edges(
        n,
        list(g.spatial_edges),
        rng,
        edge_weights=edge_weights if pool_guided else None,
        max_edges=c.max_edges,
    )

    if structure_only:
        g.num_rounds = c.clamp_rounds(g.num_rounds)
        return repair_genotype(_maybe_sync_pool(g, pool), rng, constraints=c, agent_pool=pool)

    if n >= 2 and rng.random() < 0.12:
        i, j = rng.sample(range(n), 2)
        g.agent_names[i], g.agent_names[j] = g.agent_names[j], g.agent_names[i]
        if g.node_kwargs and len(g.node_kwargs) == n:
            g.node_kwargs[i], g.node_kwargs[j] = g.node_kwargs[j], g.node_kwargs[i]
        if len(g.agent_entry_ids) == n:
            g.agent_entry_ids[i], g.agent_entry_ids[j] = g.agent_entry_ids[j], g.agent_entry_ids[i]
        g.spatial_edges = remap_edges_after_vertex_swap(g.spatial_edges, i, j)

    if pool and len(pool.ids()) > 0 and rng.random() < 0.14:
        slot = rng.randrange(n)
        new_eid = rng.choice(pool.ids())
        ae = list(g.agent_entry_ids) if len(g.agent_entry_ids) == n else [pool.ids()[0]] * n
        ae[slot] = new_eid
        g.agent_entry_ids = ae
        _maybe_sync_pool_inplace(g, pool)

    if pool and len(g.agent_entry_ids) == n and rng.random() < 0.15:
        slot = rng.randrange(n)
        spec = pool.get(g.agent_entry_ids[slot])
        alts = (spec.mutation_space or {}).get("alt_roles") or []
        if alts and g.node_kwargs:
            role = rng.choice(alts)
            g.node_kwargs[slot] = dict(g.node_kwargs[slot])
            g.node_kwargs[slot]["role"] = role

    if rng.random() < 0.1:
        lo, hi = c.min_num_rounds, c.max_num_rounds
        g.num_rounds = rng.randint(lo, hi)

    if llm_name and rng.random() < 0.35:
        g = await _llm_mutate_prompt_async(g, llm_name, rng)

    g.num_rounds = c.clamp_rounds(g.num_rounds)
    return repair_genotype(_maybe_sync_pool(g, pool), rng, constraints=c, agent_pool=pool)


def mutate(
    genotype: Genotype,
    rng,
    pool: Optional[Any] = None,
    guidance: Optional[Any] = None,
    constraints: Optional[EvolutionConstraints] = None,
    structure_only: bool = False,
    pool_guided: bool = True,
) -> Genotype:
    """Synchronous fallback mutation."""
    g = genotype.clone()
    c = constraints or EvolutionConstraints()
    n = len(g.agent_names)
    edge_weights = None
    if pool_guided and guidance is not None and getattr(guidance, "enabled", False):
        edge_weights = getattr(guidance, "edge_weights", None) or None
    g.spatial_edges = mutate_spatial_edges(
        n,
        list(g.spatial_edges),
        rng,
        edge_weights=edge_weights if pool_guided else None,
        max_edges=c.max_edges,
    )
    g.num_rounds = c.clamp_rounds(g.num_rounds)
    return repair_genotype(_maybe_sync_pool(g, pool), rng, constraints=c, agent_pool=pool)


async def _llm_mutate_prompt_async(genotype: Genotype, llm_name: str, rng) -> Genotype:
    llm = LLMRegistry.get(llm_name)
    slot = rng.randrange(max(1, len(genotype.agent_names)))
    role = ""
    if genotype.node_kwargs and slot < len(genotype.node_kwargs):
        role = str(genotype.node_kwargs[slot].get("role", ""))
    prompt = (
        "You are evolving a multi-agent system for MMLU. "
        "Return strict JSON only with keys prompt_patch and role_patch. "
        "Keep the patch short and helpful.\n\n"
        f"agent_slot={slot}\nrole={role}\n"
        f"agent_entry_ids={genotype.agent_entry_ids}\n"
        f"spatial_edges={genotype.spatial_edges}\n"
        f"existing_prompt_overrides={genotype.prompt_overrides}\n"
    )
    raw = await llm.agen([
        Message(role="system", content="You are an LLM mutation operator. Return JSON only."),
        Message(role="user", content=prompt),
    ])
    data = _extract_json_object(str(raw))
    g = genotype.clone()
    g.prompt_overrides = dict(g.prompt_overrides or {})
    if isinstance(data, dict):
        patch = str(data.get("prompt_patch", "") or "").strip()
        role_patch = str(data.get("role_patch", "") or "").strip()
        if patch:
            g.prompt_overrides[f"agent_{slot}_hint"] = patch
        if role_patch:
            g.node_kwargs = list(g.node_kwargs or [{} for _ in range(len(g.agent_names))])
            while len(g.node_kwargs) < len(g.agent_names):
                g.node_kwargs.append({})
            g.node_kwargs[slot] = dict(g.node_kwargs[slot])
            g.node_kwargs[slot]["role"] = role_patch
    return g


def _maybe_sync_pool_inplace(g: Genotype, pool: Any) -> None:
    """Synchronize registry names and node defaults from agent entry IDs."""
    nk = g.node_kwargs or []
    while len(nk) < len(g.agent_names):
        nk.append({})
    g.node_kwargs = nk
    for i, eid in enumerate(g.agent_entry_ids):
        if i >= len(g.agent_names):
            break
        spec = pool.get(eid)
        g.agent_names[i] = spec.registry_name
        base = spec.node_kwargs()
        merged = dict(base)
        merged.update(g.node_kwargs[i])
        g.node_kwargs[i] = merged


def _maybe_sync_pool(g: Genotype, pool: Optional[Any]) -> Genotype:
    """Align a genotype with its agent pool when pool references are available."""
    if pool is None or len(g.agent_entry_ids) != len(g.agent_names):
        return g
    _maybe_sync_pool_inplace(g, pool)
    return g


def _swap_edge_segments(edges_a, edges_b, rng):
    """Exchange edge-list suffixes at random crossover points."""
    a = [tuple(edge) for edge in edges_a]
    b = [tuple(edge) for edge in edges_b]
    cut_a = rng.randint(0, len(a)) if a else 0
    cut_b = rng.randint(0, len(b)) if b else 0
    new_a = a[:cut_a] + b[cut_b:]
    new_b = b[:cut_b] + a[cut_a:]
    return new_a, new_b


def _repair_edges(n: int, edges):
    """Deduplicate edges, enforce a DAG, and fall back to a chain if empty."""
    unique = []
    seen = set()
    for edge in edges:
        a, b = int(edge[0]), int(edge[1])
        if a == b or a < 0 or b < 0 or a >= n or b >= n:
            continue
        if (a, b) in seen:
            continue
        seen.add((a, b))
        unique.append((a, b))
    while unique and not is_dag_edges(n, unique):
        unique.pop()
    return unique if unique else default_chain_edges(n)


def _extract_json_object(raw: str) -> Any:
    """Extract a JSON object from LLM output, or return an empty dictionary."""
    text = raw.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            return {}
    return {}
