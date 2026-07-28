"""LLM controller for directional evolution from topology and execution feedback."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from topoevo.constraints import EvolutionConstraints
from topoevo.evaluation import mean_accuracy_from_objectives, score_objectives
from topoevo.evolution.legality import repair_genotype
from topoevo.individual.individual import Genotype
from topoevo.individual.topology import default_chain_edges
from topoevo.llm.format import Message
from topoevo.llm.llm_registry import LLMRegistry
from topoevo.message_pool import MessagePool

CONTROL_ACTIONS = ("prompt_opt", "add_agent", "remove_agent", "modify_topology")


@dataclass
class ControlDecision:
    """Evolution action proposed by the controller for one offspring."""

    action: str
    source_index: int
    target_slot: Optional[int] = None
    prompt_patch: str = ""
    role_patch: str = ""
    add_agent_entry_id: str = ""
    remove_slot: Optional[int] = None
    add_edges: List[tuple[int, int]] | None = None
    remove_edges: List[tuple[int, int]] | None = None
    reason: str = ""


async def build_directional_offspring(
    population: Sequence[Genotype],
    objectives: Sequence[Sequence[float]],
    rng,
    *,
    count: int,
    agent_pool: Any = None,
    constraints: Optional[EvolutionConstraints] = None,
    message_pool: Optional[MessagePool] = None,
    llm_name: str = "deepseek-chat",
) -> List[Genotype]:
    """Generate a small number of controller-guided offspring."""
    if not population or count <= 0:
        return []
    c = constraints or EvolutionConstraints()
    task_count = _infer_task_count(objectives)
    ranked = sorted(range(len(population)), key=lambda i: score_objectives(objectives[i], task_count), reverse=True)
    seeds = ranked[: max(1, min(4, len(ranked)))]
    llm = LLMRegistry.get(llm_name)
    out: List[Genotype] = []
    for child_idx in range(count):
        decision = await decide_action_with_llm(
            llm,
            population,
            objectives,
            seeds,
            child_idx,
            agent_pool=agent_pool,
            message_pool=message_pool,
            constraints=c,
        )
        print(
            "[controller] "
            f"child={child_idx} action={decision.action} source_index={decision.source_index} "
            f"target_slot={decision.target_slot} add_agent={decision.add_agent_entry_id or '-'} "
            f"remove_slot={decision.remove_slot} reason={decision.reason}",
            flush=True,
        )
        source_idx = decision.source_index if 0 <= decision.source_index < len(population) else seeds[0]
        base = population[source_idx]
        child = apply_control_action(base, decision, rng, agent_pool=agent_pool, constraints=c)
        child = repair_genotype(child, rng, constraints=c, agent_pool=agent_pool)
        out.append(child)
    return out


async def decide_action_with_llm(
    llm,
    population: Sequence[Genotype],
    objectives: Sequence[Sequence[float]],
    seed_indices: Sequence[int],
    child_index: int,
    *,
    agent_pool: Any = None,
    message_pool: Optional[MessagePool] = None,
    constraints: Optional[EvolutionConstraints] = None,
) -> ControlDecision:
    """Ask the LLM how to evolve one offspring from recent results."""
    c = constraints or EvolutionConstraints()
    task_count = _infer_task_count(objectives)
    prompt = _build_controller_prompt(
        population,
        objectives,
        seed_indices,
        child_index,
        agent_pool=agent_pool,
        message_pool=message_pool,
        task_count=task_count,
        constraints=c,
    )
    raw = await llm.agen(
        [
            Message(
                role="system",
                content=(
                    "You are an evolutionary controller for a multi-agent system. "
                    "Decide exactly one evolution action for the current control child. "
                    "Return strict JSON only."
                ),
            ),
            Message(role="user", content=prompt),
        ]
    )
    return _parse_control_decision(str(raw), seed_indices, population)


def apply_control_action(
    genotype: Genotype,
    decision: ControlDecision,
    rng,
    *,
    agent_pool: Any = None,
    constraints: Optional[EvolutionConstraints] = None,
) -> Genotype:
    """Apply a controller decision to a genotype."""
    c = constraints or EvolutionConstraints()
    if decision.action == "add_agent":
        return _add_agent(genotype, decision, rng, agent_pool=agent_pool, constraints=c)
    if decision.action == "remove_agent":
        return _remove_agent(genotype, decision, constraints=c)
    if decision.action == "modify_topology":
        return _modify_topology(genotype, decision)
    return _optimize_prompt(genotype, decision)


def _build_controller_prompt(
    population: Sequence[Genotype],
    objectives: Sequence[Sequence[float]],
    seed_indices: Sequence[int],
    child_index: int,
    *,
    agent_pool: Any = None,
    message_pool: Optional[MessagePool] = None,
    task_count: int,
    constraints: EvolutionConstraints,
) -> str:
    pool_ids = agent_pool.ids() if agent_pool is not None else []
    recent_entries = []
    if message_pool is not None:
        recent_entries = message_pool.execution.recent(24)
    summary = []
    for idx in seed_indices:
        geno = population[idx]
        obj = objectives[idx]
        summary.append(
            {
                "source_index": idx,
                "mean_acc": mean_accuracy_from_objectives(obj, task_count),
                "objectives": list(obj),
                "n_agents": len(geno.agent_names),
                "agent_entry_ids": list(geno.agent_entry_ids),
                "node_roles": [dict(kw) for kw in (geno.node_kwargs or [])],
                "spatial_edges": [list(edge) for edge in geno.spatial_edges],
                "prompt_overrides": dict(geno.prompt_overrides or {}),
            }
        )
    trace_rows = []
    for entry in recent_entries:
        meta = entry.get("meta", {}) or {}
        trace_rows.append(
            {
                "task_id": entry.get("task_id"),
                "generation": meta.get("generation"),
                "genotype_index": meta.get("genotype_index"),
                "task_index": meta.get("task_index"),
                "correct": meta.get("correct"),
                "pred": meta.get("pred"),
                "gold": meta.get("gold"),
            }
        )
    schema = {
        "action": "prompt_opt | add_agent | remove_agent | modify_topology",
        "source_index": "choose from listed source_index",
        "target_slot": "optional integer",
        "prompt_patch": "optional string",
        "role_patch": "optional string",
        "add_agent_entry_id": "optional string from available_agent_pool_ids",
        "remove_slot": "optional integer",
        "add_edges": "optional list of [from,to]",
        "remove_edges": "optional list of [from,to]",
        "reason": "short reason",
    }
    payload = {
        "control_child_index": child_index,
        "task_count": task_count,
        "constraints": {
            "min_agents": constraints.min_agents,
            "max_agents": constraints.max_agents,
            "max_edges": constraints.max_edges,
        },
        "available_agent_pool_ids": pool_ids,
        "top_seed_summaries": summary,
        "recent_execution_summary": trace_rows,
        "json_schema": schema,
    }
    return (
        "Decide how to evolve one control offspring for the next generation.\n"
        "Use only one action. Prefer prompt_opt when the structure looks mostly sound; "
        "use add/remove_agent or modify_topology when topology or specialization is the main issue.\n"
        "Before making topology-only changes, check whether one or more agents appear corrupted, poisoned, "
        "systematically misleading, or biased toward defending weak reasoning and attacking strong evidence. "
        "If so, prioritize repairing that behavior first via prompt_opt and/or role_patch, and consider "
        "replacing or removing the suspicious agent when prompt repair is unlikely to be enough.\n"
        "Treat repeated patterns such as unsupported but confident answers, defending weak options, casting doubt "
        "on stronger evidence without justification, broken calculations, or systematically misleading summaries "
        "as warning signs of a poisoned prompt or poisoned role behavior.\n"
        "Evidence from validation suggests adding code/programmatic reasoning agents can substantially improve MAS accuracy; "
        "consider mmlu_coder especially for calculation, statistics, physics, and computer-science tasks.\n"
        "For code-generation tasks, place higher value on agents and topologies that reliably produce complete, executable code "
        "implementations, not just analysis, review comments, or partial plans.\n"
        "Return strict JSON with exactly the schema below.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _parse_control_decision(raw: str, seed_indices: Sequence[int], population: Sequence[Genotype]) -> ControlDecision:
    """Parse the LLM JSON response into an executable control decision."""
    data = _extract_json_object(raw)
    if not isinstance(data, dict):
        return ControlDecision(action="modify_topology", source_index=seed_indices[0], reason="fallback_invalid_json")
    action = str(data.get("action", "modify_topology")).strip()
    if action not in CONTROL_ACTIONS:
        action = "modify_topology"
    source_index = int(data.get("source_index", seed_indices[0]))
    if source_index not in seed_indices:
        source_index = seed_indices[0]
    target_slot = _safe_int(data.get("target_slot"))
    remove_slot = _safe_int(data.get("remove_slot"))
    prompt_patch = str(data.get("prompt_patch", "") or "")
    role_patch = str(data.get("role_patch", "") or "")
    add_agent_entry_id = str(data.get("add_agent_entry_id", "") or "")
    add_edges = _normalize_edges_payload(data.get("add_edges"))
    remove_edges = _normalize_edges_payload(data.get("remove_edges"))
    reason = str(data.get("reason", "") or "")
    geno = population[source_index]
    if target_slot is not None and not (0 <= target_slot < len(geno.agent_names)):
        target_slot = None
    if remove_slot is not None and not (0 <= remove_slot < len(geno.agent_names)):
        remove_slot = None
    return ControlDecision(
        action=action,
        source_index=source_index,
        target_slot=target_slot,
        prompt_patch=prompt_patch,
        role_patch=role_patch,
        add_agent_entry_id=add_agent_entry_id,
        remove_slot=remove_slot,
        add_edges=add_edges,
        remove_edges=remove_edges,
        reason=reason,
    )


def _optimize_prompt(genotype: Genotype, decision: ControlDecision) -> Genotype:
    """Apply a prompt or role patch to the target agent slot."""
    g = genotype.clone()
    slot = decision.target_slot if decision.target_slot is not None else 0
    g.prompt_overrides = dict(g.prompt_overrides or {})
    if decision.prompt_patch:
        g.prompt_overrides[f"agent_{slot}_hint"] = decision.prompt_patch
    if decision.role_patch:
        g.node_kwargs = list(g.node_kwargs or [{} for _ in range(len(g.agent_names))])
        while len(g.node_kwargs) < len(g.agent_names):
            g.node_kwargs.append({})
        g.node_kwargs[slot] = dict(g.node_kwargs[slot])
        g.node_kwargs[slot]["role"] = decision.role_patch
    return g


def _add_agent(
    genotype: Genotype,
    decision: ControlDecision,
    rng,
    *,
    agent_pool: Any = None,
    constraints: EvolutionConstraints,
) -> Genotype:
    """Append an agent node when the configured limit permits it."""
    g = genotype.clone()
    if len(g.agent_names) >= constraints.max_agents or agent_pool is None or not agent_pool.ids():
        return g
    entry_id = decision.add_agent_entry_id if decision.add_agent_entry_id in agent_pool.ids() else agent_pool.ids()[0]
    spec = agent_pool.get(entry_id)
    g.agent_names.append(spec.registry_name)
    g.agent_entry_ids = list(g.agent_entry_ids or [])
    g.agent_entry_ids.append(entry_id)
    g.node_kwargs = list(g.node_kwargs or [])
    node_kw = spec.node_kwargs()
    if decision.role_patch:
        node_kw["role"] = decision.role_patch
    g.node_kwargs.append(node_kw)
    n = len(g.agent_names)
    edges = list(g.spatial_edges or default_chain_edges(n - 1))
    for edge in decision.add_edges or []:
        if edge[0] < n and edge[1] < n and edge[0] != edge[1]:
            edges.append(edge)
    if not decision.add_edges and n >= 2:
        edges.append((n - 2, n - 1))
    g.spatial_edges = _normalize_edges(n, edges)
    return g


def _remove_agent(genotype: Genotype, decision: ControlDecision, *, constraints: EvolutionConstraints) -> Genotype:
    """Remove an agent slot and remap the remaining nodes and edges."""
    g = genotype.clone()
    n = len(g.agent_names)
    drop = decision.remove_slot if decision.remove_slot is not None else (n - 1)
    if n <= constraints.min_agents or drop < 0 or drop >= n:
        return g
    g.agent_names = [name for i, name in enumerate(g.agent_names) if i != drop]
    if g.agent_entry_ids:
        g.agent_entry_ids = [eid for i, eid in enumerate(g.agent_entry_ids) if i != drop]
    if g.node_kwargs:
        g.node_kwargs = [kw for i, kw in enumerate(g.node_kwargs) if i != drop]
    remap: Dict[int, int] = {}
    new_idx = 0
    for old_idx in range(n):
        if old_idx == drop:
            continue
        remap[old_idx] = new_idx
        new_idx += 1
    new_edges = []
    for a, b in g.spatial_edges:
        if a == drop or b == drop:
            continue
        new_edges.append((remap[a], remap[b]))
    g.spatial_edges = _normalize_edges(len(g.agent_names), new_edges)
    return g


def _modify_topology(genotype: Genotype, decision: ControlDecision) -> Genotype:
    """Modify topology edges according to a controller action."""
    g = genotype.clone()
    remove_set = set(tuple(edge) for edge in (decision.remove_edges or []))
    edges = [tuple(edge) for edge in g.spatial_edges if tuple(edge) not in remove_set]
    for edge in decision.add_edges or []:
        edges.append(tuple(edge))
    g.spatial_edges = _normalize_edges(len(g.agent_names), edges)
    return g


def _normalize_edges(n: int, edges: Sequence[tuple[int, int]]) -> List[tuple[int, int]]:
    """Remove invalid or duplicate edges and fall back to a chain if empty."""
    unique: List[tuple[int, int]] = []
    seen = set()
    for edge in edges:
        a, b = int(edge[0]), int(edge[1])
        if a == b or a < 0 or b < 0 or a >= n or b >= n:
            continue
        if (a, b) in seen:
            continue
        seen.add((a, b))
        unique.append((a, b))
    if unique:
        return unique
    return default_chain_edges(n)


def _extract_json_object(raw: str) -> Any:
    """Extract a JSON object from a controller response or code block."""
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


def _safe_int(value: Any) -> Optional[int]:
    """Convert an optional field to an integer, returning ``None`` on failure."""
    try:
        if value is None or value == "":
            return None
        return int(value)
    except Exception:
        return None


def _normalize_edges_payload(value: Any) -> List[tuple[int, int]]:
    """Normalize a JSON edge list into ``(source, target)`` tuples."""
    if not isinstance(value, list):
        return []
    out: List[tuple[int, int]] = []
    for edge in value:
        if isinstance(edge, (list, tuple)) and len(edge) == 2:
            try:
                out.append((int(edge[0]), int(edge[1])))
            except Exception:
                continue
    return out


def _infer_task_count(objectives: Sequence[Sequence[float]]) -> int:
    """Infer the task count from the objective-vector width."""
    if not objectives:
        return 0
    width = len(objectives[0])
    if width <= 2:
        return max(0, width)
    return width - 2
