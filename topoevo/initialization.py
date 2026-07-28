"""Cold and warm population initialization for topology evolution."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence

from topoevo.agent_pool import AgentPool
from topoevo.constraints import EvolutionConstraints
from topoevo.evolution.legality import repair_genotype
from topoevo.individual.individual import Genotype
from topoevo.individual.topology import Edge, default_chain_edges, random_dag_edges


def sample_agent_subset(pool: AgentPool, rng, size: int, constraints: EvolutionConstraints) -> List[str]:
    """Sample agent entry IDs without replacement under population constraints."""
    k = constraints.clamp_num_agents(size)
    ids = pool.ids()
    rng.shuffle(ids)
    return ids[: max(1, min(k, len(ids)))]


def sample_execution_policy(rng, constraints: EvolutionConstraints) -> tuple[int, int, int]:
    """Sample execution rounds, retry limits, and node timeouts."""
    num_rounds = rng.randint(constraints.min_num_rounds, constraints.max_num_rounds)
    max_tries = rng.randint(2, 4)
    max_time = rng.choice([4000, 6000, 8000])
    return num_rounds, max_tries, max_time


def sample_random_dag(n: int, rng, constraints: EvolutionConstraints, edge_prob: float = 0.35) -> List[Edge]:
    """Generate a random spatial DAG over ``n`` nodes."""
    mx = constraints.max_edges
    return random_dag_edges(n, rng, edge_prob=edge_prob, max_edges=mx)


def genotype_from_pool_subset(
    pool: AgentPool,
    rng,
    constraints: EvolutionConstraints,
    agent_count: Optional[int] = None,
    topology: str = "random_dag",
    decision_methods: Optional[List[str]] = None,
) -> Genotype:
    """Build a genotype from an agent subset, topology, decision method, and execution settings."""
    decision_methods = decision_methods or ["FinalRefer", "FinalDirect", "FinalMajorVote"]
    if agent_count is None:
        agent_count = rng.randint(constraints.min_agents, constraints.max_agents)
    entry_ids = sample_agent_subset(pool, rng, agent_count, constraints)
    specs = [pool.get(eid) for eid in entry_ids]
    agent_names = [s.registry_name for s in specs]
    node_kwargs = [s.node_kwargs() for s in specs]
    n = len(agent_names)
    if topology == "chain":
        edges: List[Edge] = default_chain_edges(n)
    else:
        edges = sample_random_dag(n, rng, constraints)
    nr, mt, mti = sample_execution_policy(rng, constraints)
    dm = rng.choice(decision_methods)
    return Genotype(
        agent_names=agent_names,
        agent_entry_ids=list(entry_ids),
        decision_method=dm,
        spatial_edges=edges,
        node_kwargs=node_kwargs,
        num_rounds=nr,
        max_tries=mt,
        max_time=mti,
    )


def cold_start_population(
    pool: AgentPool,
    rng,
    pop_size: int,
    constraints: EvolutionConstraints,
    topology_mode: str = "mixed",
) -> List[Genotype]:
    """Generate distinct cold-start individuals using chain, random-DAG, or mixed topologies."""
    pop: List[Genotype] = []
    for _ in range(pop_size):
        if topology_mode == "chain":
            top = "chain"
        elif topology_mode == "random_dag":
            top = "random_dag"
        else:
            top = rng.choice(["chain", "random_dag"])
        geno = genotype_from_pool_subset(pool, rng, constraints, topology=top)
        pop.append(repair_genotype(geno, rng, constraints=constraints, agent_pool=pool))
    return pop


def retrieve_similar_tasks_stub(task_text: str, k: int = 5) -> List[int]:
    """Placeholder for similarity-based historical index retrieval."""
    del task_text, k
    return []


def load_genotype_archive(path: str | Path) -> List[Genotype]:
    """Load genotypes from a JSON array or one-record-per-line JSONL archive."""
    p = Path(path)
    if not p.exists():
        return []
    out: List[Genotype] = []
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        for item in data:
            out.append(Genotype.from_dict(item))
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(Genotype.loads(line))
    return out


def select_top_k_genotypes(candidates: Sequence[Genotype], k: int, key=None) -> List[Genotype]:
    """Select and clone the top ``k`` archived genotypes."""
    if key is None:
        key = lambda _: 0
    ranked = sorted(range(len(candidates)), key=lambda i: key(candidates[i]), reverse=True)
    return [candidates[i].clone() for i in ranked[:k]]


def inject_and_fill(
    pool: AgentPool,
    rng,
    constraints: EvolutionConstraints,
    population_size: int,
    archive_path: str | Path | None,
    warm_k: int,
    topology_mode: str = "mixed",
) -> List[Genotype]:
    """Inject archived genotypes and fill the remaining population with cold starts."""
    injected: List[Genotype] = []
    if archive_path:
        arch = load_genotype_archive(archive_path)
        injected = [repair_genotype(g.clone(), rng, constraints=constraints, agent_pool=pool) for g in arch[:warm_k]]
    need = population_size - len(injected)
    if need <= 0:
        return injected[:population_size]
    rest = cold_start_population(pool, rng, need, constraints=constraints, topology_mode=topology_mode)
    return injected + rest


def hybrid_population(
    pool: AgentPool,
    rng,
    constraints: EvolutionConstraints,
    population_size: int,
    archive_path: str | Path | None,
    warm_k: int,
    topology_mode: str = "mixed",
) -> List[Genotype]:
    """Initialize a warm-start population from an archive plus random fill."""
    return inject_and_fill(pool, rng, constraints, population_size, archive_path, warm_k, topology_mode)


__all__ = [
    "cold_start_population",
    "genotype_from_pool_subset",
    "sample_agent_subset",
    "sample_execution_policy",
    "sample_random_dag",
    "hybrid_population",
    "inject_and_fill",
    "load_genotype_archive",
    "retrieve_similar_tasks_stub",
    "select_top_k_genotypes",
]
