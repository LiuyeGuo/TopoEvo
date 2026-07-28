"""Save best individuals, Pareto fronts, retained topologies, and statistics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from topoevo.evaluation import score_objectives, summarize_objectives
from topoevo.evolution.selection import crowding_distance, nondominated_indices
from topoevo.individual.individual import Genotype


def save_run_outputs(
    out_dir: str | Path,
    population: Sequence[Genotype],
    objectives: Sequence[Sequence[float]],
    extra_stats: dict | None = None,
) -> None:
    """Write the best genotype, non-dominated records, and summary statistics."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    task_count = _infer_task_count(objectives)
    best_i = max(range(len(objectives)), key=lambda i: score_objectives(objectives[i], task_count))
    best = population[best_i]
    (d / "best_genotype.json").write_text(best.dumps(), encoding="utf-8")

    front = nondominated_indices(list(objectives))
    pareto = [population[i].to_dict() for i in front]
    (d / "pareto_genotypes.json").write_text(json.dumps(pareto, ensure_ascii=False, indent=2), encoding="utf-8")
    pareto_records = [
        _record_for_index(i, population[i], objectives[i], task_count)
        for i in front
    ]
    (d / "pareto_records.json").write_text(json.dumps(pareto_records, ensure_ascii=False, indent=2), encoding="utf-8")

    task_elite_indices = _select_task_elites_from_front(population, objectives, front, task_count)
    task_elites = [
        {
            **_record_for_index(i, population[i], objectives[i], task_count),
            "task_offset": task_i,
        }
        for task_i, i in task_elite_indices
    ]
    (d / "task_elites.json").write_text(json.dumps(task_elites, ensure_ascii=False, indent=2), encoding="utf-8")
    retained_records = _retained_topology_records(
        population,
        objectives,
        front,
        task_elite_indices,
        task_count,
    )
    (d / "retained_topology_records.json").write_text(
        json.dumps(retained_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    stats = {
        "best_index": best_i,
        "best_objectives": list(objectives[best_i]),
        "best_summary": summarize_objectives(objectives[best_i], task_count),
        "pareto_size": len(front),
        "task_elite_size": len({i for _, i in task_elite_indices}),
        "retained_topology_size": len(retained_records),
        "population_size": len(population),
        "task_count": task_count,
    }
    if extra_stats:
        stats.update(extra_stats)
    (d / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def save_generation_checkpoint(
    checkpoint_dir: str | Path,
    generation: int,
    population: Sequence[Genotype],
    objectives: Sequence[Sequence[float]],
) -> None:
    """Save a checkpoint snapshot for one generation."""
    d = Path(checkpoint_dir) / f"gen_{generation:05d}"
    save_run_outputs(d, population, objectives, extra_stats={"generation": generation})


def _infer_task_count(objectives: Sequence[Sequence[float]]) -> int:
    """Recover the task count from the objective-vector width."""
    if not objectives:
        return 0
    width = len(objectives[0])
    if width <= 2:
        return max(0, width)
    return width - 2


def _record_for_index(index: int, genotype: Genotype, objective: Sequence[float], task_count: int) -> dict:
    return {
        "index": index,
        "genotype": genotype.to_dict(),
        "objectives": list(objective),
        "task_hits": list(objective[:task_count]),
        "cost_objectives": list(objective[task_count:]),
        "summary": summarize_objectives(objective, task_count),
    }


def _retained_topology_records(
    population: Sequence[Genotype],
    objectives: Sequence[Sequence[float]],
    front: Sequence[int],
    task_elite_indices: Sequence[tuple[int, int]],
    task_count: int,
) -> list[dict]:
    retained: list[dict] = []
    seen: set[str] = set()

    def add(index: int, source_kind: str, task_offset: int | None = None) -> None:
        sig = _genotype_signature(population[index])
        if sig in seen:
            return
        seen.add(sig)
        record = {
            **_record_for_index(index, population[index], objectives[index], task_count),
            "source_kind": source_kind,
        }
        if task_offset is not None:
            record["task_offset"] = task_offset
        retained.append(record)

    for task_offset, index in task_elite_indices:
        if sum(1 for row in retained if row.get("source_kind") == "task_elite") >= 4:
            break
        add(index, "task_elite", task_offset)

    ranked = sorted(
        range(len(objectives)),
        key=lambda idx: score_objectives(objectives[idx], task_count),
        reverse=True,
    )
    for index in ranked:
        if sum(1 for row in retained if row.get("source_kind") == "best") >= 4:
            break
        add(index, "best")

    diverse_front = _select_pareto_diverse_indices(population, objectives, front, task_count, limit=4)
    for index in diverse_front:
        if sum(1 for row in retained if row.get("source_kind") == "pareto_diverse") >= 4:
            break
        add(index, "pareto_diverse")

    return retained


def _genotype_signature(genotype: Genotype) -> str:
    return json.dumps(genotype.to_dict(), sort_keys=True, ensure_ascii=False)


def _select_pareto_diverse_indices(
    population: Sequence[Genotype],
    objectives: Sequence[Sequence[float]],
    front: Sequence[int],
    task_count: int,
    *,
    limit: int,
) -> list[int]:
    if limit <= 0:
        return []
    candidates = list(front) if front else list(range(len(population)))
    if not candidates:
        return []
    crowd = crowding_distance(candidates, objectives)
    return sorted(
        candidates,
        key=lambda idx: (
            crowd.get(idx, 0.0),
            score_objectives(objectives[idx], task_count),
        ),
        reverse=True,
    )[:limit]


def _select_task_elites_from_front(
    population: Sequence[Genotype],
    objectives: Sequence[Sequence[float]],
    front: Sequence[int],
    task_count: int,
) -> list[tuple[int, int]]:
    if not population or not objectives or task_count <= 0:
        return []
    candidates = list(front) if front else list(range(len(population)))
    out: list[tuple[int, int]] = []
    selected = set()
    has_two_agent = False
    for task_i in range(task_count):
        ordered = sorted(
            candidates,
            key=lambda idx: _task_elite_key(population[idx], objectives[idx], task_i, task_count),
            reverse=True,
        )
        pick = None
        for idx in ordered:
            is_two = len(population[idx].agent_names) <= 2
            if is_two and has_two_agent:
                continue
            pick = idx
            break
        if pick is None:
            continue
        out.append((task_i, pick))
        if pick not in selected and len(population[pick].agent_names) <= 2:
            has_two_agent = True
        selected.add(pick)
    return out


def _task_elite_key(genotype: Genotype, objective: Sequence[float], task_i: int, task_count: int) -> tuple[float, float, float, float, float]:
    task_hit = float(objective[task_i]) if task_i < len(objective) else 0.0
    mean_acc = sum(float(x) for x in objective[:task_count]) / task_count if task_count else 0.0
    non_two_agent = 1.0 if len(genotype.agent_names) > 2 else 0.0
    cost = float(objective[task_count]) if len(objective) > task_count else 0.0
    edges = float(objective[task_count + 1]) if len(objective) > task_count + 1 else 0.0
    return task_hit, mean_acc, non_two_agent, cost, edges
