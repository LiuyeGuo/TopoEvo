"""Evolution loop supporting standard and controller-guided offspring generation."""
from __future__ import annotations

from typing import Any, Awaitable, Callable, List, Optional, Sequence, Tuple

from topoevo.constraints import EvolutionConstraints
from topoevo.evaluation import mean_accuracy_from_objectives, score_objectives, summarize_objectives
from topoevo.evolution.controller import build_directional_offspring
from topoevo.evolution.output import save_generation_checkpoint
from topoevo.evolution import selection, variation
from topoevo.individual.individual import Genotype
from topoevo.message_pool import EvolutionGuidance, MessagePool, summarize_for_guidance
from topoevo.utils.progress import ProgressBar

EvaluateFn = Callable[[Sequence[Genotype], int], Awaitable[List[List[float]]]]


async def run_generations(
    population: List[Genotype],
    evaluate: EvaluateFn,
    generations: int,
    rng,
    pool: Optional[MessagePool] = None,
    *,
    agent_pool: Any = None,
    constraints: Optional[EvolutionConstraints] = None,
    selection_mode: str = "pareto",
    elite: bool = True,
    pool_guided: bool = True,
    structure_only: bool = False,
    evolution_mode: str = "standard",
    top_k: int = 4,
    regular_offspring: int = 8,
    control_offspring: int = 4,
    best_offspring: int = 4,
    llm_name: str = "deepseek-chat",
    record_every: int = 10,
    checkpoint_dir: str | None = None,
) -> Tuple[List[Genotype], List[List[float]]]:
    """Run the configured number of standard or controller-guided generations."""
    pop = list(population)
    origin_labels: List[str] = ["init" for _ in pop]
    objs: List[List[float]] = []
    c = constraints or EvolutionConstraints()
    gen_bar = ProgressBar("evolution", generations) if generations > 0 else None
    for g in range(generations):
        print(f"[generation {g + 1}/{generations}] start", flush=True)
        if gen_bar:
            gen_bar.render(g)
        objs = await evaluate(pop, g)
        task_count = _infer_task_count(objs)
        _log_population_origins(g, pop, objs, origin_labels, task_count)
        if objs:
            best_i = max(range(len(objs)), key=lambda i: score_objectives(objs[i], task_count))
            summary = summarize_objectives(objs[best_i], task_count)
            print(
                f"[generation {g + 1}/{generations}] evaluation summary: "
                f"best_mean_acc={summary['mean_acc']:.4f}, "
                f"best_mean_cost={summary['mean_api_cost']:.6f}, "
                f"best_mean_edges={summary['mean_num_edges']:.2f}"
                ,
                flush=True,
            )
        if pool:
            mean_acc = sum(mean_accuracy_from_objectives(o, task_count) for o in objs) / len(objs)
            pool.evolution.record_generation(g, {"mean_acc": mean_acc})
        if checkpoint_dir and record_every > 0 and (g + 1) % record_every == 0:
            save_generation_checkpoint(checkpoint_dir, g, pop, objs)
            print(
                f"[generation {g + 1}/{generations}] checkpoint saved: gen_{g:05d}",
                flush=True,
            )
        guidance: EvolutionGuidance = EvolutionGuidance(enabled=False)
        if pool and pool_guided:
            guidance = summarize_for_guidance(pool, pop, objs, g)
            print(
                f"[generation {g + 1}/{generations}] guidance ready: "
                f"edge_biases={len(guidance.edge_weights)}, fault_slots={len(guidance.fault_slots)}",
                flush=True,
            )

        best_i = max(range(len(objs)), key=lambda i: score_objectives(objs[i], task_count))
        elite_geno = pop[best_i].clone()
        print(
            f"[generation {g + 1}/{generations}] building offspring: "
            f"mode={evolution_mode}, elite={'on' if elite else 'off'}",
            flush=True,
        )

        if evolution_mode == "with_control":
            next_pop, next_origin_labels = await _build_with_control_population(
                pop,
                objs,
                rng,
                agent_pool=agent_pool,
                guidance=guidance,
                constraints=c,
                selection_mode=selection_mode,
                top_k=top_k,
                target_size=len(pop),
                regular_offspring=regular_offspring,
                control_offspring=control_offspring,
                best_offspring=best_offspring,
                structure_only=structure_only,
                pool_guided=pool_guided,
                message_pool=pool,
                llm_name=llm_name,
                generation_index=g + 1,
                generation_total=generations,
            )
        else:
            next_pop = await _build_standard_population(
                pop,
                objs,
                rng,
                agent_pool=agent_pool,
                guidance=guidance,
                constraints=c,
                selection_mode=selection_mode,
                target_size=len(pop),
                structure_only=structure_only,
                pool_guided=pool_guided,
                llm_name=llm_name,
                generation_index=g + 1,
                generation_total=generations,
            )
            next_origin_labels = ["standard_offspring" for _ in next_pop]

        if elite and next_pop and evolution_mode != "with_control":
            slot = rng.randrange(len(next_pop))
            next_pop[slot] = elite_geno
            next_origin_labels[slot] = f"elite_clone:{best_i}"
        pop = next_pop
        origin_labels = next_origin_labels
        print(f"[generation {g + 1}/{generations}] offspring built: {len(pop)} individuals", flush=True)

    objs = await evaluate(pop, generations)
    task_count = _infer_task_count(objs)
    _log_population_origins(generations, pop, objs, origin_labels, task_count)
    best_idx = max(range(len(objs)), key=lambda i: score_objectives(objs[i], task_count))
    if objs:
        final_summary = summarize_objectives(objs[best_idx], task_count)
        print(
            f"[final evaluation] best_mean_acc={final_summary['mean_acc']:.4f}, "
            f"best_mean_cost={final_summary['mean_api_cost']:.6f}, "
            f"best_mean_edges={final_summary['mean_num_edges']:.2f}"
            ,
            flush=True,
        )
    if pool:
        pool.evolution.record_generation(
            generations,
            {"best_acc": mean_accuracy_from_objectives(objs[best_idx], task_count)},
        )
    if checkpoint_dir and record_every > 0 and generations > 0 and generations % record_every != 0:
        save_generation_checkpoint(checkpoint_dir, generations, pop, objs)
    if gen_bar:
        gen_bar.render(generations, done=True)
    return pop, objs


async def _build_standard_population(
    pop: Sequence[Genotype],
    objs: Sequence[Sequence[float]],
    rng,
    *,
    agent_pool: Any,
    guidance: EvolutionGuidance,
    constraints: EvolutionConstraints,
    selection_mode: str,
    target_size: int,
    structure_only: bool,
    pool_guided: bool,
    llm_name: str,
    generation_index: int,
    generation_total: int,
) -> List[Genotype]:
    next_pop: List[Genotype] = []
    pick = selection.select_pair_nsga2 if selection_mode == "pareto" else selection.select_pair
    while len(next_pop) < target_size:
        i, j = pick(objs, rng)
        child = variation.crossover(pop[i], pop[j], rng)
        child = await variation.mutate_async(
            child,
            rng,
            pool=agent_pool,
            guidance=guidance,
            constraints=constraints,
            structure_only=structure_only,
            pool_guided=pool_guided,
            llm_name=llm_name,
        )
        next_pop.append(child)
        print(
            f"[generation {generation_index}/{generation_total}] offspring progress: "
            f"{len(next_pop)}/{target_size} built (parents={i},{j})",
            flush=True,
        )
    return next_pop


async def _build_with_control_population(
    pop: Sequence[Genotype],
    objs: Sequence[Sequence[float]],
    rng,
    *,
    agent_pool: Any,
    guidance: EvolutionGuidance,
    constraints: EvolutionConstraints,
    selection_mode: str,
    top_k: int,
    target_size: int,
    regular_offspring: int,
    control_offspring: int,
    best_offspring: int,
    structure_only: bool,
    pool_guided: bool,
    message_pool: Optional[MessagePool],
    llm_name: str,
    generation_index: int,
    generation_total: int,
) -> Tuple[List[Genotype], List[str]]:
    task_count = _infer_task_count(objs)
    task_elites = _select_task_elites(pop, objs, task_count)[: min(4, target_size)]
    task_elite_indices = list(task_elites)
    best_indices = _select_best_indices(
        pop,
        objs,
        task_count,
        limit=min(max(0, best_offspring), target_size),
        exclude=task_elite_indices,
    )
    parent_pool = selection.top_k_indices(objs, min(top_k, len(pop)))
    if not parent_pool:
        parent_pool = list(range(len(pop)))
    parent_pool = _ordered_unique(task_elite_indices + best_indices + list(parent_pool))
    preserved_indices = _ordered_unique(task_elite_indices + best_indices)[:target_size]
    next_pop: List[Genotype] = [pop[i].clone() for i in preserved_indices]
    origin_labels: List[str] = [
        f"task_elite:{i}" if i in task_elite_indices else f"best:{i}"
        for i in preserved_indices
    ]
    control_target = min(max(0, control_offspring), max(0, target_size - len(next_pop)))
    regular_target = min(
        max(0, regular_offspring),
        max(0, target_size - len(next_pop) - control_target),
    )
    regular_built = 0
    print(
        f"[generation {generation_index}/{generation_total}] task elites preserved: "
        f"{len(task_elite_indices)}",
        flush=True,
    )
    print(
        f"[generation {generation_index}/{generation_total}] best-average preserved: "
        f"{len(best_indices)}",
        flush=True,
    )

    while regular_built < regular_target and len(next_pop) < target_size - control_target:
        i, j = _pick_from_top_pool(parent_pool, objs, rng, selection_mode)
        if rng.random() < 0.5:
            child = pop[i].clone()
            child = await variation.mutate_async(
                child,
                rng,
                pool=agent_pool,
                guidance=guidance,
                constraints=constraints,
                structure_only=structure_only,
                pool_guided=pool_guided,
                llm_name=llm_name,
            )
        else:
            child_a, child_b = variation.crossover_pair(pop[i], pop[j], rng)
            child = child_a if rng.random() < 0.5 else child_b
        next_pop.append(child)
        origin_labels.append(f"regular:{i},{j}")
        regular_built += 1
        print(
            f"[generation {generation_index}/{generation_total}] regular offspring progress: "
            f"{regular_built}/{regular_target} built",
            flush=True,
        )

    if control_target > 0:
        control_children = await build_directional_offspring(
            [pop[i] for i in parent_pool],
            [objs[i] for i in parent_pool],
            rng,
            count=control_target,
            agent_pool=agent_pool,
            constraints=constraints,
            message_pool=message_pool,
            llm_name=llm_name,
        )
        for child_idx, child in enumerate(control_children[:control_target]):
            next_pop.append(child)
            origin_labels.append(f"control:{child_idx}")
        print(
            f"[generation {generation_index}/{generation_total}] control offspring added: "
            f"{min(len(control_children), control_target)}/{control_target}",
            flush=True,
        )

    while len(next_pop) < target_size:
        i, j = _pick_from_top_pool(parent_pool, objs, rng, selection_mode)
        child_a, child_b = variation.crossover_pair(pop[i], pop[j], rng)
        for child in (child_a, child_b):
            child = await variation.mutate_async(
                child,
                rng,
                pool=agent_pool,
                guidance=guidance,
                constraints=constraints,
                structure_only=structure_only,
                pool_guided=pool_guided,
                llm_name=llm_name,
            )
            next_pop.append(child)
            origin_labels.append(f"regular_fill:{i},{j}")
            print(
                f"[generation {generation_index}/{generation_total}] final fill progress: "
                f"{len(next_pop)}/{target_size}",
                flush=True,
            )
            if len(next_pop) >= target_size:
                break
    print(
        f"[generation {generation_index}/{generation_total}] offspring composition: "
        f"task_elites={len(task_elite_indices)}, best={len(best_indices)}, "
        f"regular={regular_built}, control={min(control_target, len([x for x in origin_labels if x.startswith('control:')]))}, "
        f"fill={len([x for x in origin_labels if x.startswith('regular_fill:')])}",
        flush=True,
    )
    for slot, label in enumerate(origin_labels[:target_size]):
        print(
            f"[generation {generation_index}/{generation_total}] next individual {slot:02d}: origin={label}",
            flush=True,
        )
    return next_pop[:target_size], origin_labels[:target_size]


def _select_task_elites(
    pop: Sequence[Genotype],
    objs: Sequence[Sequence[float]],
    task_count: int,
) -> List[int]:
    """Pick one Pareto-front representative per task, with at most one 2-agent elite."""
    if not pop or not objs or task_count <= 0:
        return []
    front = selection.nondominated_indices(objs)
    if not front:
        front = list(range(len(pop)))
    selected: List[int] = []
    selected_set = set()
    has_two_agent = False
    for task_i in range(task_count):
        ordered = sorted(
            front,
            key=lambda idx: _task_elite_key(pop[idx], objs[idx], task_i, task_count),
            reverse=True,
        )
        pick = None
        for idx in ordered:
            is_two = len(pop[idx].agent_names) <= 2
            if is_two and has_two_agent:
                continue
            pick = idx
            break
        if pick is None or pick in selected_set:
            continue
        selected.append(pick)
        selected_set.add(pick)
        if len(pop[pick].agent_names) <= 2:
            has_two_agent = True
    return selected


def _select_best_indices(
    pop: Sequence[Genotype],
    objs: Sequence[Sequence[float]],
    task_count: int,
    *,
    limit: int,
    exclude: Sequence[int],
) -> List[int]:
    """Pick top mean/score performers, excluding already-preserved task elites."""
    del pop
    if limit <= 0 or not objs:
        return []
    excluded = set(exclude)
    ranked = sorted(
        (idx for idx in range(len(objs)) if idx not in excluded),
        key=lambda idx: score_objectives(objs[idx], task_count),
        reverse=True,
    )
    return ranked[:limit]


def _log_population_origins(
    generation: int,
    pop: Sequence[Genotype],
    objs: Sequence[Sequence[float]],
    origin_labels: Sequence[str],
    task_count: int,
) -> None:
    """Print compact per-individual origin/effect summaries for controller tracking."""
    if not pop or not objs:
        return
    for idx, obj in enumerate(objs):
        label = origin_labels[idx] if idx < len(origin_labels) else "unknown"
        summary = summarize_objectives(obj, task_count)
        print(
            f"[generation {generation}] origin individual {idx:02d}: "
            f"origin={label} mean_acc={summary['mean_acc']:.4f} "
            f"mean_cost={summary['mean_api_cost']:.6f} "
            f"agents={list(pop[idx].agent_entry_ids)}",
            flush=True,
        )


def _task_elite_key(genotype: Genotype, obj: Sequence[float], task_i: int, task_count: int) -> Tuple[float, float, float, float, float]:
    task_hit = float(obj[task_i]) if task_i < len(obj) else 0.0
    mean_acc = mean_accuracy_from_objectives(obj, task_count)
    non_two_agent = 1.0 if len(genotype.agent_names) > 2 else 0.0
    cost = float(obj[task_count]) if len(obj) > task_count else 0.0
    edges = float(obj[task_count + 1]) if len(obj) > task_count + 1 else 0.0
    return task_hit, mean_acc, non_two_agent, cost, edges


def _ordered_unique(values: Sequence[int]) -> List[int]:
    out: List[int] = []
    seen = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _pick_from_top_pool(
    parent_pool: Sequence[int],
    objs: Sequence[Sequence[float]],
    rng,
    selection_mode: str,
) -> Tuple[int, int]:
    """Select a parent pair only from the top-k parent pool."""
    if len(parent_pool) == 1:
        return parent_pool[0], parent_pool[0]
    sub_objs = [objs[i] for i in parent_pool]
    pick = selection.select_pair_nsga2 if selection_mode == "pareto" else selection.select_pair
    a, b = pick(sub_objs, rng)
    return parent_pool[a], parent_pool[b]


def _infer_task_count(objectives: Sequence[Sequence[float]]) -> int:
    """Infer the task count, excluding the final cost and edge objectives."""
    if not objectives:
        return 0
    width = len(objectives[0])
    if width <= 2:
        return max(0, width)
    return width - 2
