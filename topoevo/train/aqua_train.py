#!/usr/bin/env python3
"""AQuA training entry point with a fixed interpreter and batched evolution."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from topoevo.config import OUTPUT_ROOT


class _TeeStream:
    """Mirror writes to multiple streams so background runs can self-log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def _configure_logging(log_file: str) -> None:
    if not log_file:
        return
    log_path = Path(log_file) if os.path.isabs(log_file) else ROOT / log_file
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(sys.stdout, handle)
    sys.stderr = _TeeStream(sys.stderr, handle)


def _register_runtime() -> None:
    import topoevo.prompt.aqua_prompt_set  # noqa: F401
    import topoevo.agents.analyze_agent  # noqa: F401
    import topoevo.agents.math_solver_aqua  # noqa: F401
    import topoevo.agents.final_decision  # noqa: F401


def aqua_choice_match(pred: str, gold: str) -> bool:
    p = (pred or "").strip().upper()[:1]
    g = (gold or "").strip().upper()[:1]
    return p == g and p in ("A", "B", "C", "D", "E")


def _json_dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_evolved_constraints(total_constraints):
    from topoevo.constraints import EvolutionConstraints

    return EvolutionConstraints(
        min_agents=max(1, total_constraints.min_agents - 1),
        max_agents=max(1, total_constraints.max_agents - 1),
        max_edges=total_constraints.max_edges,
        max_num_rounds=total_constraints.max_num_rounds,
        min_num_rounds=total_constraints.min_num_rounds,
    )


def _normalize_aqua_genotype(genotype, agent_pool, rng, constraints):
    from topoevo.agent_pool import AQUA_FIXED_ENTRY_ID
    from topoevo.evolution.legality import repair_genotype

    def replace_with_evolvable(g, idx: int) -> None:
        replacement = agent_pool.get(rng.choice(evolvable_ids))
        g.agent_entry_ids[idx] = replacement.entry_id
        g.agent_names[idx] = replacement.registry_name
        g.node_kwargs[idx] = replacement.node_kwargs()

    def enforce_aqua_fixed_contract(g):
        fixed = agent_pool.get(AQUA_FIXED_ENTRY_ID)
        while len(g.agent_entry_ids) < len(g.agent_names):
            g.agent_entry_ids.append(evolvable_ids[0])
        while len(g.node_kwargs or []) < len(g.agent_names):
            if g.node_kwargs is None:
                g.node_kwargs = []
            g.node_kwargs.append({})

        g.decision_method = "FinalRefer"
        g.agent_entry_ids[0] = AQUA_FIXED_ENTRY_ID
        g.agent_names[0] = fixed.registry_name
        g.node_kwargs[0] = fixed.node_kwargs()

        for idx in range(1, len(g.agent_names)):
            role = str((g.node_kwargs[idx] or {}).get("role", ""))
            if g.agent_entry_ids[idx] == AQUA_FIXED_ENTRY_ID or role == "Problem Interpreter":
                replace_with_evolvable(g, idx)
            spec = agent_pool.get(g.agent_entry_ids[idx])
            g.agent_names[idx] = spec.registry_name
            base = spec.node_kwargs()
            base.update(g.node_kwargs[idx] or {})
            if base.get("role") == "Problem Interpreter":
                base["role"] = spec.default_role or ""
            g.node_kwargs[idx] = base
        return g

    g = genotype.clone()
    fixed_spec = agent_pool.get(AQUA_FIXED_ENTRY_ID)
    evolvable_ids = agent_pool.ids()
    if not evolvable_ids:
        raise ValueError("AQuA pool has no evolvable agents")
    if not g.agent_names:
        seed_spec = agent_pool.get(evolvable_ids[0])
        g.agent_names = [seed_spec.registry_name]
        g.agent_entry_ids = [seed_spec.entry_id]
        g.node_kwargs = [seed_spec.node_kwargs()]
    if g.node_kwargs is None:
        g.node_kwargs = [{} for _ in g.agent_names]
    while len(g.node_kwargs) < len(g.agent_names):
        g.node_kwargs.append({})
    if len(g.agent_entry_ids) != len(g.agent_names):
        inferred_ids = []
        for name, kwargs in zip(g.agent_names, g.node_kwargs):
            role = str(kwargs.get("role", ""))
            match = None
            for eid in agent_pool.all_ids():
                spec = agent_pool.get(eid)
                if spec.registry_name == name and (not role or spec.default_role == role):
                    match = eid
                    break
            inferred_ids.append(match or evolvable_ids[0])
        g.agent_entry_ids = inferred_ids

    g = enforce_aqua_fixed_contract(g)

    n = len(g.agent_names)
    seen = set()
    normalized_edges = []
    for a, b in g.spatial_edges:
        a = int(a)
        b = int(b)
        if a == b or a < 0 or b < 0 or a >= n or b >= n or b == 0:
            continue
        if (a, b) not in seen:
            seen.add((a, b))
            normalized_edges.append((a, b))
    for target in range(1, n):
        if (0, target) not in seen:
            normalized_edges.append((0, target))
            seen.add((0, target))
    g.spatial_edges = normalized_edges
    repaired = repair_genotype(g, rng, constraints=constraints, agent_pool=agent_pool)
    repaired = enforce_aqua_fixed_contract(repaired)
    return repair_genotype(repaired, rng, constraints=constraints, agent_pool=agent_pool)


def _sanitize_population(population, agent_pool, rng, constraints):
    return [_normalize_aqua_genotype(genotype, agent_pool, rng, constraints) for genotype in population]


def _log_topology_summaries(generation: int, population, origin_labels: Sequence[str]) -> None:
    for idx, genotype in enumerate(population):
        node_kwargs = list(genotype.node_kwargs or [{} for _ in genotype.agent_names])
        roles = [str((node_kwargs[i] if i < len(node_kwargs) else {}).get("role", "")) for i in range(len(genotype.agent_names))]
        summary = {
            "generation": generation,
            "individual": idx,
            "origin": origin_labels[idx] if idx < len(origin_labels) else "",
            "agent_names": list(genotype.agent_names),
            "agent_entry_ids": list(genotype.agent_entry_ids or []),
            "roles": roles,
            "spatial_edges": [list(edge) for edge in genotype.spatial_edges],
            "temporal_full": bool(genotype.temporal_full),
            "temporal_edges": [list(edge) for edge in genotype.temporal_edges or []],
            "num_rounds": int(genotype.num_rounds),
            "max_tries": int(genotype.max_tries),
            "max_time": int(genotype.max_time),
            "decision_method": genotype.decision_method,
        }
        print(
            f"[generation {generation}] topology individual {idx:02d}: "
            f"{json.dumps(summary, ensure_ascii=False, sort_keys=True)}",
            flush=True,
        )


def _prepend_fixed_interpreter(genotype, agent_pool):
    from topoevo.agent_pool import AQUA_FIXED_ENTRY_ID

    g = genotype.clone()
    if g.agent_entry_ids and g.agent_entry_ids[0] == AQUA_FIXED_ENTRY_ID:
        return g
    fixed_spec = agent_pool.get(AQUA_FIXED_ENTRY_ID)
    g.agent_names = [fixed_spec.registry_name] + list(g.agent_names)
    g.agent_entry_ids = [AQUA_FIXED_ENTRY_ID] + list(g.agent_entry_ids or [])
    node_kwargs = list(g.node_kwargs or [{} for _ in genotype.agent_names])
    g.node_kwargs = [fixed_spec.node_kwargs()] + node_kwargs
    g.spatial_edges = [(int(a) + 1, int(b) + 1) for a, b in g.spatial_edges]
    return g


def _build_initial_population(args, rng, agent_pool, constraints):
    from topoevo.evolution.legality import repair_genotype
    from topoevo.initialization import cold_start_population, load_genotype_archive

    evolved_constraints = _make_evolved_constraints(constraints)

    def cold(size: int):
        pop = cold_start_population(
            agent_pool,
            rng,
            size,
            constraints=evolved_constraints,
            topology_mode=args.topology_mode,
        )
        return [
            _normalize_aqua_genotype(_prepend_fixed_interpreter(genotype, agent_pool), agent_pool, rng, constraints)
            for genotype in pop
        ]

    if args.init == "cold":
        return cold(args.pop_size)

    archive = load_genotype_archive(args.archive) if args.archive else []
    seeded = []
    for genotype in archive[: args.warm_k]:
        seeded.append(
            _normalize_aqua_genotype(_prepend_fixed_interpreter(genotype, agent_pool), agent_pool, rng, constraints)
        )
    if args.init == "warm" and seeded:
        while len(seeded) < args.pop_size:
            seeded.extend(cold(1))
        return [
            repair_genotype(genotype, rng, constraints=constraints, agent_pool=agent_pool)
            for genotype in seeded[: args.pop_size]
        ]
    needed = max(0, args.pop_size - len(seeded))
    return seeded + cold(needed)


async def evaluate_population(
    pop,
    adapter,
    domain: str,
    llm_name: str | None,
    indices: list[int],
    pool,
    generation: int,
    agent_pool,
    rng,
    constraints,
    sample_bar=None,
    eval_concurrency: int = 0,
):
    from topoevo.evaluation import objectives_from_run, taskwise_objectives
    from topoevo.graph.execution_types import RunCost, RunResult, RunTrace
    from topoevo.graph.graph import Graph

    pop[:] = _sanitize_population(pop, agent_pool, rng, constraints)
    print(
        f"[generation {generation}] evaluation start: "
        f"{len(pop)} individuals x {len(indices)} samples",
        flush=True,
    )
    resolved_pop = [geno.with_pool_resolved(agent_pool) for geno in pop]
    execution_individuals = [resolved.to_execution_individual() for resolved in resolved_pop]
    rows_by_individual = [[] for _ in pop]
    semaphore = asyncio.Semaphore(eval_concurrency) if eval_concurrency and eval_concurrency > 0 else None

    async def _run_one_individual_unlimited(gi: int, idx: int):
        graph = Graph.from_individual(execution_individuals[gi], domain=domain, llm_name=llm_name)
        ti = adapter.task_input(idx)
        try:
            res = await graph.run(ti)
        except Exception as exc:
            geno = pop[gi]
            print(
                f"[generation {generation}] graph error: "
                f"sample={idx} individual={gi:02d} error={type(exc).__name__}: {exc}",
                flush=True,
            )
            res = RunResult(
                answer=[],
                trace=RunTrace(graph_id=getattr(graph, "id", ""), decision_raw=[]),
                cost=RunCost(
                    api_cost=0.0,
                    num_spatial_edges=len(geno.spatial_edges),
                    num_rounds=int(geno.num_rounds),
                ),
            )
        pred = adapter.postprocess_prediction(res.answer)
        gold = adapter.target_label(idx)
        ok = aqua_choice_match(pred, gold)
        return gi, idx, res, pred, gold, ok

    async def _run_one_individual(gi: int, idx: int):
        if semaphore is None:
            return await _run_one_individual_unlimited(gi, idx)
        async with semaphore:
            return await _run_one_individual_unlimited(gi, idx)

    if sample_bar:
        sample_bar.render(0)
    results = await asyncio.gather(*[_run_one_individual(gi, idx) for idx in indices for gi in range(len(pop))])
    grouped_results = defaultdict(list)
    for row in results:
        grouped_results[row[1]].append(row)

    for sample_pos, idx in enumerate(indices, start=1):
        sample_results = grouped_results.get(idx, [])
        sample_results.sort(key=lambda item: item[0])
        for gi, _, res, pred, gold, ok in sample_results:
            geno = pop[gi]
            rows_by_individual[gi].append(objectives_from_run(ok, res.cost))
            pool.execution.append(
                str(idx),
                res,
                {
                    "gold": gold,
                    "pred": pred,
                    "correct": ok,
                    "generation": generation,
                    "genotype_index": gi,
                    "spatial_edges": [list(e) for e in geno.spatial_edges],
                    "n_agents": len(geno.agent_names),
                    "task_index": idx,
                },
            )
            print(
                f"[generation {generation}] sample {sample_pos}/{len(indices)} "
                f"individual={gi:02d} pred={pred} gold={gold} correct={ok}",
                flush=True,
            )
        correct_count = sum(1 for _, _, _, _, _, ok in sample_results if ok)
        print(
            f"[generation {generation}] sample {sample_pos}/{len(indices)} done: "
            f"correct_individuals={correct_count}/{len(sample_results)}",
            flush=True,
        )
        if sample_bar:
            sample_bar.render(sample_pos)
    if sample_bar:
        sample_bar.render(len(indices), done=True)

    objs = [taskwise_objectives(rows) for rows in rows_by_individual]
    print(f"[generation {generation}] evaluation done", flush=True)
    return objs


def _sample_training_rows(seed: int, sample_size: int):
    from topoevo.datasets.aqua_dataset import filter_train_rows_against_questions, load_aqua_rows

    train_rows = load_aqua_rows("train")
    test_rows = load_aqua_rows("test")
    filtered_rows = filter_train_rows_against_questions(train_rows, [row["question"] for row in test_rows])
    if sample_size > len(filtered_rows):
        raise ValueError(f"Requested sample_size={sample_size}, but only {len(filtered_rows)} rows remain after train-test dedup")
    rng = random.Random(seed)
    order = list(range(len(filtered_rows)))
    rng.shuffle(order)
    sampled_rows = [filtered_rows[idx] for idx in order[:sample_size]]
    return train_rows, test_rows, filtered_rows, sampled_rows


@dataclass
class EarlyStopState:
    success_streak: int = 0
    previous_summary: dict[str, float] | None = None
    triggered: bool = False
    generation: int | None = None
    reason: str = ""


def _compute_retained_summary(population, objectives):
    from topoevo.evaluation import score_objectives, summarize_objectives
    from topoevo.evolution.output import _retained_topology_records, _select_task_elites_from_front
    from topoevo.evolution.selection import nondominated_indices

    task_count = len(objectives[0]) - 2 if objectives and len(objectives[0]) > 2 else len(objectives[0]) if objectives else 0
    if not objectives:
        return {
            "best_mean_acc": 0.0,
            "best_mean_cost": 0.0,
            "best_mean_edges": 0.0,
            "retained_topology_size": 0,
            "retained_top3_mean_cost": 0.0,
            "retained_top3_mean_edges": 0.0,
        }
    best_i = max(range(len(objectives)), key=lambda i: score_objectives(objectives[i], task_count))
    best_summary = summarize_objectives(objectives[best_i], task_count)
    front = nondominated_indices(list(objectives))
    task_elite_indices = _select_task_elites_from_front(population, objectives, front, task_count)
    retained_records = _retained_topology_records(population, objectives, front, task_elite_indices, task_count)
    ranked_records = sorted(
        retained_records,
        key=lambda row: score_objectives(row.get("objectives", []), task_count),
        reverse=True,
    )
    topk = ranked_records[: min(3, len(ranked_records))]

    def _mean(values):
        return sum(values) / len(values) if values else 0.0

    top_costs = [float(row.get("summary", {}).get("mean_api_cost", 0.0) or 0.0) for row in topk]
    top_edges = [float(row.get("summary", {}).get("mean_num_edges", 0.0) or 0.0) for row in topk]
    return {
        "best_mean_acc": float(best_summary.get("mean_acc", 0.0) or 0.0),
        "best_mean_cost": float(best_summary.get("mean_api_cost", 0.0) or 0.0),
        "best_mean_edges": float(best_summary.get("mean_num_edges", 0.0) or 0.0),
        "retained_topology_size": len(retained_records),
        "retained_top3_mean_cost": _mean(top_costs),
        "retained_top3_mean_edges": _mean(top_edges),
    }


def _update_success_early_stop(
    state: EarlyStopState,
    current: dict[str, float],
    *,
    patience: int,
    cost_eps: float,
    retained_cost_eps: float,
    retained_edge_eps: float,
    generation: int,
) -> EarlyStopState:
    prev = state.previous_summary
    acc_is_perfect = abs(float(current["best_mean_acc"]) - 1.0) < 1e-12
    if not acc_is_perfect:
        return EarlyStopState(success_streak=0, previous_summary=current)

    if prev is None:
        return EarlyStopState(success_streak=1, previous_summary=current)

    best_cost_improved = max(0.0, float(prev["best_mean_cost"]) - float(current["best_mean_cost"]))
    best_edges_not_down = float(current["best_mean_edges"]) >= float(prev["best_mean_edges"])
    retained_size_same = int(current["retained_topology_size"]) == int(prev["retained_topology_size"])
    retained_cost_stable = abs(float(current["retained_top3_mean_cost"]) - float(prev["retained_top3_mean_cost"])) < retained_cost_eps
    retained_edges_stable = abs(float(current["retained_top3_mean_edges"]) - float(prev["retained_top3_mean_edges"])) < retained_edge_eps

    if best_cost_improved < cost_eps and best_edges_not_down and retained_size_same and retained_cost_stable and retained_edges_stable:
        next_streak = state.success_streak + 1
    else:
        next_streak = 1

    triggered = next_streak >= patience
    reason = ""
    if triggered:
        reason = (
            "success_early_stop: best_mean_acc==1.0 and retained summary stable "
            f"for {next_streak} consecutive generations"
        )
        print(
            f"[generation {generation}] success early stop triggered: streak={next_streak} "
            f"best_mean_cost={current['best_mean_cost']:.6f} best_mean_edges={current['best_mean_edges']:.2f} "
            f"retained_topology_size={current['retained_topology_size']} "
            f"retained_top3_mean_cost={current['retained_top3_mean_cost']:.6f} "
            f"retained_top3_mean_edges={current['retained_top3_mean_edges']:.2f}",
            flush=True,
        )
    return EarlyStopState(
        success_streak=next_streak,
        previous_summary=current,
        triggered=triggered,
        generation=generation if triggered else None,
        reason=reason,
    )


async def _run_generations_aqua(
    population,
    evaluate,
    generations: int,
    rng,
    pool,
    *,
    agent_pool: Any,
    constraints,
    selection_mode: str,
    elite: bool,
    pool_guided: bool,
    structure_only: bool,
    evolution_mode: str,
    top_k: int,
    regular_offspring: int,
    control_offspring: int,
    best_offspring: int,
    llm_name: str,
    record_every: int,
    checkpoint_dir: str | None,
    success_patience: int,
    success_cost_eps: float,
    success_retained_cost_eps: float,
    success_retained_edge_eps: float,
):
    from topoevo.evaluation import mean_accuracy_from_objectives, score_objectives, summarize_objectives
    from topoevo.evolution.loop import (
        _build_standard_population,
        _build_with_control_population,
        _infer_task_count,
        _log_population_origins,
    )
    from topoevo.evolution.output import save_generation_checkpoint
    from topoevo.message_pool import EvolutionGuidance, summarize_for_guidance
    from topoevo.utils.progress import ProgressBar

    pop = list(population)
    origin_labels = ["init" for _ in pop]
    objs = []
    gen_bar = ProgressBar("evolution", generations) if generations > 0 else None
    early_stop = EarlyStopState()

    for g in range(generations):
        print(f"[generation {g + 1}/{generations}] start", flush=True)
        if gen_bar:
            gen_bar.render(g)
        objs = await evaluate(pop, g)
        task_count = _infer_task_count(objs)
        _log_population_origins(g, pop, objs, origin_labels, task_count)
        _log_topology_summaries(g, pop, origin_labels)
        if objs:
            best_i = max(range(len(objs)), key=lambda i: score_objectives(objs[i], task_count))
            summary = summarize_objectives(objs[best_i], task_count)
            print(
                f"[generation {g + 1}/{generations}] evaluation summary: "
                f"best_mean_acc={summary['mean_acc']:.4f}, "
                f"best_mean_cost={summary['mean_api_cost']:.6f}, "
                f"best_mean_edges={summary['mean_num_edges']:.2f}",
                flush=True,
            )
            current_retained = _compute_retained_summary(pop, objs)
            early_stop = _update_success_early_stop(
                early_stop,
                current_retained,
                patience=success_patience,
                cost_eps=success_cost_eps,
                retained_cost_eps=success_retained_cost_eps,
                retained_edge_eps=success_retained_edge_eps,
                generation=g,
            )
            print(
                f"[generation {g}] retained summary: "
                f"best_mean_acc={current_retained['best_mean_acc']:.4f} "
                f"best_mean_cost={current_retained['best_mean_cost']:.6f} "
                f"best_mean_edges={current_retained['best_mean_edges']:.2f} "
                f"retained_topology_size={current_retained['retained_topology_size']} "
                f"retained_top3_mean_cost={current_retained['retained_top3_mean_cost']:.6f} "
                f"retained_top3_mean_edges={current_retained['retained_top3_mean_edges']:.2f} "
                f"success_streak={early_stop.success_streak}",
                flush=True,
            )
            if early_stop.triggered:
                break
        if pool:
            mean_acc = sum(mean_accuracy_from_objectives(o, task_count) for o in objs) / len(objs)
            pool.evolution.record_generation(g, {"mean_acc": mean_acc})
        if checkpoint_dir and record_every > 0 and (g + 1) % record_every == 0:
            save_generation_checkpoint(checkpoint_dir, g, pop, objs)
            print(f"[generation {g + 1}/{generations}] checkpoint saved: gen_{g:05d}", flush=True)

        guidance = EvolutionGuidance(enabled=False)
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
                constraints=constraints,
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
                constraints=constraints,
                selection_mode=selection_mode,
                target_size=len(pop),
                structure_only=structure_only,
                pool_guided=pool_guided,
                llm_name=llm_name,
                generation_index=g + 1,
                generation_total=generations,
            )
            next_origin_labels = ["standard_offspring" for _ in next_pop]
            if elite and next_pop:
                slot = rng.randrange(len(next_pop))
                next_pop[slot] = elite_geno
                next_origin_labels[slot] = f"elite_clone:{best_i}"
        pop = next_pop
        origin_labels = next_origin_labels
        print(f"[generation {g + 1}/{generations}] offspring built: {len(pop)} individuals", flush=True)

    final_generation = early_stop.generation if early_stop.triggered and early_stop.generation is not None else generations
    objs = await evaluate(pop, final_generation)
    task_count = _infer_task_count(objs)
    _log_population_origins(final_generation, pop, objs, origin_labels, task_count)
    _log_topology_summaries(final_generation, pop, origin_labels)
    if objs:
        best_idx = max(range(len(objs)), key=lambda i: score_objectives(objs[i], task_count))
        final_summary = summarize_objectives(objs[best_idx], task_count)
        print(
            f"[final evaluation] best_mean_acc={final_summary['mean_acc']:.4f}, "
            f"best_mean_cost={final_summary['mean_api_cost']:.6f}, "
            f"best_mean_edges={final_summary['mean_num_edges']:.2f}",
            flush=True,
        )
    if gen_bar:
        gen_bar.render(generations if not early_stop.triggered else max(0, final_generation), done=True)
    return pop, objs, {
        "early_stopped": early_stop.triggered,
        "early_stop_generation": early_stop.generation,
        "early_stop_reason": early_stop.reason,
        "success_streak": early_stop.success_streak,
    }


async def amain() -> None:
    parser = argparse.ArgumentParser(description="AQuA topology training and evolution")
    parser.add_argument("--domain", default="aqua")
    parser.add_argument("--llm", default="", help="Model name; empty defaults to deepseek-chat")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--pop-size", type=int, default=20)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--record-every", type=int, default=10)
    parser.add_argument(
        "--eval-concurrency",
        type=int,
        default=int(os.environ.get("TOPOEVO_EVAL_CONCURRENCY", "10") or 10),
        help="Number of concurrent graph evaluations",
    )
    parser.add_argument("--init", default="cold", choices=("cold", "warm", "hybrid"))
    parser.add_argument("--archive", default="")
    parser.add_argument("--warm-k", type=int, default=3)
    parser.add_argument("--topology-mode", default="mixed", choices=("mixed", "chain", "random_dag"))
    parser.add_argument("--selection", default="pareto", choices=("pareto", "tournament"))
    parser.add_argument("--evolution-mode", default="standard", choices=("standard", "with_control"))
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--regular-offspring", type=int, default=8)
    parser.add_argument("--control-offspring", type=int, default=4)
    parser.add_argument("--best-offspring", type=int, default=4)
    parser.add_argument("--success-patience", type=int, default=3)
    parser.add_argument("--success-cost-eps", type=float, default=1e-4)
    parser.add_argument("--success-retained-cost-eps", type=float, default=5e-4)
    parser.add_argument("--success-retained-edge-eps", type=float, default=0.05)
    parser.add_argument("--no-elite", action="store_true")
    parser.add_argument("--no-pool-guide", action="store_true")
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument("--out-root", default="", help="Output directory; defaults under TOPOEVO_OUTPUT_ROOT")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    os.chdir(ROOT)
    _configure_logging(os.environ.get("TOPOEVO_LOG_FILE", ""))
    _register_runtime()
    rng = random.Random(args.seed)

    from topoevo.adapters.aqua import AQuAAdapter
    from topoevo.agent_pool import default_aqua_pool
    from topoevo.constraints import EvolutionConstraints
    from topoevo.evaluation import summarize_objectives
    from topoevo.evolution.output import save_run_outputs
    from topoevo.message_pool import MessagePool
    from topoevo.utils.progress import ProgressBar

    if args.sample_size <= 0 or args.batch_size <= 0 or args.sample_size % args.batch_size != 0:
        raise ValueError("--sample-size must be positive and divisible by --batch-size")
    train_rows, test_rows, filtered_rows, sampled_rows = _sample_training_rows(args.seed, args.sample_size)
    out_root = Path(args.out_root) if args.out_root else OUTPUT_ROOT / "aqua_train_batches"
    out_root.mkdir(parents=True, exist_ok=True)
    _json_dump(
        out_root / "sample_manifest.json",
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "seed": args.seed,
            "sample_size": args.sample_size,
            "batch_size": args.batch_size,
            "num_batches": args.sample_size // args.batch_size,
            "train_rows_original": len(train_rows),
            "test_rows": len(test_rows),
            "train_rows_after_test_dedup": len(filtered_rows),
            "sampled_questions": [row["question"] for row in sampled_rows],
        },
    )

    constraints = EvolutionConstraints(min_agents=3, max_agents=6)
    agent_pool = default_aqua_pool()
    llm_name = args.llm or "deepseek-chat"
    num_batches = args.sample_size // args.batch_size

    print(
        f"AQuA sampled rows ready: original_train={len(train_rows)}, "
        f"after_test_dedup={len(filtered_rows)}, sampled={len(sampled_rows)}, batches={num_batches}",
        flush=True,
    )

    for batch_idx in range(num_batches):
        start = batch_idx * args.batch_size
        end = start + args.batch_size
        batch_rows = sampled_rows[start:end]
        out_dir = out_root / f"batch_{batch_idx:03d}_start_{start:03d}"
        if args.skip_existing and (out_dir / "stats.json").exists():
            print(f"[batch {batch_idx:03d}] skip existing: {out_dir}", flush=True)
            continue

        print(
            f"[batch {batch_idx:03d}] start: rows={len(batch_rows)} out={out_dir}",
            flush=True,
        )
        adapter = AQuAAdapter(split="train", rows=batch_rows)
        indices = list(range(len(adapter)))
        pool = MessagePool()
        sample_bar = ProgressBar(f"samples-b{batch_idx:03d}", len(indices)) if indices else None
        checkpoint_dir = out_dir / "checkpoints"
        pop = _build_initial_population(args, rng, agent_pool, constraints)

        async def eval_fn(p, gen: int):
            return await evaluate_population(
                p,
                adapter,
                args.domain,
                llm_name,
                indices,
                pool,
                gen,
                agent_pool,
                rng,
                constraints,
                sample_bar=sample_bar,
                eval_concurrency=args.eval_concurrency,
            )

        early_stop_stats = {
            "early_stopped": False,
            "early_stop_generation": None,
            "early_stop_reason": "",
            "success_streak": 0,
        }
        if args.generations > 0:
            pop, objs, early_stop_stats = await _run_generations_aqua(
                pop,
                eval_fn,
                args.generations,
                rng,
                pool,
                agent_pool=agent_pool,
                constraints=constraints,
                selection_mode=args.selection,
                elite=not args.no_elite,
                pool_guided=not args.no_pool_guide,
                structure_only=args.structure_only,
                evolution_mode=args.evolution_mode,
                top_k=args.top_k,
                regular_offspring=args.regular_offspring,
                control_offspring=args.control_offspring,
                best_offspring=args.best_offspring,
                llm_name=llm_name,
                record_every=args.record_every,
                checkpoint_dir=str(checkpoint_dir),
                success_patience=args.success_patience,
                success_cost_eps=args.success_cost_eps,
                success_retained_cost_eps=args.success_retained_cost_eps,
                success_retained_edge_eps=args.success_retained_edge_eps,
            )
        else:
            objs = await eval_fn(pop, 0)

        pop = _sanitize_population(pop, agent_pool, rng, constraints)
        for i, obj in enumerate(objs):
            summary = summarize_objectives(obj, len(indices))
            print(
                f"[batch {batch_idx:03d}] individual[{i}] "
                f"mean_acc={summary['mean_acc']:.4f} "
                f"mean_cost={summary['mean_api_cost']:.6f} "
                f"mean_edges={summary['mean_num_edges']:.2f}",
                flush=True,
            )

        save_run_outputs(
            out_dir,
            pop,
            objs,
            extra_stats={
                "domain": args.domain,
                "seed": args.seed,
                "batch_index": batch_idx,
                "start_index": start,
                "end_index": end,
                "sample_size": args.sample_size,
                "batch_size": args.batch_size,
                "task_count": len(indices),
                "sampled_questions": [row["question"] for row in batch_rows],
                "init": args.init,
                "topology_mode": args.topology_mode,
                "generations": args.generations,
                "selection": args.selection,
                "evolution_mode": args.evolution_mode,
                "top_k": args.top_k,
                "regular_offspring": args.regular_offspring,
                "control_offspring": args.control_offspring,
                "best_offspring": args.best_offspring,
                "pool_guided": not args.no_pool_guide,
                "record_every": args.record_every,
                "eval_concurrency": args.eval_concurrency,
                "success_patience": args.success_patience,
                "success_cost_eps": args.success_cost_eps,
                "success_retained_cost_eps": args.success_retained_cost_eps,
                "success_retained_edge_eps": args.success_retained_edge_eps,
                **early_stop_stats,
            },
        )
        print(f"[batch {batch_idx:03d}] saved: {out_dir}", flush=True)


def main() -> None:
    asyncio.run(amain())


if __name__ == "__main__":
    main()
