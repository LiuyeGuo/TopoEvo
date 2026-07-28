#!/usr/bin/env python3
"""HumanEval training entry using TopoEvo batch evolution."""
from __future__ import annotations

import argparse
import asyncio
import os
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from topoevo.config import OUTPUT_ROOT
from topoevo.datasets.humaneval_dataset import DATA_PATH, load_humaneval_rows, split_humaneval_rows

from topoevo.train.aqua_train import (
    _configure_logging,
    _json_dump,
    _make_evolved_constraints,
    _run_generations_aqua,
)


def _register_runtime() -> None:
    import topoevo.prompt.humaneval_prompt_set  # noqa: F401
    import topoevo.agents.analyze_agent  # noqa: F401
    import topoevo.agents.code_writing  # noqa: F401
    import topoevo.agents.final_decision  # noqa: F401


def _normalize_humaneval_genotype(genotype, agent_pool, rng, constraints):
    from topoevo.agent_pool import HUMANEVAL_FIXED_ENTRY_ID
    from topoevo.evolution.legality import repair_genotype

    def replace_with_evolvable(g, idx: int) -> None:
        replacement = agent_pool.get(rng.choice(evolvable_ids))
        g.agent_entry_ids[idx] = replacement.entry_id
        g.agent_names[idx] = replacement.registry_name
        g.node_kwargs[idx] = replacement.node_kwargs()

    def enforce_fixed_contract(g):
        fixed = agent_pool.get(HUMANEVAL_FIXED_ENTRY_ID)
        while len(g.agent_entry_ids) < len(g.agent_names):
            g.agent_entry_ids.append(evolvable_ids[0])
        while len(g.node_kwargs or []) < len(g.agent_names):
            if g.node_kwargs is None:
                g.node_kwargs = []
            g.node_kwargs.append({})

        g.decision_method = "FinalWriteCode"
        g.agent_entry_ids[0] = HUMANEVAL_FIXED_ENTRY_ID
        g.agent_names[0] = fixed.registry_name
        g.node_kwargs[0] = fixed.node_kwargs()

        for idx in range(1, len(g.agent_names)):
            if g.agent_entry_ids[idx] == HUMANEVAL_FIXED_ENTRY_ID:
                replace_with_evolvable(g, idx)
            spec = agent_pool.get(g.agent_entry_ids[idx])
            g.agent_names[idx] = spec.registry_name
            base = spec.node_kwargs()
            base.update(g.node_kwargs[idx] or {})
            g.node_kwargs[idx] = base
        return g

    g = genotype.clone()
    evolvable_ids = agent_pool.ids()
    if not evolvable_ids:
        raise ValueError("HumanEval pool has no evolvable agents")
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

    g = enforce_fixed_contract(g)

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
    repaired = enforce_fixed_contract(repaired)
    return repair_genotype(repaired, rng, constraints=constraints, agent_pool=agent_pool)


def _sanitize_population(population, agent_pool, rng, constraints):
    return [_normalize_humaneval_genotype(genotype, agent_pool, rng, constraints) for genotype in population]


def _build_initial_population(args, rng, agent_pool, constraints):
    from topoevo.evolution.legality import repair_genotype
    from topoevo.initialization import cold_start_population, load_genotype_archive

    evolved_constraints = _make_evolved_constraints(constraints)

    def prepend_fixed_analyzer(genotype):
        from topoevo.agent_pool import HUMANEVAL_FIXED_ENTRY_ID

        g = genotype.clone()
        if g.agent_entry_ids and g.agent_entry_ids[0] == HUMANEVAL_FIXED_ENTRY_ID:
            return g
        fixed_spec = agent_pool.get(HUMANEVAL_FIXED_ENTRY_ID)
        g.agent_names = [fixed_spec.registry_name] + list(g.agent_names)
        g.agent_entry_ids = [HUMANEVAL_FIXED_ENTRY_ID] + list(g.agent_entry_ids or [])
        node_kwargs = list(g.node_kwargs or [{} for _ in genotype.agent_names])
        g.node_kwargs = [fixed_spec.node_kwargs()] + node_kwargs
        g.spatial_edges = [(int(a) + 1, int(b) + 1) for a, b in g.spatial_edges]
        return g

    def cold(size: int):
        pop = cold_start_population(
            agent_pool,
            rng,
            size,
            constraints=evolved_constraints,
            topology_mode=args.topology_mode,
        )
        return [
            _normalize_humaneval_genotype(prepend_fixed_analyzer(genotype), agent_pool, rng, constraints)
            for genotype in pop
        ]

    if args.init == "cold":
        return cold(args.pop_size)

    archive = load_genotype_archive(args.archive) if args.archive else []
    seeded = []
    for genotype in archive[: args.warm_k]:
        seeded.append(_normalize_humaneval_genotype(prepend_fixed_analyzer(genotype), agent_pool, rng, constraints))
    if args.init == "warm" and seeded:
        while len(seeded) < args.pop_size:
            seeded.extend(cold(1))
        return [repair_genotype(genotype, rng, constraints=constraints, agent_pool=agent_pool) for genotype in seeded[: args.pop_size]]
    needed = max(0, args.pop_size - len(seeded))
    return seeded + cold(needed)


def _evaluate_code(code: str, target: dict[str, str], timeout: int = 100) -> tuple[bool, str]:
    from topoevo.tools.coding.python_executor import PyExecutor

    test = str(target.get("test", ""))
    if not code.strip():
        return False, "empty_code"
    ok, feedback, _ = PyExecutor().execute(code, [test], timeout=timeout)
    return bool(ok), feedback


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
        f"[generation {generation}] evaluation start: {len(pop)} individuals x {len(indices)} samples",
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
                f"[generation {generation}] graph error: sample={idx} individual={gi:02d} "
                f"error={type(exc).__name__}: {exc}",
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
        code = adapter.postprocess_prediction(res.answer)
        target = adapter.target_label(idx)
        ok, feedback = _evaluate_code(code, target, timeout=100)
        return gi, idx, res, code, target, ok, feedback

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
        for gi, _, res, code, target, ok, feedback in sample_results:
            geno = pop[gi]
            rows_by_individual[gi].append(objectives_from_run(ok, res.cost))
            pool.execution.append(
                str(idx),
                res,
                {
                    "gold": target,
                    "pred": code,
                    "correct": ok,
                    "feedback": feedback,
                    "generation": generation,
                    "genotype_index": gi,
                    "spatial_edges": [list(e) for e in geno.spatial_edges],
                    "n_agents": len(geno.agent_names),
                    "task_index": idx,
                    "task_name": target.get("name", ""),
                    "entry_point": target.get("entry_point", ""),
                },
            )
            print(
                f"[generation {generation}] sample {sample_pos}/{len(indices)} individual={gi:02d} "
                f"name={target.get('name', '')} entry_point={target.get('entry_point', '')} correct={ok}",
                flush=True,
            )
        correct_count = sum(1 for _, _, _, _, _, ok, _ in sample_results if ok)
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


def _sample_training_rows(seed: int, sample_size: int, dataset_json: str):
    rows = load_humaneval_rows(dataset_json)
    train_rows, test_rows = split_humaneval_rows(rows, seed=seed, train_size=50)
    if sample_size > len(train_rows):
        raise ValueError(
            f"HumanEval training sample_size={sample_size} exceeds fixed train split size {len(train_rows)}"
        )
    sampled_rows = train_rows[:sample_size]
    return rows, train_rows, test_rows, sampled_rows


async def amain() -> None:
    parser = argparse.ArgumentParser(description="HumanEval training / evolution")
    parser.add_argument("--domain", default="humaneval")
    parser.add_argument("--dataset-json", default=str(DATA_PATH))
    parser.add_argument("--llm", default="", help="Model name; empty falls back to deepseek-chat.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--pop-size", type=int, default=20)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--record-every", type=int, default=10)
    parser.add_argument(
        "--eval-concurrency",
        type=int,
        default=int(os.environ.get("TOPOEVO_EVAL_CONCURRENCY", "20") or 20),
        help="Concurrent graph runs per generation; raised to at least pop-size.",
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

    from topoevo.adapters.humaneval import HumanEvalAdapter
    from topoevo.agent_pool import default_humaneval_pool
    from topoevo.constraints import EvolutionConstraints
    from topoevo.evaluation import summarize_objectives
    from topoevo.evolution.output import save_run_outputs
    from topoevo.message_pool import MessagePool
    from topoevo.utils.progress import ProgressBar

    if args.sample_size <= 0 or args.batch_size <= 0 or args.sample_size % args.batch_size != 0:
        raise ValueError("--sample-size must be positive and divisible by --batch-size")
    if args.eval_concurrency < args.pop_size:
        original_concurrency = args.eval_concurrency
        args.eval_concurrency = args.pop_size
        print(
            f"[config] raised eval_concurrency from {original_concurrency} to {args.eval_concurrency} "
            f"so all candidate subgraphs in the population can run concurrently",
            flush=True,
        )

    rows, train_rows, test_rows, sampled_rows = _sample_training_rows(args.seed, args.sample_size, args.dataset_json)
    out_root = Path(args.out_root) if args.out_root else OUTPUT_ROOT / "humaneval_train_batches"
    out_root.mkdir(parents=True, exist_ok=True)
    _json_dump(
        out_root / "sample_manifest.json",
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "seed": args.seed,
            "dataset_json": args.dataset_json,
            "sample_size": args.sample_size,
            "batch_size": args.batch_size,
            "num_batches": args.sample_size // args.batch_size,
            "dataset_rows": len(rows),
            "split_seed": args.seed,
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "sampled_task_names": [row.get("name", "") for row in sampled_rows],
            "train_task_names": [row.get("name", "") for row in train_rows],
            "test_task_names": [row.get("name", "") for row in test_rows],
        },
    )

    constraints = EvolutionConstraints(min_agents=3, max_agents=7)
    agent_pool = default_humaneval_pool()
    llm_name = args.llm or "deepseek-chat"
    num_batches = args.sample_size // args.batch_size

    print(
        f"HumanEval split ready: dataset_rows={len(rows)}, train={len(train_rows)}, "
        f"test={len(test_rows)}, sampled_train={len(sampled_rows)}, batches={num_batches}",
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

        print(f"[batch {batch_idx:03d}] start: rows={len(batch_rows)} out={out_dir}", flush=True)
        adapter = HumanEvalAdapter(rows=batch_rows, path=args.dataset_json)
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
                "dataset_json": args.dataset_json,
                "seed": args.seed,
                "batch_index": batch_idx,
                "start_index": start,
                "end_index": end,
                "sample_size": args.sample_size,
                "batch_size": args.batch_size,
                "task_count": len(indices),
                "sampled_task_names": [row.get("name", "") for row in batch_rows],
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
                "evaluation_backend": "pyexecutor_full_test",
                "evaluation_timeout": 100,
                "decision_method_locked": "FinalWriteCode",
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
