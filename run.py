#!/usr/bin/env python3
"""
TopoEvo main entry point: MMLU evaluation, cold or warm initialization,
optional multi-generation evolution, standard or controller-guided evolution,
and result export. Run from the repository root with:
python run.py --init cold --limit 5
"""
from __future__ import annotations

import argparse
import asyncio
import os
import random
import sys
from collections import defaultdict
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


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
    """Optionally tee stdout/stderr into a persistent file for long experiments."""
    if not log_file:
        return
    log_path = log_file if os.path.isabs(log_file) else os.path.join(ROOT, log_file)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    handle = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(sys.stdout, handle)
    sys.stderr = _TeeStream(sys.stderr, handle)


def _register_runtime() -> None:
    """Import prompt sets and agents for their registry side effects."""
    import topoevo.prompt.mmlu_prompt_set  # noqa: F401
    import topoevo.agents.analyze_agent  # noqa: F401
    import topoevo.agents.option_eliminator  # noqa: F401
    import topoevo.agents.code_writing  # noqa: F401
    import topoevo.agents.final_decision  # noqa: F401


async def evaluate_population(
    pop,
    adapter,
    domain: str,
    llm_name: str,
    indices: list[int],
    pool,
    generation: int,
    agent_pool,
    sample_bar=None,
    eval_concurrency: int = 0,
):
    """Evaluate each genotype, aggregate objectives, and record execution traces."""
    from topoevo.evaluation import mmlu_choice_match, objectives_from_run, taskwise_objectives
    from topoevo.graph.graph import Graph

    print(
        f"[generation {generation}] evaluation start: "
        f"{len(pop)} individuals x {len(indices)} samples",
        flush=True,
    )
    resolved_pop = [geno.with_pool_resolved(agent_pool) for geno in pop]
    execution_individuals = [resolved.to_execution_individual() for resolved in resolved_pop]
    rows_by_individual: list[list[list[float]]] = [[] for _ in pop]

    semaphore = asyncio.Semaphore(eval_concurrency) if eval_concurrency and eval_concurrency > 0 else None

    async def _run_one_individual(gi: int, idx: int):
        """Run one genotype on one sample and return its result and metadata."""
        if semaphore is not None:
            async with semaphore:
                return await _run_one_individual_unlimited(gi, idx)
        return await _run_one_individual_unlimited(gi, idx)

    async def _run_one_individual_unlimited(gi: int, idx: int):
        """Execute one genotype graph, optionally under a concurrency semaphore."""
        graph = Graph.from_individual(
            execution_individuals[gi],
            domain=domain,
            llm_name=llm_name,
        )
        ti = adapter.task_input(idx)
        res = await graph.run(ti)
        pred = adapter.postprocess_prediction(res.answer)
        gold = adapter.target_label(idx)
        ok = mmlu_choice_match(pred, gold)
        return gi, idx, res, pred, gold, ok

    if sample_bar:
        sample_bar.render(0)

    for sample_pos, idx in enumerate(indices, start=1):
        print(
            f"[generation {generation}] sample {sample_pos}/{len(indices)} "
            f"(dataset_index={idx}) queued",
            flush=True,
        )

    results = await asyncio.gather(
        *[
            _run_one_individual(gi, idx)
            for idx in indices
            for gi in range(len(pop))
        ]
    )

    grouped_results: dict[int, list[tuple[int, int, object, str, str, bool]]] = defaultdict(list)
    for row in results:
        grouped_results[row[1]].append(row)

    for sample_pos, idx in enumerate(indices, start=1):
        sample_results = grouped_results.get(idx, [])
        sample_results.sort(key=lambda item: item[0])
        correct_count = sum(1 for _, _, _, _, _, ok in sample_results if ok)
        cost_values = [
            float(res.cost.api_cost)
            for _, _, res, _, _, _ in sample_results
            if getattr(res, "cost", None) is not None
        ]
        mean_cost = sum(cost_values) / len(cost_values) if cost_values else 0.0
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
            f"[generation {generation}] sample {sample_pos}/{len(indices)} done: "
            f"correct_individuals={correct_count}/{len(sample_results)}, "
            f"mean_api_cost={mean_cost:.6f}",
            flush=True,
        )
        if sample_bar:
            sample_bar.render(sample_pos)
    if sample_bar:
        sample_bar.render(len(indices), done=True)

    objs = [taskwise_objectives(rows) for rows in rows_by_individual]
    task_count = len(indices)
    for gi, obj in enumerate(objs):
        hits = "".join("1" if float(x) >= 1.0 else "0" for x in obj[:task_count])
        mean_acc = sum(float(x) for x in obj[:task_count]) / task_count if task_count else 0.0
        print(
            f"[generation {generation}] individual {gi:02d}: "
            f"mean_acc={mean_acc:.4f} hits={hits}",
            flush=True,
        )
    print(f"[generation {generation}] evaluation done", flush=True)
    return objs


async def amain() -> None:
    """Parse arguments, initialize the population, run evolution, and save results."""
    parser = argparse.ArgumentParser(description="MMLU evaluation and topology evolution")
    parser.add_argument("--split", default="dev", choices=("dev", "val", "test"))
    parser.add_argument("--subset", default="all", choices=("all", "high_school"))
    parser.add_argument("--start-index", type=int, default=0, help="First sample index to evaluate")
    parser.add_argument("--limit", type=int, default=10, help="Maximum number of samples to evaluate")
    parser.add_argument("--domain", default="mmlu", help="PromptSet / Graph domain")
    parser.add_argument("--llm", default="", help="Model name; empty uses the registry default")
    parser.add_argument("--pop-size", type=int, default=20)
    parser.add_argument("--generations", type=int, default=30, help="Number of evolution generations")
    parser.add_argument("--record-every", type=int, default=10, help="Checkpoint interval in generations")
    parser.add_argument(
        "--eval-concurrency",
        type=int,
        default=int(os.environ.get("TOPOEVO_EVAL_CONCURRENCY", "20") or 20),
        help="Concurrent individual-sample graph runs; 0 disables the limit",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init", default="cold", choices=("cold", "warm", "hybrid"))
    parser.add_argument(
        "--topology-mode",
        default="mixed",
        choices=("mixed", "chain", "random_dag"),
        help="Cold-start edge sampling: chain, random DAG, or mixed",
    )
    parser.add_argument("--archive", default="", help="Genotype JSON or JSONL archive for warm start")
    parser.add_argument("--warm-k", type=int, default=3, help="Number of archived genotypes to inject")
    parser.add_argument("--selection", default="pareto", choices=("pareto", "tournament"))
    parser.add_argument(
        "--evolution-mode",
        default="standard",
        choices=("standard", "with_control"),
        help="standard uses GA operators; with_control adds controller-guided offspring",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Parent-pool size in controller-guided mode")
    parser.add_argument("--regular-offspring", type=int, default=8, help="Number of regular offspring")
    parser.add_argument("--control-offspring", type=int, default=4, help="Number of controller-guided offspring")
    parser.add_argument("--best-offspring", type=int, default=4, help="Number of best-average individuals retained")
    parser.add_argument("--no-elite", action="store_true", help="Disable elite retention")
    parser.add_argument("--no-pool-guide", action="store_true", help="Disable message-pool mutation guidance")
    parser.add_argument("--structure-only", action="store_true", help="Mutate only topology and execution parameters")
    parser.add_argument("--out", default="", help="Output directory; defaults under TOPOEVO_OUTPUT_ROOT")
    args = parser.parse_args()

    os.chdir(ROOT)
    _configure_logging(os.environ.get("TOPOEVO_LOG_FILE", ""))
    rng = random.Random(args.seed)
    _register_runtime()

    from topoevo.agent_pool import default_mmlu_pool
    from topoevo.constraints import EvolutionConstraints
    from topoevo.evolution.loop import run_generations
    from topoevo.evolution.output import save_run_outputs
    from topoevo.initialization import cold_start_population, hybrid_population
    from topoevo.adapters.mmlu import MMLUAdapter
    from topoevo.evaluation import summarize_objectives
    from topoevo.message_pool import MessagePool
    from topoevo.utils.progress import ProgressBar
    from topoevo.config import OUTPUT_ROOT

    agent_pool = default_mmlu_pool()
    constraints = EvolutionConstraints()
    adapter = MMLUAdapter(args.split, subset=args.subset)
    start_index = max(0, args.start_index)
    n_samples = max(0, min(args.limit, len(adapter) - start_index))
    indices = list(range(start_index, start_index + n_samples))
    llm_name = args.llm or None

    pool = MessagePool()
    sample_bar = ProgressBar("samples", n_samples) if n_samples > 0 else None

    out_dir = args.out or str(OUTPUT_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    checkpoint_dir = os.path.join(out_dir, "checkpoints")

    if args.init == "cold":
        pop = cold_start_population(
            agent_pool,
            rng,
            args.pop_size,
            constraints=constraints,
            topology_mode=args.topology_mode,
        )
    else:
        arch = args.archive if args.archive else None
        pop = hybrid_population(
            agent_pool,
            rng,
            constraints,
            args.pop_size,
            arch,
            args.warm_k,
            topology_mode=args.topology_mode,
        )

    async def eval_fn(p, gen: int):
        """Bind the current configuration into an asynchronous evaluator."""
        return await evaluate_population(
            p,
            adapter,
            args.domain,
            llm_name,
            indices,
            pool,
            gen,
            agent_pool,
            sample_bar=sample_bar,
            eval_concurrency=args.eval_concurrency,
        )

    if args.generations > 0:
        pop, objs = await run_generations(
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
            llm_name=llm_name or "deepseek-chat",
            record_every=args.record_every,
            checkpoint_dir=checkpoint_dir,
        )
    else:
        objs = await eval_fn(pop, 0)

    print(
        f"samples={n_samples}, individuals={len(pop)}, init={args.init}, "
        f"selection={args.selection}, evolution_mode={args.evolution_mode}"
    )
    for i, obj in enumerate(objs):
        summary = summarize_objectives(obj, n_samples)
        print(
            f"  individual[{i}] mean_acc={summary['mean_acc']:.4f} "
            f"mean_cost={summary['mean_api_cost']:.6f} "
            f"mean_edges={summary['mean_num_edges']:.2f} objectives={obj}",
            flush=True,
        )
    print(f"execution_memory entries={len(pool.execution.entries)}", flush=True)

    save_run_outputs(
        out_dir,
        pop,
        objs,
        extra_stats={
            "split": args.split,
            "subset": args.subset,
            "start_index": start_index,
            "init": args.init,
            "topology_mode": args.topology_mode,
            "generations": args.generations,
            "task_count": n_samples,
            "selection": args.selection,
            "evolution_mode": args.evolution_mode,
            "top_k": args.top_k,
            "regular_offspring": args.regular_offspring,
            "control_offspring": args.control_offspring,
            "best_offspring": args.best_offspring,
            "pool_guided": not args.no_pool_guide,
            "record_every": args.record_every,
            "eval_concurrency": args.eval_concurrency,
        },
    )
    print(f"saved: {out_dir}", flush=True)


def main() -> None:
    """Synchronous entry point for the asynchronous main routine."""
    asyncio.run(amain())


if __name__ == "__main__":
    main()
