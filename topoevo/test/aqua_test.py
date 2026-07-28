"""AQuA test-time topology retrieval using prompt-generated generic TaskCards."""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import random
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from topoevo.datasets.aqua_dataset import (
    AQuADataset,
    filter_train_rows_against_questions,
    format_aqua_task,
    load_aqua_rows,
)

from topoevo.adapters.aqua import AQuAAdapter
from topoevo.train.aqua_train import aqua_choice_match
from topoevo.validation.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingProvider
from topoevo.validation.generic_need_encoder import encode_need
from topoevo.validation.library_builder import load_library, save_library
from topoevo.validation.output import write_json, write_jsonl
from topoevo.validation.records import CostProfile, TaskCard, TopologyRecord
from topoevo.validation.retrieval import retrieve_topology
from topoevo.validation.task_card_llm import PromptTaskCardBuilder


RETRIEVAL_METHODS = {"random_pareto", "query_only", "need_only", "hybrid", "hybrid_rerank"}


def _register_runtime() -> None:
    import topoevo.prompt.aqua_prompt_set  # noqa: F401
    import topoevo.agents.analyze_agent  # noqa: F401
    import topoevo.agents.math_solver_aqua  # noqa: F401
    import topoevo.agents.final_decision  # noqa: F401


async def build_library(
    train_results: str | Path,
    *,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_cache: str | Path | None = None,
    embedding_device: str = "auto",
    taskcard_model: str = "deepseek-chat",
    taskcard_cache: str | Path | None = None,
    support_k: int = 3,
) -> List[TopologyRecord]:
    provider = EmbeddingProvider(model=embedding_model, cache_path=embedding_cache, device=embedding_device)
    builder = PromptTaskCardBuilder(model_name=taskcard_model, cache_path=taskcard_cache)
    question_map = _build_train_question_map()
    records: List[TopologyRecord] = []
    for run_dir in _iter_run_dirs(train_results):
        stats_path = run_dir / "stats.json"
        if not stats_path.exists():
            continue
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        sampled_questions = [str(item) for item in (stats.get("sampled_questions", []) or []) if str(item).strip()]
        queries = [_lookup_query(question_map, question) for question in sampled_questions]
        for item in _load_record_items(run_dir):
            support_queries = _select_support_queries(item, queries, support_k=support_k)
            support_texts = support_queries or queries or sampled_questions or [run_dir.name]
            task_card = await builder.build_for_queries(
                support_texts,
                task_domain="aqua",
                task_type_hint="multiple_choice_math_reasoning_batch",
                answer_format_hint="multiple_choice_single",
                dataset_hint=(
                    "AQuA training support questions chosen for one retained topology. "
                    "These questions represent the topology's strongest support cases."
                ),
                label=f"{run_dir.name}:{item.get('source_kind', 'record')}:{item.get('index', 0)}",
            )
            z_sem = provider.embed(task_card.embedding_text("\n\n".join(support_texts)))
            z_need = encode_need(task_card)
            record = _record_from_item(run_dir, stats, item, task_card, z_need, z_sem, support_queries)
            if record is not None:
                records.append(record)
    return _dedupe_records(records)


async def run_aqua_test(args: argparse.Namespace) -> Dict[str, Any]:
    os.chdir(ROOT)
    _register_runtime()
    from topoevo.agent_pool import default_aqua_pool
    from topoevo.individual.individual import Genotype

    rng = random.Random(args.seed)
    agent_pool = default_aqua_pool()
    adapter = AQuAAdapter(split=args.split)
    dataset_rows = list(AQuADataset(split=args.split).rows)
    start_index = max(0, args.start_index)
    limit = max(0, min(args.limit, len(adapter) - start_index))
    indices = list(range(start_index, start_index + limit))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "config.json", vars(args))

    records: List[TopologyRecord] = []
    fixed_genotype: Optional[Genotype] = None
    embedding_provider: Optional[EmbeddingProvider] = None
    taskcard_builder = PromptTaskCardBuilder(
        model_name=args.taskcard_model,
        cache_path=args.taskcard_cache or str(out_dir / "taskcard_cache.json"),
    )

    if args.method == "fixed":
        if not args.genotype:
            raise ValueError("--genotype is required for --method fixed")
        fixed_genotype = Genotype.from_dict(json.loads(Path(args.genotype).read_text(encoding="utf-8")))
    else:
        library_path = Path(args.library) if args.library else out_dir / "library.jsonl"
        if args.library:
            records = load_library(library_path)
        elif args.train_results:
            records = await build_library(
                args.train_results,
                embedding_model=args.embedding_model,
                embedding_cache=args.embedding_cache or str(out_dir / "embedding_cache.json"),
                embedding_device=args.embedding_device,
                taskcard_model=args.taskcard_model,
                taskcard_cache=args.taskcard_cache or str(out_dir / "taskcard_cache.json"),
                support_k=args.support_k,
            )
            save_library(records, library_path)
        else:
            raise ValueError("Retrieval methods require --library or --train-results")
        embedding_provider = EmbeddingProvider(
            model=args.embedding_model,
            cache_path=args.embedding_cache or str(out_dir / "embedding_cache.json"),
            device=args.embedding_device,
        )

    traces: List[Dict[str, Any]] = []
    predictions: List[Dict[str, Any]] = []
    selected_records: Counter[str] = Counter()
    selected_topologies: Dict[str, Dict[str, Any]] = {}
    style_counts: Counter[str] = Counter()
    style_correct: Counter[str] = Counter()
    if fixed_genotype is not None:
        selected_topologies["fixed"] = fixed_genotype.to_dict()

    async def build_and_execute_one(pos: int, idx: int) -> Dict[str, Any]:
        row = dataset_rows[idx]
        query = format_aqua_task(row)
        task_card = await taskcard_builder.build_for_query(
            query,
            task_domain="aqua",
            task_type_hint="multiple_choice_math_reasoning",
            answer_format_hint="multiple_choice_single",
            dataset_hint="AQuA test sample with options A-E.",
        )
        selected_record_id = "fixed"
        selected_score = 0.0
        trace_row: Dict[str, Any] = {
            "task_index": idx,
            "task_card": task_card.to_dict(),
        }
        if fixed_genotype is not None:
            genotype = fixed_genotype
        else:
            assert embedding_provider is not None
            print(f"[aqua-test] selecting {pos}/{limit} idx={idx}", flush=True)
            z_sem = embedding_provider.embed(task_card.embedding_text(query))
            z_need = encode_need(task_card)
            retrieval_result = retrieve_topology(
                records,
                method=args.method,
                z_sem=z_sem,
                z_need=z_need,
                rng=rng,
                top_k=args.top_k,
                lambda_sem=args.lambda_sem,
                gamma_cost=args.gamma_cost,
            )
            genotype = retrieval_result.record.genotype
            selected_record_id = retrieval_result.record.record_id
            selected_score = retrieval_result.selected_score
            trace_row.update(
                {
                    "z_need": z_need,
                    "topk_records": retrieval_result.topk,
                    "final_record_id": selected_record_id,
                    "retrieval_scores": retrieval_result.retrieval_scores,
                    "rerank_scores": retrieval_result.rerank_scores,
                }
            )
            selected_topologies[selected_record_id] = retrieval_result.record.to_dict()
            print(
                f"[aqua-test] selected {pos}/{limit} idx={idx} "
                f"record={selected_record_id} score={selected_score:.4f}",
                flush=True,
            )

        selected_records[selected_record_id] += 1
        style = task_card.question_style
        style_counts[style] += 1
        job = {
            "pos": pos,
            "task_index": idx,
            "query": query,
            "gold": adapter.target_label(idx),
            "genotype": genotype,
            "selected_record_id": selected_record_id,
            "selected_score": selected_score,
            "question_style": style,
        }
        prediction = await _execute_job(job, args, agent_pool, completed=pos, total=limit)
        if prediction["correct"]:
            style_correct[style] += 1
        predictions.append(prediction)
        traces.append(trace_row)
        if embedding_provider is not None and args.evict_task_embedding:
            embedding_provider.evict(task_card.embedding_text(query))
        del task_card
        gc.collect()
        return prediction

    await _execute_streaming(indices, args.eval_concurrency, build_and_execute_one)
    predictions.sort(key=lambda row: row.pop("pos"))

    summary = _summary(args, predictions, selected_records, style_counts, style_correct, limit)
    write_json(out_dir / "validation_summary.json", summary)
    write_jsonl(out_dir / "validation_predictions.jsonl", predictions)
    write_jsonl(out_dir / "retrieval_trace.jsonl", traces)
    write_json(out_dir / "selected_topologies.json", selected_topologies)
    return summary


async def _execute_streaming(indices: Sequence[int], concurrency: int, build_and_execute_one) -> None:
    semaphore = asyncio.Semaphore(max(1, int(concurrency or 1)))

    async def run_one(pos: int, idx: int) -> Dict[str, Any]:
        async with semaphore:
            return await build_and_execute_one(pos, idx)

    await asyncio.gather(*(run_one(pos, idx) for pos, idx in enumerate(indices, start=1)))


async def _execute_job(
    job: Dict[str, Any],
    args: argparse.Namespace,
    agent_pool,
    completed: int,
    total: int,
) -> Dict[str, Any]:
    result = await _execute_genotype(job["genotype"], job["query"], args.domain, args.llm, agent_pool)
    pred = AQuADataset.postprocess_answer(result.answer)
    correct = aqua_choice_match(pred, job["gold"])
    cost_data = asdict(result.cost) if result.cost is not None else {}
    print(
        f"[aqua-test] {completed}/{total} idx={job['task_index']} style={job['question_style']} correct={correct}",
        flush=True,
    )
    return {
        "pos": job["pos"],
        "task_index": job["task_index"],
        "gold": job["gold"],
        "pred": pred,
        "correct": correct,
        "answer_raw": result.answer,
        "question_style": job["question_style"],
        "selected_record_id": job["selected_record_id"],
        "selected_score": job["selected_score"],
        "num_agents": len(job["genotype"].agent_names),
        "cost": cost_data,
    }


async def _execute_genotype(genotype, query: str, domain: str, llm_name: str, agent_pool) -> Any:
    from topoevo.graph.graph import Graph

    resolved = genotype.with_pool_resolved(agent_pool)
    graph = Graph.from_individual(resolved.to_execution_individual(), domain=domain, llm_name=llm_name or None)
    return await graph.run(_task_input(query))


def _task_input(query: str):
    from topoevo.graph.execution_types import TaskInput

    return TaskInput(task=query, metadata={"dataset": "AQuA"})


def _summary(
    args: argparse.Namespace,
    predictions: List[Dict[str, Any]],
    selected_records: Counter[str],
    style_counts: Counter[str],
    style_correct: Counter[str],
    total: int,
) -> Dict[str, Any]:
    correct = sum(1 for row in predictions if row["correct"])
    costs = [row.get("cost", {}) or {} for row in predictions]
    accuracy_by_style = {
        style: {
            "correct": int(style_correct[style]),
            "total": int(style_counts[style]),
            "accuracy": (style_correct[style] / style_counts[style]) if style_counts[style] else 0.0,
        }
        for style in sorted(style_counts)
    }
    return {
        "method": args.method,
        "split": args.split,
        "start_index": args.start_index,
        "limit": args.limit,
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "mean_api_cost": _mean(float(c.get("api_cost", 0.0) or 0.0) for c in costs),
        "mean_num_edges": _mean(float(c.get("num_spatial_edges", 0.0) or 0.0) for c in costs),
        "mean_num_agents": _mean(float(row.get("num_agents", 0.0) or 0.0) for row in predictions),
        "mean_num_rounds": _mean(float(c.get("num_rounds", 0.0) or 0.0) for c in costs),
        "selected_record_count": len(selected_records),
        "selected_record_distribution": dict(selected_records),
        "accuracy_by_style": accuracy_by_style,
    }


def _build_train_question_map() -> Dict[str, Dict[str, Any]]:
    train_rows = load_aqua_rows("train")
    test_rows = load_aqua_rows("test")
    filtered = filter_train_rows_against_questions(train_rows, [row["question"] for row in test_rows])
    return {str(row.get("question", "")): row for row in filtered}


def _lookup_query(question_map: Dict[str, Dict[str, Any]], question: str) -> str:
    row = question_map.get(str(question))
    if row is None:
        return str(question)
    return format_aqua_task(row)


def _iter_run_dirs(root: str | Path) -> Iterable[Path]:
    path = Path(root)
    if (path / "stats.json").exists():
        yield path
        return
    for child in sorted(path.iterdir()):
        if child.is_dir() and (child / "stats.json").exists():
            yield child


def _load_record_items(run_dir: Path) -> List[Dict[str, Any]]:
    retained_path = run_dir / "retained_topology_records.json"
    if retained_path.exists():
        return list(json.loads(retained_path.read_text(encoding="utf-8")))
    pareto_path = run_dir / "pareto_records.json"
    if pareto_path.exists():
        return list(json.loads(pareto_path.read_text(encoding="utf-8")))
    return []


def _select_support_queries(
    item: Dict[str, Any],
    queries: Sequence[str],
    *,
    support_k: int,
) -> List[str]:
    k = max(1, int(support_k or 1))
    task_hits = [float(x) for x in (item.get("task_hits", []) or [])]
    if not queries:
        return []
    exact_indices = [idx for idx, hit in enumerate(task_hits[: len(queries)]) if hit >= 1.0]
    if exact_indices:
        return [queries[idx] for idx in exact_indices[:k]]
    ranked_indices = sorted(
        range(min(len(task_hits), len(queries))),
        key=lambda idx: (task_hits[idx], -idx),
        reverse=True,
    )
    if not ranked_indices:
        return list(queries[:k])
    return [queries[idx] for idx in ranked_indices[:k]]


def _record_from_item(
    run_dir: Path,
    stats: Dict[str, Any],
    item: Dict[str, Any],
    task_card: TaskCard,
    z_need: Sequence[float],
    z_sem: Sequence[float],
    support_queries: Sequence[str],
) -> Optional[TopologyRecord]:
    from topoevo.individual.individual import Genotype

    if "genotype" not in item:
        return None
    genotype = Genotype.from_dict(item["genotype"])
    summary = dict(item.get("summary", {}) or {})
    record_kind = str(item.get("source_kind", "retained"))
    return TopologyRecord(
        record_id=f"{run_dir.name}:{record_kind}:{int(item.get('index', 0))}",
        source_dir=str(run_dir),
        source_kind=record_kind,
        genotype=genotype,
        agent_entry_ids=list(genotype.agent_entry_ids),
        spatial_edges=[list(edge) for edge in genotype.spatial_edges],
        num_agents=len(genotype.agent_names),
        num_edges=len(genotype.spatial_edges),
        num_rounds=int(genotype.num_rounds),
        decision_method=genotype.decision_method,
        fitness_vector=[float(x) for x in (item.get("objectives", []) or [])],
        summary=summary,
        cost_profile=CostProfile(
            mean_api_cost=float(summary.get("mean_api_cost", 0.0) or 0.0),
            mean_num_edges=float(summary.get("mean_num_edges", len(genotype.spatial_edges)) or len(genotype.spatial_edges)),
            num_agents=len(genotype.agent_names),
            num_edges=len(genotype.spatial_edges),
            num_rounds=int(genotype.num_rounds),
        ),
        task_card=task_card,
        z_sem=list(z_sem),
        z_need=list(z_need),
        successful_cases=[
            {
                "split": "train",
                "start_index": stats.get("start_index", 0),
                "task_count": stats.get("task_count", 0),
                "support_query_count": len(support_queries),
                "support_queries": list(support_queries),
                "task_hits": list(item.get("task_hits", []) or []),
            }
        ],
    )


def _dedupe_records(records: Sequence[TopologyRecord]) -> List[TopologyRecord]:
    by_signature: Dict[str, TopologyRecord] = {}
    for record in records:
        sig = json.dumps(record.genotype.to_dict(), sort_keys=True, ensure_ascii=False)
        existing = by_signature.get(sig)
        if existing is None:
            by_signature[sig] = record
            continue
        existing.successful_cases.extend(record.successful_cases)
        if _record_rank(record) > _record_rank(existing):
            record.successful_cases = existing.successful_cases
            by_signature[sig] = record
    return list(by_signature.values())


def _record_rank(record: TopologyRecord) -> tuple[float, int, float]:
    kind_priority = {"task_elite": 3, "best": 2, "pareto_diverse": 1, "pareto": 1, "retained": 1}
    return (
        float(record.summary.get("mean_acc", 0.0) or 0.0),
        kind_priority.get(record.source_kind, 0),
        -float(record.summary.get("mean_api_cost", 0.0) or 0.0),
    )


def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AQuA test-time topology retrieval with generic TaskCards.")
    parser.add_argument("--method", default="hybrid_rerank", choices=("fixed", *sorted(RETRIEVAL_METHODS)))
    parser.add_argument("--genotype", default="", help="Path to best_genotype.json for fixed evaluation.")
    parser.add_argument("--library", default="", help="Existing library.jsonl for retrieval methods.")
    parser.add_argument("--train-results", default="", help="AQuA training results directory used to build library if needed.")
    parser.add_argument("--split", default="test", choices=("train", "dev", "test"))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--domain", default="aqua")
    parser.add_argument("--llm", default="deepseek-chat")
    parser.add_argument("--taskcard-model", default="deepseek-chat")
    parser.add_argument("--taskcard-cache", default="")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--lambda-sem", type=float, default=0.5)
    parser.add_argument("--gamma-cost", type=float, default=0.1)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-cache", default="")
    parser.add_argument("--embedding-device", default="auto", help="auto, cpu, cuda, cuda:0, cuda:1, or cuda1")
    parser.add_argument("--eval-concurrency", type=int, default=10)
    parser.add_argument("--support-k", type=int, default=3, help="Maximum number of support questions per topology when building the library.")
    parser.add_argument(
        "--evict-task-embedding",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evict each query embedding after the task finishes to keep cache size bounded.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = asyncio.run(run_aqua_test(args))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
