"""HumanEval test-time topology retrieval using prompt-generated generic TaskCards."""
from __future__ import annotations

import argparse
import asyncio
import ast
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

from topoevo.datasets.humaneval_dataset import (
    DATA_PATH,
    HumanEvalDataset,
    format_humaneval_task,
    load_humaneval_rows,
    split_humaneval_rows,
)

from topoevo.adapters.humaneval import HumanEvalAdapter
from topoevo.validation.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingProvider
from topoevo.validation.generic_need_encoder import encode_need
from topoevo.validation.library_builder import load_library, save_library
from topoevo.validation.output import write_json, write_jsonl
from topoevo.validation.records import CostProfile, TaskCard, TopologyRecord
from topoevo.validation.retrieval import retrieve_topology
from topoevo.validation.task_card_llm import PromptTaskCardBuilder


RETRIEVAL_METHODS = {"random_pareto", "query_only", "need_only", "hybrid", "hybrid_rerank"}
HUMANEVAL_DIRECT_CODING_ENTRY_IDS = {
    "humaneval_programming_expert",
    "humaneval_bug_fixer",
}


def _register_runtime() -> None:
    import topoevo.prompt.humaneval_prompt_set  # noqa: F401
    import topoevo.agents.analyze_agent  # noqa: F401
    import topoevo.agents.code_writing  # noqa: F401
    import topoevo.agents.final_decision  # noqa: F401


async def build_library(
    train_results: str | Path,
    *,
    dataset_json: str | Path = DATA_PATH,
    split_seed: int = 42,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_cache: str | Path | None = None,
    embedding_device: str = "auto",
    taskcard_model: str = "deepseek-chat",
    taskcard_cache: str | Path | None = None,
    support_k: int = 3,
) -> List[TopologyRecord]:
    provider = EmbeddingProvider(model=embedding_model, cache_path=embedding_cache, device=embedding_device)
    builder = PromptTaskCardBuilder(model_name=taskcard_model, cache_path=taskcard_cache)
    name_to_query = _build_train_name_map(dataset_json, split_seed=split_seed)
    records: List[TopologyRecord] = []
    for run_dir in _iter_run_dirs(train_results):
        stats_path = run_dir / "stats.json"
        if not stats_path.exists():
            continue
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        sampled_names = [str(item) for item in (stats.get("sampled_task_names", []) or []) if str(item).strip()]
        queries = [_lookup_query(name_to_query, name) for name in sampled_names]
        for item in _load_record_items(run_dir):
            support_queries = _select_support_queries(item, queries, support_k=support_k)
            support_texts = support_queries or queries or sampled_names or [run_dir.name]
            task_card = await builder.build_for_queries(
                support_texts,
                task_domain="humaneval",
                task_type_hint="python_code_generation_batch",
                answer_format_hint="free_form",
                dataset_hint=(
                    "HumanEval training support prompts chosen for one retained topology. "
                    "These are Python function implementation tasks with hidden tests."
                ),
                label=f"{run_dir.name}:{item.get('source_kind', 'record')}:{item.get('index', 0)}",
            )
            z_sem = provider.embed(task_card.embedding_text("\n\n".join(support_texts)))
            z_need = encode_need(task_card)
            record = _record_from_item(run_dir, stats, item, task_card, z_need, z_sem, support_queries)
            if record is not None:
                records.append(record)
    return _dedupe_records(records)


async def run_humaneval_test(args: argparse.Namespace) -> Dict[str, Any]:
    os.chdir(ROOT)
    _register_runtime()
    from topoevo.agent_pool import default_humaneval_pool
    from topoevo.individual.individual import Genotype

    rng = random.Random(args.seed)
    agent_pool = default_humaneval_pool()
    eval_rows = _load_eval_rows(args.dataset_json, args.split, split_seed=args.split_seed)
    adapter = HumanEvalAdapter(rows=eval_rows, path=args.dataset_json)
    dataset_rows = list(HumanEvalDataset(rows=eval_rows, path=args.dataset_json).rows)
    start_index = max(0, args.start_index)
    limit = max(0, min(args.limit, len(adapter) - start_index))
    indices = list(range(start_index, start_index + limit))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "config.json", vars(args))

    records: List[TopologyRecord] = []
    fixed_genotype: Optional[Genotype] = None
    embedding_provider: Optional[EmbeddingProvider] = None
    library_record_count_before_filter = 0
    library_record_count_after_filter = 0
    record_by_id: Dict[str, TopologyRecord] = {}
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
                dataset_json=args.dataset_json,
                split_seed=args.split_seed,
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
        library_record_count_before_filter = len(records)
        records = _filter_humaneval_records(records, require_direct_coding_agent=args.require_direct_coding_agent)
        library_record_count_after_filter = len(records)
        if not records:
            raise ValueError("HumanEval retrieval library is empty after applying direct-coding-agent filter")
        record_by_id = {record.record_id: record for record in records}
        print(
            f"[humaneval-test] library records before filter={library_record_count_before_filter} "
            f"after filter={library_record_count_after_filter} "
            f"require_direct_coding_agent={args.require_direct_coding_agent}",
            flush=True,
        )
        if not args.library:
            save_library(records, library_path)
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
        query = format_humaneval_task(row)
        task_card = await taskcard_builder.build_for_query(
            query,
            task_domain="humaneval",
            task_type_hint="python_code_generation",
            answer_format_hint="free_form",
            dataset_hint="HumanEval Python function implementation task with hidden tests.",
        )
        selected_record_id = "fixed"
        selected_score = 0.0
        trace_row: Dict[str, Any] = {
            "task_index": idx,
            "task_name": str(row.get("name", "")),
            "task_card": task_card.to_dict(),
        }
        if fixed_genotype is not None:
            genotype = fixed_genotype
            candidate_record_ids = ["fixed"]
        else:
            assert embedding_provider is not None
            print(f"[humaneval-test] selecting {pos}/{limit} idx={idx}", flush=True)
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
            candidate_record_ids = [selected_record_id]
            candidate_record_ids.extend(
                item["record_id"]
                for item in retrieval_result.topk
                if item["record_id"] != selected_record_id and item["record_id"] in record_by_id
            )
            print(
                f"[humaneval-test] selected {pos}/{limit} idx={idx} "
                f"record={selected_record_id} score={selected_score:.4f}",
                flush=True,
            )

        style = task_card.question_style
        style_counts[style] += 1
        attempted_records: List[str] = []
        prediction: Optional[Dict[str, Any]] = None
        for attempt_idx, candidate_record_id in enumerate(candidate_record_ids, start=1):
            if fixed_genotype is not None:
                genotype = fixed_genotype
                candidate_score = 0.0
            else:
                candidate_record = record_by_id[candidate_record_id]
                genotype = candidate_record.genotype
                candidate_score = selected_score if candidate_record_id == selected_record_id else 0.0
                selected_topologies[candidate_record_id] = candidate_record.to_dict()
            attempted_records.append(candidate_record_id)
            job = {
                "pos": pos,
                "task_index": idx,
                "task_name": str(row.get("name", "")),
                "entry_point": str(row.get("entry_point", "")),
                "query": query,
                "gold": adapter.target_label(idx),
                "genotype": genotype,
                "selected_record_id": candidate_record_id,
                "selected_score": candidate_score,
                "question_style": style,
            }
            prediction = await _execute_job(job, args, agent_pool, completed=pos, total=limit)
            if (
                fixed_genotype is not None
                or not args.retry_on_incomplete_code
                or not _prediction_needs_topology_retry(prediction)
                or attempt_idx >= len(candidate_record_ids)
            ):
                break
            print(
                f"[humaneval-test] retry topology {pos}/{limit} idx={idx} "
                f"from={candidate_record_id} to={candidate_record_ids[attempt_idx]} "
                f"reason={prediction.get('feedback', '') or 'incomplete_code'}",
                flush=True,
            )
        assert prediction is not None
        prediction["attempted_record_ids"] = attempted_records
        prediction["topology_retry_count"] = max(0, len(attempted_records) - 1)
        selected_records[str(prediction["selected_record_id"])] += 1
        if prediction["correct"]:
            style_correct[style] += 1
        predictions.append(prediction)
        trace_row["attempted_record_ids"] = attempted_records
        trace_row["final_record_id"] = str(prediction["selected_record_id"])
        traces.append(trace_row)
        if embedding_provider is not None and args.evict_task_embedding:
            embedding_provider.evict(task_card.embedding_text(query))
        del task_card
        gc.collect()
        return prediction

    await _execute_streaming(indices, args.eval_concurrency, build_and_execute_one)
    predictions.sort(key=lambda row: row.pop("pos"))

    summary = _summary(
        args,
        predictions,
        selected_records,
        style_counts,
        style_correct,
        limit,
        library_record_count_before_filter=library_record_count_before_filter,
        library_record_count_after_filter=library_record_count_after_filter,
    )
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


def _evaluate_humaneval_prediction(code: str, target: Dict[str, str], timeout: int) -> tuple[bool, str]:
    from topoevo.tools.coding.python_executor import PyExecutor

    test = str(target.get("test", ""))
    if not code.strip():
        return False, "empty_code"
    if not _has_complete_code_implementation(code, target):
        return False, "incomplete_code"
    ok, feedback, _ = PyExecutor().execute(code, [test], timeout=timeout)
    return bool(ok), feedback


async def _execute_job(job: Dict[str, Any], args: argparse.Namespace, agent_pool, completed: int, total: int) -> Dict[str, Any]:
    error = ""
    failed = False
    answer_raw: Any = []
    feedback = ""
    try:
        result = await _execute_genotype(job["genotype"], job["query"], args.domain, args.llm, agent_pool)
        answer_raw = result.answer
        pred = HumanEvalDataset.postprocess_answer(result.answer)
        correct, feedback = _evaluate_humaneval_prediction(pred, job["gold"], timeout=args.eval_timeout)
        cost_data = asdict(result.cost) if result.cost is not None else {}
    except Exception as exc:
        failed = True
        error = f"{type(exc).__name__}: {exc}"
        pred = ""
        correct = False
        cost_data = {
            "api_cost": 0.0,
            "num_spatial_edges": len(job["genotype"].spatial_edges),
            "num_rounds": int(job["genotype"].num_rounds),
        }
        print(
            f"[humaneval-test] graph error {completed}/{total} idx={job['task_index']} "
            f"record={job['selected_record_id']} error={error}",
            flush=True,
        )
    print(
        f"[humaneval-test] {completed}/{total} idx={job['task_index']} "
        f"name={job['task_name']} style={job['question_style']} correct={correct}",
        flush=True,
    )
    return {
        "pos": job["pos"],
        "task_index": job["task_index"],
        "task_name": job["task_name"],
        "entry_point": job["entry_point"],
        "gold": job["gold"],
        "pred": pred,
        "correct": correct,
        "answer_raw": answer_raw,
        "feedback": feedback,
        "question_style": job["question_style"],
        "selected_record_id": job["selected_record_id"],
        "selected_score": job["selected_score"],
        "num_agents": len(job["genotype"].agent_names),
        "cost": cost_data,
        "failed": failed,
        "error": error,
    }


async def _execute_genotype(genotype, query: str, domain: str, llm_name: str, agent_pool) -> Any:
    from topoevo.graph.execution_types import TaskInput
    from topoevo.graph.graph import Graph

    resolved = genotype.with_pool_resolved(agent_pool)
    graph = Graph.from_individual(resolved.to_execution_individual(), domain=domain, llm_name=llm_name or None)
    return await graph.run(TaskInput(task=query, metadata={"dataset": "HumanEval"}))


def _summary(
    args: argparse.Namespace,
    predictions: List[Dict[str, Any]],
    selected_records: Counter[str],
    style_counts: Counter[str],
    style_correct: Counter[str],
    total: int,
    *,
    library_record_count_before_filter: int,
    library_record_count_after_filter: int,
) -> Dict[str, Any]:
    attempted_total = len(predictions) if predictions else total
    failed_predictions = [row for row in predictions if row.get("failed")]
    scored_predictions = [row for row in predictions if not row.get("failed")]
    correct = sum(1 for row in scored_predictions if row["correct"])
    scored_total = len(scored_predictions)
    costs = [row.get("cost", {}) or {} for row in scored_predictions]
    scored_selected_records = Counter(str(row.get("selected_record_id", "")) for row in scored_predictions)
    scored_style_counts = Counter(str(row.get("question_style", "unknown") or "unknown") for row in scored_predictions)
    scored_style_correct = Counter(
        str(row.get("question_style", "unknown") or "unknown") for row in scored_predictions if row["correct"]
    )
    return {
        "method": args.method,
        "split": args.split,
        "split_seed": args.split_seed,
        "start_index": args.start_index,
        "limit": args.limit,
        "accuracy": correct / scored_total if scored_total else 0.0,
        "correct": correct,
        "total": scored_total,
        "attempted_total": attempted_total,
        "api_failed": len(failed_predictions),
        "api_failure_rate": (len(failed_predictions) / attempted_total) if attempted_total else 0.0,
        "excluded_from_scoring": len(failed_predictions),
        "mean_api_cost": _mean(float(c.get("api_cost", 0.0) or 0.0) for c in costs),
        "mean_num_edges": _mean(float(c.get("num_spatial_edges", 0.0) or 0.0) for c in costs),
        "mean_num_agents": _mean(float(row.get("num_agents", 0.0) or 0.0) for row in scored_predictions),
        "mean_num_rounds": _mean(float(c.get("num_rounds", 0.0) or 0.0) for c in costs),
        "require_direct_coding_agent": bool(args.require_direct_coding_agent),
        "retry_on_incomplete_code": bool(args.retry_on_incomplete_code),
        "library_record_count_before_filter": library_record_count_before_filter,
        "library_record_count_after_filter": library_record_count_after_filter,
        "mean_topology_retry_count": _mean(float(row.get("topology_retry_count", 0.0) or 0.0) for row in predictions),
        "selected_record_count": len(scored_selected_records),
        "selected_record_distribution": dict(scored_selected_records),
        "accuracy_by_style": _accuracy_breakdown(scored_style_counts, scored_style_correct),
    }


def _load_eval_rows(dataset_json: str, split: str, *, split_seed: int) -> List[Dict[str, Any]]:
    rows = load_humaneval_rows(dataset_json)
    train_rows, test_rows = split_humaneval_rows(rows, seed=split_seed, train_size=50)
    if split == "train":
        return train_rows
    if split == "test":
        return test_rows
    raise ValueError(f"Unsupported HumanEval split: {split}")


def _build_train_name_map(dataset_json: str, *, split_seed: int) -> Dict[str, str]:
    rows = load_humaneval_rows(dataset_json)
    train_rows, _ = split_humaneval_rows(rows, seed=split_seed, train_size=50)
    return {str(row.get("name", "")): format_humaneval_task(row) for row in train_rows}


def _lookup_query(name_to_query: Dict[str, str], task_name: str) -> str:
    return name_to_query.get(str(task_name), str(task_name))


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


def _select_support_queries(item: Dict[str, Any], queries: Sequence[str], *, support_k: int) -> List[str]:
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


def _filter_humaneval_records(
    records: Sequence[TopologyRecord],
    *,
    require_direct_coding_agent: bool,
) -> List[TopologyRecord]:
    if not require_direct_coding_agent:
        return list(records)
    return [record for record in records if _has_direct_coding_agent(record)]


def _has_direct_coding_agent(record: TopologyRecord) -> bool:
    return any(agent_id in HUMANEVAL_DIRECT_CODING_ENTRY_IDS for agent_id in record.agent_entry_ids)


def _record_rank(record: TopologyRecord) -> tuple[float, int, float]:
    kind_priority = {"task_elite": 3, "best": 2, "pareto_diverse": 1, "pareto": 1, "retained": 1}
    return (
        float(record.summary.get("mean_acc", 0.0) or 0.0),
        kind_priority.get(record.source_kind, 0),
        -float(record.summary.get("mean_api_cost", 0.0) or 0.0),
    )


def _has_complete_code_implementation(code: str, target: Dict[str, str]) -> bool:
    if not code.strip():
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    entry_point = str(target.get("entry_point", "") or "").strip()
    if not entry_point:
        return True
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point:
            return True
    return False


def _prediction_needs_topology_retry(prediction: Dict[str, Any]) -> bool:
    if prediction.get("failed"):
        return False
    feedback = str(prediction.get("feedback", "") or "")
    return feedback in {"empty_code", "incomplete_code"}


def _accuracy_breakdown(counts: Counter[str], correct: Counter[str]) -> Dict[str, Dict[str, float]]:
    return {
        key: {
            "correct": int(correct[key]),
            "total": int(counts[key]),
            "accuracy": (correct[key] / counts[key]) if counts[key] else 0.0,
        }
        for key in sorted(counts)
    }


def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HumanEval test-time topology retrieval with generic TaskCards.")
    parser.add_argument("--method", default="hybrid_rerank", choices=("fixed", *sorted(RETRIEVAL_METHODS)))
    parser.add_argument("--genotype", default="", help="Path to best_genotype.json for fixed evaluation.")
    parser.add_argument("--library", default="", help="Existing library.jsonl for retrieval methods.")
    parser.add_argument("--train-results", default="", help="HumanEval training results directory used to build library if needed.")
    parser.add_argument("--dataset-json", default=str(DATA_PATH))
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--domain", default="humaneval")
    parser.add_argument("--llm", default="deepseek-chat")
    parser.add_argument("--taskcard-model", default="deepseek-chat")
    parser.add_argument("--taskcard-cache", default="")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--lambda-sem", type=float, default=0.5)
    parser.add_argument("--gamma-cost", type=float, default=0.1)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-cache", default="")
    parser.add_argument("--embedding-device", default="auto")
    parser.add_argument("--eval-concurrency", type=int, default=10)
    parser.add_argument("--eval-timeout", type=int, default=100)
    parser.add_argument("--support-k", type=int, default=3)
    parser.add_argument("--evict-task-embedding", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-direct-coding-agent", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--retry-on-incomplete-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = asyncio.run(run_humaneval_test(args))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
