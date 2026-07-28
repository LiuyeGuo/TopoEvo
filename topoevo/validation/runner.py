"""Validation runner for fixed and retrieval-selected MMLU topologies."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import gc
import random
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from topoevo.evaluation import mmlu_choice_match
from topoevo.validation.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingProvider
from topoevo.validation.library_builder import build_library, load_library, save_library
from topoevo.validation.need_encoder import encode_need
from topoevo.validation.output import write_json, write_jsonl
from topoevo.validation.records import RetrievalResult, TopologyRecord
from topoevo.validation.retrieval import retrieve_topology
from topoevo.validation.task_card import MMLUValidationRows, build_task_card


RETRIEVAL_METHODS = {"random_pareto", "query_only", "need_only", "hybrid", "hybrid_rerank"}
MIN_DEPLOYMENT_SUPPORT = 2


def _register_runtime() -> None:
    import topoevo.prompt.mmlu_prompt_set  # noqa: F401
    import topoevo.agents.analyze_agent  # noqa: F401
    import topoevo.agents.option_eliminator  # noqa: F401
    import topoevo.agents.code_writing  # noqa: F401
    import topoevo.agents.final_decision  # noqa: F401


async def run_validation(args: argparse.Namespace) -> Dict[str, Any]:
    os.chdir(ROOT)
    _register_runtime()
    from topoevo.agent_pool import default_mmlu_pool
    from topoevo.individual.individual import Genotype

    rng = random.Random(args.seed)
    agent_pool = default_mmlu_pool()
    dataset = MMLUValidationRows(split=args.split, subset=args.subset)
    start_index = max(0, args.start_index)
    limit = max(0, min(args.limit, len(dataset) - start_index))
    indices = list(range(start_index, start_index + limit))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "config.json", vars(args))

    records: List[TopologyRecord] = []
    fixed_genotype: Optional[Genotype] = None
    embedding_provider: Optional[EmbeddingProvider] = None

    if args.method == "fixed":
        if not args.genotype:
            raise ValueError("--genotype is required for --method fixed")
        fixed_genotype = Genotype.from_dict(json.loads(Path(args.genotype).read_text(encoding="utf-8")))
    else:
        library_path = Path(args.library) if args.library else out_dir / "library.jsonl"
        if args.library:
            records = load_library(library_path)
        elif args.train_results:
            cache_path = args.embedding_cache or str(out_dir / "embedding_cache.json")
            records = build_library(
                args.train_results,
                split=args.train_split,
                subset=args.train_subset,
                embedding_model=args.embedding_model,
                embedding_cache=cache_path,
                embedding_device=args.embedding_device,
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
    selected_records: Counter[str] = Counter()
    selected_topologies: Dict[str, Dict[str, Any]] = {}
    if fixed_genotype is not None:
        selected_topologies["fixed"] = fixed_genotype.to_dict()

    async def build_and_execute_one(pos: int, idx: int) -> Dict[str, Any]:
        row = dataset[idx]
        task_card = build_task_card(row)
        trace_row: Optional[Dict[str, Any]] = None
        embedding_text: Optional[str] = None
        if args.method == "fixed":
            assert fixed_genotype is not None
            genotype = fixed_genotype
            selected_record_id = "fixed"
            selected_score = 0.0
        else:
            assert embedding_provider is not None
            embedding_text = task_card.embedding_text(task_card.original_query)
            print(
                f"[validation] selecting {pos}/{limit} idx={idx} subject={row.subject}",
                flush=True,
            )
            z_sem = embedding_provider.embed(embedding_text)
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
            trace_row = {
                "task_index": idx,
                "task_card": task_card.to_dict(),
                "z_need": z_need,
                "topk_records": retrieval_result.topk,
                "final_record_id": selected_record_id,
                "retrieval_scores": retrieval_result.retrieval_scores,
                "rerank_scores": retrieval_result.rerank_scores,
            }
            selected_topologies[selected_record_id] = retrieval_result.record.to_dict()
            print(
                f"[validation] selected {pos}/{limit} idx={idx} "
                f"record={selected_record_id} score={selected_score:.4f}",
                flush=True,
            )

        selected_records[selected_record_id] += 1
        job = {
            "pos": pos,
            "task_index": idx,
            "subject": row.subject,
            "gold": dataset.target_label(idx),
            "task_input": dataset.task_input(idx),
            "genotype": genotype,
            "selected_record_id": selected_record_id,
            "selected_score": selected_score,
        }
        prediction = await _execute_job(
            job,
            args,
            agent_pool,
            completed=pos,
            total=limit,
        )
        if trace_row is not None:
            traces.append(trace_row)
        if embedding_provider is not None and embedding_text is not None and args.evict_task_embedding:
            embedding_provider.evict(embedding_text)
        del task_card
        gc.collect()
        return prediction

    predictions = await _execute_streaming(indices, args, build_and_execute_one)

    summary = _summary(args, predictions, selected_records, limit)
    write_json(out_dir / "validation_summary.json", summary)
    write_jsonl(out_dir / "validation_predictions.jsonl", predictions)
    write_jsonl(out_dir / "retrieval_trace.jsonl", traces)
    write_json(out_dir / "selected_topologies.json", selected_topologies)
    if records:
        _write_deployment_pool(out_dir, records, predictions, traces, summary)
    return summary


async def _execute_streaming(indices: List[int], args: argparse.Namespace, build_and_execute_one) -> List[Dict[str, Any]]:
    concurrency = max(1, int(getattr(args, "eval_concurrency", 1) or 1))
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(pos: int, idx: int) -> Dict[str, Any]:
        async with semaphore:
            return await build_and_execute_one(pos, idx)

    predictions = await asyncio.gather(*(run_one(pos, idx) for pos, idx in enumerate(indices, start=1)))
    predictions.sort(key=lambda row: row.pop("pos"))
    return predictions


async def _execute_job(
    job: Dict[str, Any],
    args: argparse.Namespace,
    agent_pool,
    completed: int,
    total: int,
) -> Dict[str, Any]:
    result = await _execute_genotype(
        job["genotype"],
        job["task_input"],
        args.domain,
        args.llm,
        agent_pool,
    )
    pred = MMLUValidationRows.postprocess_prediction(result.answer)
    correct = mmlu_choice_match(pred, job["gold"])
    cost_data = asdict(result.cost) if result.cost is not None else {}
    print(
        f"[validation] {completed}/{total} idx={job['task_index']} "
        f"subject={job['subject']} correct={correct}",
        flush=True,
    )
    return {
        "pos": job["pos"],
        "task_index": job["task_index"],
        "subject": job["subject"],
        "gold": job["gold"],
        "pred": pred,
        "correct": correct,
        "answer_raw": result.answer,
        "selected_record_id": job["selected_record_id"],
        "selected_score": job["selected_score"],
        "num_agents": len(job["genotype"].agent_names),
        "cost": cost_data,
    }


async def _execute_genotype(genotype: Genotype, task_input, domain: str, llm_name: str, agent_pool) -> Any:
    from topoevo.graph.graph import Graph

    resolved = genotype.with_pool_resolved(agent_pool)
    graph = Graph.from_individual(resolved.to_execution_individual(), domain=domain, llm_name=llm_name or None)
    return await graph.run(task_input)


def _summary(args, predictions: List[Dict[str, Any]], selected_records: Counter[str], total: int) -> Dict[str, Any]:
    correct = sum(1 for row in predictions if row["correct"])
    costs = [row.get("cost", {}) or {} for row in predictions]
    mean_api_cost = _mean(float(c.get("api_cost", 0.0) or 0.0) for c in costs)
    mean_edges = _mean(float(c.get("num_spatial_edges", 0.0) or 0.0) for c in costs)
    mean_rounds = _mean(float(c.get("num_rounds", 0.0) or 0.0) for c in costs)
    mean_agents = _mean(float(row.get("num_agents", 0.0) or 0.0) for row in predictions)
    subject_counts: Dict[str, List[int]] = {}
    for row in predictions:
        bucket = subject_counts.setdefault(row["subject"], [0, 0])
        bucket[1] += 1
        if row["correct"]:
            bucket[0] += 1
    accuracy_by_subject = {
        subject: {"correct": c, "total": n, "accuracy": c / n if n else 0.0}
        for subject, (c, n) in sorted(subject_counts.items())
    }
    return {
        "method": args.method,
        "split": args.split,
        "start_index": args.start_index,
        "limit": args.limit,
        "subject_filter": args.subset,
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "mean_api_cost": mean_api_cost,
        "mean_num_edges": mean_edges,
        "mean_num_agents": mean_agents,
        "mean_num_rounds": mean_rounds,
        "selected_record_count": len(selected_records),
        "selected_record_distribution": dict(selected_records),
        "accuracy_by_subject": accuracy_by_subject,
    }


def _write_deployment_pool(
    out_dir: Path,
    records: List[TopologyRecord],
    predictions: List[Dict[str, Any]],
    traces: List[Dict[str, Any]],
    summary: Dict[str, Any],
) -> None:
    record_by_id = {record.record_id: record for record in records}
    trace_by_idx = {int(row["task_index"]): row for row in traces if "task_index" in row}
    stats: Dict[str, Dict[str, Any]] = {}
    subject_best: Dict[str, tuple[float, int, str]] = {}
    style_best: Dict[str, tuple[float, int, str]] = {}

    for row in predictions:
        rid = str(row.get("selected_record_id", ""))
        if rid not in record_by_id:
            continue
        bucket = stats.setdefault(
            rid,
            {
                "correct": 0,
                "total": 0,
                "subjects": {},
                "styles": {},
            },
        )
        correct = bool(row.get("correct"))
        bucket["total"] += 1
        bucket["correct"] += int(correct)
        subject = str(row.get("subject", ""))
        subject_row = bucket["subjects"].setdefault(subject, {"correct": 0, "total": 0})
        subject_row["total"] += 1
        subject_row["correct"] += int(correct)
        trace = trace_by_idx.get(int(row.get("task_index", -1)))
        style = "unknown"
        if trace:
            style = str((trace.get("task_card") or {}).get("question_style", "unknown"))
        style_row = bucket["styles"].setdefault(style, {"correct": 0, "total": 0})
        style_row["total"] += 1
        style_row["correct"] += int(correct)

    for rid, data in stats.items():
        acc = data["correct"] / data["total"] if data["total"] else 0.0
        data["accuracy"] = acc
        for subject, subject_row in data["subjects"].items():
            subject_acc = subject_row["correct"] / subject_row["total"] if subject_row["total"] else 0.0
            subject_row["accuracy"] = subject_acc
            if int(subject_row["total"]) < MIN_DEPLOYMENT_SUPPORT:
                continue
            current = subject_best.get(subject)
            candidate = (subject_acc, subject_row["total"], rid)
            if current is None or candidate > current:
                subject_best[subject] = candidate
        for style, style_row in data["styles"].items():
            style_acc = style_row["correct"] / style_row["total"] if style_row["total"] else 0.0
            style_row["accuracy"] = style_acc
            if int(style_row["total"]) < MIN_DEPLOYMENT_SUPPORT:
                continue
            current = style_best.get(style)
            candidate = (style_acc, style_row["total"], rid)
            if current is None or candidate > current:
                style_best[style] = candidate

    overall_acc = float(summary.get("accuracy", 0.0) or 0.0)
    keep_ids = {
        rid
        for rid, data in stats.items()
        if int(data["total"]) >= MIN_DEPLOYMENT_SUPPORT and float(data["accuracy"]) >= overall_acc
    }
    keep_ids.update(rid for _, _, rid in subject_best.values())
    keep_ids.update(rid for _, _, rid in style_best.values())

    deployment_rows = []
    for rid in sorted(keep_ids):
        record = record_by_id.get(rid)
        if record is None:
            continue
        data = record.to_dict()
        data["validation_stats"] = stats.get(rid, {})
        deployment_rows.append(data)

    write_jsonl(out_dir / "deployment_library.jsonl", deployment_rows)
    write_json(
        out_dir / "deployment_records_summary.json",
        {
            "overall_accuracy": overall_acc,
            "min_deployment_support": MIN_DEPLOYMENT_SUPPORT,
            "selected_record_count": len(stats),
            "deployment_record_count": len(deployment_rows),
            "record_stats": stats,
            "subject_best": {
                subject: {"accuracy": acc, "total": total, "record_id": rid}
                for subject, (acc, total, rid) in sorted(subject_best.items())
            },
            "style_best": {
                style: {"accuracy": acc, "total": total, "record_id": rid}
                for style, (acc, total, rid) in sorted(style_best.items())
            },
        },
    )


def _mean(values) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate TopoEvo topologies on MMLU High School val.")
    parser.add_argument("--method", default="fixed", choices=("fixed", *sorted(RETRIEVAL_METHODS)))
    parser.add_argument("--genotype", default="", help="Path to best_genotype.json for fixed validation.")
    parser.add_argument("--library", default="", help="Existing library.jsonl for retrieval methods.")
    parser.add_argument("--train-results", default="", help="Training results directory used to build library if needed.")
    parser.add_argument("--train-split", default="dev", choices=("dev", "val", "test"))
    parser.add_argument("--train-subset", default="all", choices=("all", "high_school"))
    parser.add_argument("--split", default="val", choices=("dev", "val", "test"))
    parser.add_argument("--subset", default="high_school", choices=("high_school", "all"))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--domain", default="mmlu")
    parser.add_argument("--llm", default="")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--lambda-sem", type=float, default=0.5)
    parser.add_argument("--gamma-cost", type=float, default=0.1)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-cache", default="")
    parser.add_argument("--embedding-device", default="auto", help="auto, cpu, cuda, cuda:0, cuda:1, or cuda1")
    parser.add_argument("--eval-concurrency", type=int, default=20)
    parser.add_argument(
        "--evict-task-embedding",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Process validation tasks one-by-one and evict each query embedding after the task finishes.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = asyncio.run(run_validation(args))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
