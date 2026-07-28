"""Build a Pareto topology library from TopoEvo training outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List

from topoevo.evaluation import summarize_objectives
from topoevo.validation.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingProvider
from topoevo.validation.need_encoder import encode_need
from topoevo.validation.output import write_jsonl
from topoevo.validation.records import CostProfile, TopologyRecord
from topoevo.validation.task_card import MMLUValidationRows, build_batch_task_card


def build_library(
    train_results: str | Path,
    *,
    split: str = "dev",
    subset: str = "all",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_cache: str | Path | None = None,
    embedding_device: str = "auto",
) -> List[TopologyRecord]:
    provider = EmbeddingProvider(model=embedding_model, cache_path=embedding_cache, device=embedding_device)
    dataset = MMLUValidationRows(split=split, subset=subset)
    records: List[TopologyRecord] = []
    for run_dir in _iter_run_dirs(train_results):
        stats_path = run_dir / "stats.json"
        if not stats_path.exists():
            continue
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        start = int(stats.get("start_index", 0) or 0)
        task_count = int(stats.get("task_count", 0) or 0)
        rows = [dataset[i] for i in range(start, min(start + task_count, len(dataset)))]
        task_card = build_batch_task_card(rows, run_dir.name)
        z_need = encode_need(task_card)
        z_sem = provider.embed(task_card.embedding_text(task_card.original_query))
        records.extend(_records_from_run_dir(run_dir, stats, task_card, z_need, z_sem))
    return _dedupe_records(records)


def save_library(records: Iterable[TopologyRecord], out: str | Path) -> None:
    write_jsonl(out, [record.to_dict() for record in records])


def load_library(path: str | Path) -> List[TopologyRecord]:
    records: List[TopologyRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(TopologyRecord.from_dict(json.loads(line)))
    return records


def _records_from_run_dir(run_dir: Path, stats: dict, task_card, z_need, z_sem) -> List[TopologyRecord]:
    from topoevo.individual.individual import Genotype

    out: List[TopologyRecord] = []
    retained_path = run_dir / "retained_topology_records.json"
    if retained_path.exists():
        for item in json.loads(retained_path.read_text(encoding="utf-8")):
            genotype = Genotype.from_dict(item["genotype"])
            out.append(
                _make_record(
                    run_dir,
                    str(item.get("source_kind", "retained")),
                    int(item.get("index", len(out))),
                    genotype,
                    stats,
                    task_card,
                    z_need,
                    z_sem,
                    None,
                    fitness=item.get("objectives", []),
                    summary=item.get("summary", {}),
                )
            )
        return out

    records_path = run_dir / "pareto_records.json"
    if records_path.exists():
        for item in json.loads(records_path.read_text(encoding="utf-8")):
            genotype = Genotype.from_dict(item["genotype"])
            out.append(
                _make_record(
                    run_dir,
                    "pareto",
                    int(item.get("index", len(out))),
                    genotype,
                    stats,
                    task_card,
                    z_need,
                    z_sem,
                    None,
                    fitness=item.get("objectives", []),
                    summary=item.get("summary", {}),
                )
            )
        return out

    best_genotype = None
    best_path = run_dir / "best_genotype.json"
    if best_path.exists():
        best_genotype = Genotype.from_dict(json.loads(best_path.read_text(encoding="utf-8")))
        out.append(_make_record(run_dir, "best", 0, best_genotype, stats, task_card, z_need, z_sem, best_genotype))
    pareto_path = run_dir / "pareto_genotypes.json"
    if pareto_path.exists():
        data = json.loads(pareto_path.read_text(encoding="utf-8"))
        for idx, item in enumerate(data):
            genotype = Genotype.from_dict(item)
            out.append(_make_record(run_dir, "pareto", idx, genotype, stats, task_card, z_need, z_sem, best_genotype))
    return out


def _dedupe_records(records: List[TopologyRecord]) -> List[TopologyRecord]:
    by_signature: dict[str, TopologyRecord] = {}
    for record in records:
        sig = _genotype_signature(record.genotype)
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
    kind_priority = {"task_elite": 3, "best": 2, "pareto_diverse": 1, "pareto": 1}
    return (
        float(record.summary.get("mean_acc", 0.0) or 0.0),
        kind_priority.get(record.source_kind, 0),
        -float(record.summary.get("mean_api_cost", 0.0) or 0.0),
    )


def _genotype_signature(genotype) -> str:
    return json.dumps(genotype.to_dict(), sort_keys=True, ensure_ascii=False)


def _make_record(
    run_dir: Path,
    kind: str,
    idx: int,
    genotype: Genotype,
    stats: dict,
    task_card,
    z_need,
    z_sem,
    best_genotype,
    fitness=None,
    summary=None,
) -> TopologyRecord:
    num_edges = len(genotype.spatial_edges)
    summary = dict(summary or _summary_for_genotype(kind, genotype, stats, best_genotype))
    fitness = [float(x) for x in (fitness or _fitness_for_genotype(stats.get("best_objectives", []), summary))]
    cost = CostProfile(
        mean_api_cost=float(summary.get("mean_api_cost", 0.0) or 0.0),
        mean_num_edges=float(summary.get("mean_num_edges", num_edges) or num_edges),
        num_agents=len(genotype.agent_names),
        num_edges=num_edges,
        num_rounds=int(genotype.num_rounds),
    )
    record_id = f"{run_dir.name}:{kind}:{idx}"
    record_summary = summary or summarize_objectives(fitness, max(0, len(fitness) - 2)) if fitness else {}
    return TopologyRecord(
        record_id=record_id,
        source_dir=str(run_dir),
        source_kind=kind,
        genotype=genotype,
        agent_entry_ids=list(genotype.agent_entry_ids),
        spatial_edges=[list(edge) for edge in genotype.spatial_edges],
        num_agents=len(genotype.agent_names),
        num_edges=num_edges,
        num_rounds=int(genotype.num_rounds),
        decision_method=genotype.decision_method,
        fitness_vector=[float(x) for x in (fitness or [])],
        summary=record_summary,
        cost_profile=cost,
        task_card=task_card,
        z_sem=list(z_sem),
        z_need=list(z_need),
        successful_cases=[
            {
                "split": stats.get("split", "dev"),
                "start_index": stats.get("start_index", 0),
                "task_count": stats.get("task_count", 0),
            }
        ],
    )


def _summary_for_genotype(kind: str, genotype, stats: dict, best_genotype) -> dict:
    best_summary = dict(stats.get("best_summary", {}) or {})
    if kind == "best" or best_genotype is None:
        return best_summary

    best_edges = max(1, len(best_genotype.spatial_edges))
    best_agents = max(1, len(best_genotype.agent_names))
    best_rounds = max(1, int(best_genotype.num_rounds))
    edge_ratio = max(1, len(genotype.spatial_edges)) / best_edges
    agent_ratio = max(1, len(genotype.agent_names)) / best_agents
    round_ratio = max(1, int(genotype.num_rounds)) / best_rounds
    complexity_ratio = 0.45 * edge_ratio + 0.35 * agent_ratio + 0.20 * round_ratio

    best_mean_edges = float(best_summary.get("mean_num_edges", len(best_genotype.spatial_edges)) or len(best_genotype.spatial_edges))
    mean_api_cost = float(best_summary.get("mean_api_cost", 0.0) or 0.0) * complexity_ratio
    mean_num_edges = max(float(len(genotype.spatial_edges)), best_mean_edges + len(genotype.spatial_edges) - len(best_genotype.spatial_edges))
    summary = dict(best_summary)
    summary.update(
        {
            "mean_api_cost": mean_api_cost,
            "mean_num_edges": mean_num_edges,
            "cost_estimated_from_best": True,
            "reference_best_mean_api_cost": best_summary.get("mean_api_cost", 0.0),
            "reference_best_mean_num_edges": best_summary.get("mean_num_edges", 0.0),
        }
    )
    return summary


def _fitness_for_genotype(best_fitness, summary: dict) -> List[float]:
    fitness = [float(x) for x in (best_fitness or [])]
    if len(fitness) >= 2:
        fitness[-2] = -float(summary.get("mean_api_cost", 0.0) or 0.0)
        fitness[-1] = -float(summary.get("mean_num_edges", 0.0) or 0.0)
    return fitness


def _iter_run_dirs(root: str | Path) -> Iterable[Path]:
    p = Path(root)
    if (p / "stats.json").exists():
        yield p
        return
    for child in sorted(p.iterdir()):
        if child.is_dir() and (child / "stats.json").exists():
            yield child
    checkpoints_dir = p / "checkpoints"
    if checkpoints_dir.is_dir():
        for ckpt in sorted(checkpoints_dir.iterdir()):
            if ckpt.is_dir() and (ckpt / "stats.json").exists():
                yield ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Build validation Pareto topology library.")
    parser.add_argument("--train-results", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="dev", choices=("dev", "val", "test"))
    parser.add_argument("--subset", default="all", choices=("all", "high_school"))
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-cache", default="")
    parser.add_argument("--embedding-device", default="auto", help="auto, cpu, cuda, cuda:0, cuda:1, or cuda1")
    args = parser.parse_args()
    records = build_library(
        args.train_results,
        split=args.split,
        subset=args.subset,
        embedding_model=args.embedding_model,
        embedding_cache=args.embedding_cache or None,
        embedding_device=args.embedding_device,
    )
    save_library(records, args.out)
    print(f"saved {len(records)} records: {args.out}")


if __name__ == "__main__":
    main()
