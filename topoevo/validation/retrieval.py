"""Need-aware topology retrieval and reranking."""
from __future__ import annotations

import json
import math
import random
from typing import Dict, List, Sequence

from topoevo.validation.records import RetrievalResult, TopologyRecord


def retrieve_topology(
    records: Sequence[TopologyRecord],
    *,
    method: str,
    z_sem: Sequence[float],
    z_need: Sequence[float],
    rng: random.Random,
    top_k: int = 5,
    lambda_sem: float = 0.5,
    gamma_cost: float = 0.1,
) -> RetrievalResult:
    """Select one topology record for a task."""
    if not records:
        raise ValueError("Topology library is empty.")
    if method == "random_pareto":
        record = rng.choice(list(records))
        return RetrievalResult(record, 0.0, [], {record.record_id: 0.0}, {})
    if method not in {"query_only", "need_only", "hybrid", "hybrid_rerank"}:
        raise ValueError(f"Unsupported retrieval method: {method}")

    raw_sem_scores: Dict[str, float] = {}
    raw_need_scores: Dict[str, float] = {}
    cost_scores: Dict[str, float] = {}
    for record in records:
        raw_sem_scores[record.record_id] = cosine(z_sem, record.z_sem)
        raw_need_scores[record.record_id] = cosine(z_need, record.z_need)
        cost_scores[record.record_id] = normalized_cost(record)

    norm_sem_scores = _minmax_normalize(raw_sem_scores)
    norm_need_scores = _minmax_normalize(raw_need_scores)

    scored = []
    retrieval_scores: Dict[str, float] = {}
    for record in records:
        sem = raw_sem_scores[record.record_id]
        need = raw_need_scores[record.record_id]
        sem_norm = norm_sem_scores[record.record_id]
        need_norm = norm_need_scores[record.record_id]
        cost = cost_scores[record.record_id]
        if method == "query_only":
            score = sem_norm
        elif method == "need_only":
            score = need_norm
        else:
            score = lambda_sem * sem_norm + (1.0 - lambda_sem) * need_norm - gamma_cost * cost
        retrieval_scores[record.record_id] = score
        scored.append(
            (
                score,
                {
                    "semantic_score_raw": sem,
                    "semantic_score_norm": sem_norm,
                    "need_score_raw": need,
                    "need_score_norm": need_norm,
                    "cost_score": cost,
                },
                record,
            )
        )
    scored.sort(key=lambda item: item[0], reverse=True)
    candidates = diverse_topk(scored, max(1, min(top_k, len(scored))))

    rerank_scores: Dict[str, float] = {}
    if method == "hybrid_rerank":
        reranked = []
        for base_score, score_parts, record in candidates:
            score = rerank_score(record)
            rerank_scores[record.record_id] = score
            reranked.append((score, base_score, score_parts, record))
        reranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        selected_score, _, _, selected = reranked[0]
    else:
        selected_score, _, selected = candidates[0]

    topk = [
        {
            "record_id": record.record_id,
            "retrieval_score": float(score),
            "semantic_score_raw": float(score_parts["semantic_score_raw"]),
            "semantic_score_norm": float(score_parts["semantic_score_norm"]),
            "need_score_raw": float(score_parts["need_score_raw"]),
            "need_score_norm": float(score_parts["need_score_norm"]),
            "cost_score": float(score_parts["cost_score"]),
            "rerank_score": float(rerank_scores.get(record.record_id, 0.0)),
        }
        for score, score_parts, record in candidates
    ]
    return RetrievalResult(selected, float(selected_score), topk, retrieval_scores, rerank_scores)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def normalized_cost(record: TopologyRecord) -> float:
    agents = record.num_agents / 5.0 if record.num_agents else 0.0
    edges = record.num_edges / 8.0 if record.num_edges else 0.0
    rounds = record.num_rounds / 5.0 if record.num_rounds else 0.0
    api_cost = min(1.0, float(record.cost_profile.mean_api_cost) / 0.01)
    return 0.30 * agents + 0.30 * edges + 0.25 * rounds + 0.15 * api_cost


def diverse_topk(scored, limit: int):
    """Keep equivalent best/pareto siblings from crowding out other candidates."""
    selected = []
    seen = set()
    for score, score_parts, record in scored:
        key = topology_signature(record)
        if key in seen:
            continue
        seen.add(key)
        selected.append((score, score_parts, record))
        if len(selected) >= limit:
            return selected
    selected_ids = {record.record_id for _, _, record in selected}
    for item in scored:
        if item[2].record_id in selected_ids:
            continue
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


def _minmax_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi):
        return {key: 1.0 for key in scores}
    scale = hi - lo
    return {key: (value - lo) / scale for key, value in scores.items()}


def topology_signature(record: TopologyRecord):
    return json.dumps(record.genotype.to_dict(), sort_keys=True, ensure_ascii=False)


def rerank_score(record: TopologyRecord) -> float:
    performance = float(record.summary.get("mean_acc", 0.0) or 0.0)
    if not performance and record.fitness_vector:
        task_count = max(0, len(record.fitness_vector) - 2)
        if task_count:
            performance = sum(record.fitness_vector[:task_count]) / task_count
    cost = normalized_cost(record)
    complexity = (record.num_agents / 5.0) + (record.num_edges / 8.0)
    capacity = min(1.0, (record.num_agents - 1) / 4.0) + min(1.0, record.num_edges / 8.0)
    stability = float(record.summary.get("stability", 0.0) or 0.0)
    return 2.0 * performance + 0.03 * capacity - 0.03 * cost - 0.01 * complexity + 0.05 * stability
