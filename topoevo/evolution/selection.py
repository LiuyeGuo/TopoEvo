"""Multi-objective dominance, Pareto fronts, crowding distance, and parent selection."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def dominates(a: Sequence[float], b: Sequence[float], task_count: int | None = None) -> bool:
    """Task-first dominance: task wins dominate; cost/edges only break identical task vectors."""
    if task_count is None:
        task_count = _infer_task_count([a, b])
    if task_count <= 0:
        return _dominates_all(a, b)

    a_tasks = list(a[:task_count])
    b_tasks = list(b[:task_count])
    if all(x >= y for x, y in zip(a_tasks, b_tasks)) and any(x > y for x, y in zip(a_tasks, b_tasks)):
        return True
    if a_tasks != b_tasks:
        return False

    a_extra = list(a[task_count:])
    b_extra = list(b[task_count:])
    if not a_extra or not b_extra:
        return False
    return _dominates_all(a_extra, b_extra)


def nondominated_indices(objectives: Sequence[Sequence[float]]) -> List[int]:
    """Return indices in the first non-dominated front."""
    n = len(objectives)
    task_count = _infer_task_count(objectives)
    front: List[int] = []
    for i in range(n):
        dominated = False
        oi = objectives[i]
        for j in range(n):
            if i == j:
                continue
            if dominates(objectives[j], oi, task_count):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front


def top_k_indices(objectives: Sequence[Sequence[float]], k: int) -> List[int]:
    """Select top-k candidates by Pareto rank and crowding distance."""
    if k <= 0 or not objectives:
        return []
    fronts = fast_nondominated_sort(objectives)
    picked: List[int] = []
    for front in fronts:
        if len(picked) + len(front) <= k:
            picked.extend(front)
            continue
        crowd = crowding_distance(front, objectives)
        rest = sorted(front, key=lambda idx: crowd.get(idx, 0.0), reverse=True)
        picked.extend(rest[: max(0, k - len(picked))])
        break
    return picked[:k]


def tournament_pick(objectives: Sequence[Sequence[float]], rng, k: int = 3) -> int:
    """Run a dominance tournament over ``k`` random individuals."""
    import random

    r = rng or random
    n = len(objectives)
    task_count = _infer_task_count(objectives)
    cand = [r.randrange(n) for _ in range(min(k, n))]
    best = cand[0]
    for j in cand[1:]:
        if dominates(objectives[j], objectives[best], task_count):
            best = j
        elif not dominates(objectives[best], objectives[j], task_count) and r.random() < 0.5:
            best = j
    return best


def select_pair(objectives: Sequence[Sequence[float]], rng) -> Tuple[int, int]:
    """Run two tournaments to obtain a preferably distinct parent pair."""
    n = len(objectives)
    if n < 2:
        return 0, 0
    a = tournament_pick(objectives, rng)
    b = tournament_pick(objectives, rng)
    for _ in range(8):
        if b != a:
            break
        b = rng.randrange(n)
    return a, b


def fast_nondominated_sort(objectives: Sequence[Sequence[float]]) -> List[List[int]]:
    """Perform NSGA-II-style fast non-dominated sorting."""
    n = len(objectives)
    task_count = _infer_task_count(objectives)
    S = [set() for _ in range(n)]
    n_dom = [0 for _ in range(n)]
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objectives[p], objectives[q], task_count):
                S[p].add(q)
            elif dominates(objectives[q], objectives[p], task_count):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while i < len(fronts) and fronts[i]:
        nxt: List[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
    return fronts


def crowding_distance(front: List[int], objectives: Sequence[Sequence[float]]) -> Dict[int, float]:
    """Compute crowding distances and preserve boundary individuals."""
    if not front:
        return {}
    if len(front) <= 2:
        return {i: float("inf") for i in front}
    m = len(objectives[0])
    dist = {i: 0.0 for i in front}
    for mi in range(m):
        order = sorted(front, key=lambda idx: objectives[idx][mi])
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        vmin = objectives[order[0]][mi]
        vmax = objectives[order[-1]][mi]
        span = (vmax - vmin) if vmax != vmin else 1e-9
        for k in range(1, len(order) - 1):
            idx = order[k]
            prev_v = objectives[order[k - 1]][mi]
            next_v = objectives[order[k + 1]][mi]
            dist[idx] += (next_v - prev_v) / span
    return dist


def select_pair_nsga2(objectives: Sequence[Sequence[float]], rng) -> Tuple[int, int]:
    """Select two parents by binary tournaments over rank and crowding distance."""
    fronts = fast_nondominated_sort(objectives)
    rank: Dict[int, int] = {}
    for r, fr in enumerate(fronts):
        for idx in fr:
            rank[idx] = r
    crowd: Dict[int, float] = {}
    for fr in fronts:
        crowd.update(crowding_distance(fr, objectives))

    def better(a: int, b: int) -> bool:
        ra, rb = rank[a], rank[b]
        if ra != rb:
            return ra < rb
        return crowd.get(a, 0.0) > crowd.get(b, 0.0)

    n = len(objectives)

    def pick() -> int:
        c1, c2 = rng.randrange(n), rng.randrange(n)
        return c1 if better(c1, c2) else c2

    u, v = pick(), pick()
    for _ in range(10):
        if u != v:
            break
        v = rng.randrange(n)
    return u, v


def _dominates_all(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def _infer_task_count(objectives: Sequence[Sequence[float]]) -> int:
    if not objectives:
        return 0
    width = len(objectives[0])
    if width <= 2:
        return max(0, width)
    return width - 2
