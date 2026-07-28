"""Spatial communication DAG representation and mutation operators."""
from __future__ import annotations

from typing import List, Sequence, Tuple

Edge = Tuple[int, int]


def edges_to_adj(n: int, edges: Sequence[Edge]) -> List[List[int]]:
    """Convert directed edges into an ``n`` by ``n`` adjacency matrix."""
    m = [[0] * n for _ in range(n)]
    for i, j in edges:
        m[i][j] = 1
    return m


def adj_to_edges(adj: Sequence[Sequence[int]]) -> List[Edge]:
    """Convert nonzero adjacency entries into directed edges."""
    out: List[Edge] = []
    for i, row in enumerate(adj):
        for j, v in enumerate(row):
            if v:
                out.append((i, j))
    return out


def is_dag_adj(adj: Sequence[Sequence[int]]) -> bool:
    """Check acyclicity with Kahn's topological-sort algorithm."""
    n = len(adj)
    indeg = [0] * n
    for i in range(n):
        for j in range(n):
            if adj[i][j]:
                indeg[j] += 1
    q = [i for i in range(n) if indeg[i] == 0]
    seen = 0
    while q:
        u = q.pop()
        seen += 1
        for v in range(n):
            if adj[u][v]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
    return seen == n


def is_dag_edges(n: int, edges: Sequence[Edge]) -> bool:
    """Check whether edges form a DAG over ``n`` nodes."""
    return is_dag_adj(edges_to_adj(n, edges))


def default_chain_edges(n: int) -> List[Edge]:
    """Return the chain topology 0 -> 1 -> ... -> n-1."""
    if n <= 1:
        return []
    return [(i, i + 1) for i in range(n - 1)]


def try_add_edge(n: int, edges: List[Edge], rng) -> List[Edge]:
    """Try to add a random missing edge without creating a cycle."""
    candidates = [(i, j) for i in range(n) for j in range(n) if i != j and (i, j) not in edges]
    rng.shuffle(candidates)
    for i, j in candidates:
        neu = edges + [(i, j)]
        if is_dag_edges(n, neu):
            return neu
    return edges


def try_remove_edge(edges: List[Edge], rng) -> List[Edge]:
    """Remove a random edge, leaving an empty edge set unchanged."""
    if not edges:
        return edges
    idx = rng.randint(0, len(edges) - 1)
    neu = edges[:idx] + edges[idx + 1 :]
    return neu


def random_dag_edges(n: int, rng, edge_prob: float = 0.35, max_edges: int | None = None) -> List[Edge]:
    """Sample forward edges under a random topological order to guarantee a DAG."""
    if n <= 1:
        return []
    order = list(range(n))
    rng.shuffle(order)
    rank = {order[t]: t for t in range(n)}
    cand: List[Edge] = []
    for i in range(n):
        for j in range(n):
            if i != j and rank[i] < rank[j] and rng.random() < edge_prob:
                cand.append((i, j))
    rng.shuffle(cand)
    if max_edges is not None:
        cand = cand[:max_edges]
    out: List[Edge] = []
    seen = set()
    for e in cand:
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out if out else default_chain_edges(n)


def remap_edges_after_vertex_swap(edges: Sequence[Edge], i: int, j: int) -> List[Edge]:
    """Remap edge endpoints after swapping node labels ``i`` and ``j``."""
    def m(x: int) -> int:
        if x == i:
            return j
        if x == j:
            return i
        return x

    return [(m(a), m(b)) for a, b in edges]


def rewire_edge(n: int, edges: List[Edge], rng) -> List[Edge]:
    """Replace one random edge while preserving acyclicity."""
    e = list(edges)
    if len(e) < 1:
        return try_add_edge(n, e, rng)
    idx = rng.randint(0, len(e) - 1)
    removed = e[idx]
    rest = e[:idx] + e[idx + 1 :]
    candidates = [(a, b) for a in range(n) for b in range(n) if a != b and (a, b) != removed and (a, b) not in rest]
    rng.shuffle(candidates)
    for a, b in candidates:
        neu = rest + [(a, b)]
        if is_dag_edges(n, neu):
            return neu
    return e


def try_add_edge_weighted(
    n: int,
    edges: List[Edge],
    rng,
    edge_weights: dict | None = None,
) -> List[Edge]:
    """Add the highest-weight candidate edge that preserves acyclicity."""
    edge_weights = edge_weights or {}
    candidates = [(i, j) for i in range(n) for j in range(n) if i != j and (i, j) not in edges]
    rng.shuffle(candidates)
    candidates.sort(key=lambda t: -edge_weights.get(t, 0.0))
    for i, j in candidates:
        neu = edges + [(i, j)]
        if is_dag_edges(n, neu):
            return neu
    return edges


def mutate_spatial_edges(
    n: int,
    edges: List[Edge],
    rng,
    edge_weights: dict | None = None,
    max_edges: int | None = None,
) -> List[Edge]:
    """Apply one random add, delete, rewire, or vertex-swap mutation."""
    e = list(edges)
    if max_edges is not None and len(e) >= max_edges and rng.random() < 0.7:
        return try_remove_edge(e, rng)
    r = rng.random()
    if r < 0.45:
        if edge_weights:
            return try_add_edge_weighted(n, e, rng, edge_weights)
        return try_add_edge(n, e, rng)
    if r < 0.75:
        return try_remove_edge(e, rng)
    if r < 0.9:
        return rewire_edge(n, e, rng)
    if n >= 2:
        a, b = rng.sample(range(n), 2)
        if a > b:
            a, b = b, a
        return remap_edges_after_vertex_swap(e, a, b)
    return e


def crossover_spatial_edges(n: int, e1: Sequence[Edge], e2: Sequence[Edge], rng) -> List[Edge]:
    """Greedily combine shuffled parent edges into a DAG child."""
    pool = list({tuple(x) for x in e1} | {tuple(x) for x in e2})
    rng.shuffle(pool)
    take: List[Edge] = []
    for edge in pool:
        cand = take + [edge]
        if is_dag_edges(n, cand):
            take.append(edge)
    return take if take else default_chain_edges(n)
