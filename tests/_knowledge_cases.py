"""Random knowledge, and a literal reading of whether a DAG agrees with it."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np

from causalbase import Knowledge
from causalbase.graph import DAG


def all_dags(n: int) -> list[DAG]:
    """Return every DAG over `n` nodes."""
    pairs = list(combinations(range(n), 2))
    out = []
    for marks in product((0, 1, 2), repeat=len(pairs)):
        edges = [(u, v) if m == 1 else (v, u) for (u, v), m in zip(pairs, marks, strict=True) if m]
        try:
            out.append(DAG.from_edges(n, edges))
        except ValueError:
            continue
    return out


def random_dag(rng: np.random.Generator, n: int, density: float) -> DAG:
    """Return a random DAG that joins each pair with probability `density`."""
    order = [int(v) for v in rng.permutation(n)]
    pairs = [(order[a], order[b]) for a in range(n) for b in range(a + 1, n)]
    return DAG.from_edges(n, [pair for pair in pairs if rng.random() < density])


def random_knowledge(rng: np.random.Generator, n: int, truth: DAG | None = None) -> Knowledge:
    """Return random knowledge of every kind, true of `truth` if given."""
    pairs = [(u, v) for u in range(n) for v in range(n) if u != v]
    joined = set() if truth is None else set(truth.edges())
    either = {frozenset(e) for e in joined}

    def some(items: list, most: int) -> list:  # type: ignore[type-arg]
        size = min(int(rng.integers(0, most + 1)), len(items))
        return [items[i] for i in rng.choice(len(items), size, replace=False)] if size else []

    order = rng.permutation(n) if truth is None else truth.topological_order()
    cuts = sorted(rng.integers(0, n + 1, 2).tolist())
    order = [v for v in order if rng.random() < 0.8]  # the others are in no tier
    groups = [order[: cuts[0]], order[cuts[0] : cuts[1]], order[cuts[1] :]]
    tiers = [[int(v) for v in g] for g in groups] if rng.random() < 0.4 else []
    known = truth is not None
    return Knowledge(
        required=some(sorted(joined) if known else pairs, 1),
        forbidden=some([p for p in pairs if not known or frozenset(p) not in either], 1),
        required_arcs=some(sorted(joined) if known else pairs, 1),
        forbidden_arcs=some([p for p in pairs if not known or p not in joined], 3),
        tiers=tiers,
        roots=some([v for v in range(n) if not known or not truth.parents(v)], 1),  # type: ignore[union-attr]
        leaves=some([v for v in range(n) if not known or not truth.children(v)], 1),  # type: ignore[union-attr]
    )


def agrees(dag: DAG, k: Knowledge) -> bool:
    """Check `dag` against each piece of `k`, read literally."""
    edges = set(dag.edges())
    either = {frozenset(e) for e in edges}
    moment = {v: i for i, tier in enumerate(k.tiers) for v in tier}  # type: ignore[union-attr]
    return (
        all(p in either for p in k.required)
        and not any(p in either for p in k.forbidden)
        and all(a in edges for a in k.required_arcs)
        and not any(a in edges for a in k.forbidden_arcs)
        and not any(dag.parents(v) for v in k.roots)  # type: ignore[union-attr]
        and not any(dag.children(v) for v in k.leaves)  # type: ignore[union-attr]
        and not any(moment.get(u, -1) > moment.get(v, 9) for u, v in edges)
    )
