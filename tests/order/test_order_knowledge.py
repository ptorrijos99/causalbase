"""The searches over orders under knowledge."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from _knowledge_cases import agrees, random_dag, random_knowledge
from causalbase import FLOP, Knowledge, OrderSearch
from causalbase.data import as_continuous, as_discrete
from causalbase.graph import DAG
from causalbase.graph.cpdag import dag_to_cpdag
from causalbase.knowledge import Constraints
from causalbase.order import OrderScorer, flop, order_search
from causalbase.order.insertion import InsertionSearch
from causalbase.scores import make_score


def _score(criterion: str, n: int, seed: int):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    dag = random_dag(rng, n, 0.4)
    x = np.zeros((300, n))
    for v in dag.topological_order():
        x[:, v] = rng.normal(size=300) + sum(0.8 * x[:, u] for u in dag.parents(v))
    if criterion in ("gaussian_bic", "bge"):
        return make_score(criterion, as_continuous(x)), dag
    return make_score(criterion, as_discrete(np.argsort(np.argsort(x, axis=0), axis=0) // 100)), dag


SEARCHES = {
    "polished": lambda s, k: order_search(s, max_iter=3, random_state=0, knowledge=k),
    "swaps": lambda s, k: order_search(
        s, max_iter=3, random_state=0, knowledge=k, kick="swaps", polish="none",
        n_pair_candidates=4,
    ),
    "flop": lambda s, k: flop(s, max_iter=3, random_state=0, knowledge=k),
    "flop_xges": lambda s, k: flop(s, max_iter=2, random_state=0, polish="xges", knowledge=k),
}  # fmt: skip


@pytest.mark.parametrize("name", list(SEARCHES))
@pytest.mark.parametrize("criterion", ["gaussian_bic", "bge", "bdeu"])
def test_what_is_learned_agrees_with_it(name: str, criterion: str) -> None:
    rng = np.random.default_rng(7)
    for seed in range(12):
        score, truth = _score(criterion, 8, seed)
        knowledge = random_knowledge(rng, 8, truth=random_dag(rng, 8, 0.4) if seed % 2 else truth)
        result = SEARCHES[name](score, knowledge)
        assert agrees(result.dag, knowledge), knowledge
        assert result.score == pytest.approx(score.score_dag(result.dag))
        known = Constraints(knowledge, 8)
        assert result.cpdag == known.orient(dag_to_cpdag(result.dag))
        if name.startswith("flop"):
            at = {v: i for i, v in enumerate(result.info["order"])}
            assert all(at[u] < at[v] for u, v in result.dag.edges())


@pytest.mark.parametrize("criterion", ["gaussian_bic", "bdeu"])
def test_no_insertion_that_respects_it_improves_the_order(criterion: str) -> None:
    rng = np.random.default_rng(8)
    for seed in range(6):
        score, truth = _score(criterion, 6, seed)
        known = Constraints(random_knowledge(rng, 6, truth=truth), 6)
        search = InsertionSearch(OrderScorer(score, n_restarts=1), known)

        def value(order: list[int]) -> float:
            return search._compiled.run(order, np.random.default_rng(0), 0, 0.0)[1]  # type: ignore[union-attr]  # noqa: B023

        order, total = search.run(known.order(range(6)), np.random.default_rng(0))
        assert not any(known.before[v, u] for i, u in enumerate(order) for v in order[i + 1 :])
        parents = search.parents
        for i, v in enumerate(order):
            earlier = set(order[:i])
            assert {u for u in earlier if known.must[u, v]} <= parents[v] <= earlier
            assert all(known.may[u, v] for u in parents[v])
        fits = [
            list(p)
            for p in permutations(range(6))
            if not any(known.before[v, u] for i, u in enumerate(p) for v in p[i + 1 :])
        ]
        assert order in fits
        near = [
            p
            for p in fits
            if any([x for x in p if x != v] == [x for x in order if x != v] for v in p)
        ]
        best = max(sum(_greedy(score, known, p, i) for i in range(6)) for p in near)
        assert total >= best - 1e-6


def _greedy(score, known: Constraints, order: list[int], i: int) -> float:  # type: ignore[no-untyped-def]
    """Return the best of two climbs of the node at `i`, in plain Python."""
    v, best = order[i], -np.inf
    first: set[int] = set()
    must = {u for u in order[:i] if known.must[u, v]}
    pool = {u for u in order[:i] if known.may[u, v]}
    for _ in range(2):
        parents, here = set(must), score.local_score(v, must)
        added = None
        while True:
            moves = [parents | {u} for u in pool - parents - first]
            moves += [parents - {u} for u in parents - must]
            scored = [(score.local_score(v, m), m) for m in moves]
            top = max(scored, default=(-np.inf, set()), key=lambda s: s[0])
            if top[0] <= here:
                break
            if added is None:
                added = next(iter(top[1] - parents))
            here, parents = top
        best = max(best, here)
        if added is None:
            break
        first = {added}
    return best


def test_a_required_parent_that_the_others_determine_is_kept() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    x = np.column_stack([x, x[:, 0] + x[:, 1]])
    x[:, 2] += 2 * x[:, 0] - x[:, 1]
    knowledge = Knowledge(required_arcs=[(0, 2), (1, 2), (3, 2)])
    for criterion in ("gaussian_bic", "bge"):
        score = make_score(criterion, as_continuous(x))
        for search in SEARCHES.values():
            result = search(score, knowledge)
            assert result.dag.parents(2) == {0, 1, 3}
            assert result.score == pytest.approx(score.score_dag(result.dag))


def test_the_estimators_take_it_and_a_start_that_contradicts_it() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    b = a + rng.normal(size=500)
    frame = pd.DataFrame({"b": b, "a": a, "c": b + rng.normal(size=500)})
    knowledge = Knowledge(tiers=["c", "b", "a"])
    for cls in (OrderSearch, FLOP):
        model = cls(
            "gaussian_bic", max_iter=2, time_limit=None, random_state=0, knowledge=knowledge
        ).fit(frame, initial_graph=DAG.from_edges(3, [(1, 0), (0, 2)]))
        assert sorted(model.cpdag_.directed_edges()) == [(0, 1), (2, 0)]
