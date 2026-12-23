"""The searches over data from interventions."""

from __future__ import annotations

import itertools
from importlib.util import find_spec
from typing import Any

import numpy as np
import pytest

from _interventions import interventional, random_targets
from causalbase.exact import exact_search
from causalbase.graph import DAG, PDAG, dag_to_cpdag
from causalbase.order import flop, order_search
from causalbase.scores import make_score
from causalbase.scores._interventional import InterventionalScore
from causalbase.search import ges, hill_climbing, xges
from causalbase.search._engine import DELETE, INSERT, REVERSE, Engine

SEARCHES: dict[str, Any] = {
    "ges": ges,
    "gies": lambda s: ges(s, turning=True),
    "xges": xges,
    "hill climbing": hill_climbing,
    "flop": lambda s: flop(s, max_iter=5, random_state=0),
    "orders": lambda s: order_search(s, max_iter=5, random_state=0),
    "exact": exact_search,
}
if find_spec("pyscipopt"):  # an optional dependency
    SEARCHES["exact, few parents"] = lambda s: exact_search(s, max_parents=3)


def _members(graph: PDAG, targets: list[list[int]]) -> list[DAG]:
    """Return the DAGs of a class, by trying every direction of its undirected edges."""
    fixed, free = graph.directed_edges(), graph.undirected_edges()
    out = []
    for flips in itertools.product((False, True), repeat=len(free)):
        edges = [(v, u) if f else (u, v) for (u, v), f in zip(free, flips, strict=True)]
        try:
            dag = DAG.from_edges(graph.num_nodes, fixed + edges)
        except ValueError:
            continue
        if dag_to_cpdag(dag, targets) == graph:
            out.append(dag)
    return out


def _moves(dag: DAG, graph: PDAG, kind: int) -> Any:
    """Yield the DAGs one arc away: ``x``, ``y`` and the DAG."""
    edges, n = set(dag.edges()), dag.num_nodes
    if kind == INSERT:
        moves = [
            (x, y, edges | {(x, y)})
            for x, y in itertools.permutations(range(n), 2)
            if x not in dag.adjacent(y)
        ]
    elif kind == DELETE:
        moves = [(x, y, edges - {(x, y)}) for x, y in edges]
    else:
        arrows = set(graph.directed_edges())
        moves = [(x, y, (edges - {(y, x)}) | {(x, y)}) for y, x in edges & arrows]
    for x, y, after in moves:
        try:
            yield x, y, DAG.from_edges(n, sorted(after))
        except ValueError:
            continue


@pytest.mark.parametrize("kind", [INSERT, DELETE, REVERSE])
def test_the_operators_are_the_moves_of_the_dags_of_the_class(kind: int) -> None:
    rng = np.random.default_rng(kind)
    seen = 0
    for seed in range(25):
        targets = random_targets(rng, 5, 3)
        data, who, _ = interventional(5, 0.5, targets, 40, seed)
        dag = interventional(5, 0.5, targets, 1, seed + 100)[2]  # where much can improve
        score = make_score("gaussian_bic", data, interventions=who)
        graph = dag_to_cpdag(dag, targets)
        best: dict[tuple[int, int], tuple[float, set[bytes]]] = {}
        for member in _members(graph, targets):
            before = score.score_dag(member)
            for x, y, after in _moves(member, graph, kind):
                gain = score.score_dag(after) - before
                key = dag_to_cpdag(after, targets).adjacency().tobytes()
                top, keys = best.get((x, y), (-np.inf, set()))
                if gain > top + 1e-7:
                    best[x, y] = gain, {key}
                elif gain > top - 1e-7:
                    keys.add(key)
        engine = Engine(score)
        climb = engine.start(graph)
        for y in range(5):
            for x, (gain, subset) in engine.operators(climb, kind, y).items():
                want, keys = best.pop((x, y))
                assert gain == pytest.approx(want)
                after = engine.force(climb, kind, x, y, subset).pdag()
                assert after.adjacency().tobytes() in keys
                seen += 1
        # What the search leaves out does not improve.
        assert max((gain for gain, _ in best.values()), default=0) < 1e-6
    assert seen > 25


@pytest.mark.parametrize("name", SEARCHES)
def test_the_directions_that_the_interventions_settle_are_found(name: str) -> None:
    targets = [[], [0], [2, 3], [4]]
    data, who, dag = interventional(6, 0.35, targets, 1500, 3)
    result = SEARCHES[name](make_score("gaussian_bic", data, interventions=who))
    assert result.cpdag == dag_to_cpdag(dag, targets)
    assert result.cpdag != dag_to_cpdag(dag)


class _FromTables(InterventionalScore):
    """The same score, which the searches read family by family for being another class."""


@pytest.mark.parametrize("name", SEARCHES)
@pytest.mark.parametrize("criterion", ["gaussian_bic", "bge"])
def test_the_compiled_formula_and_the_families_give_the_same(name: str, criterion: Any) -> None:
    rng = np.random.default_rng(0)
    for seed in range(4):
        # The last variable is set in every row, which has a formula of its own.
        targets = [[*t, 6] for t in random_targets(rng, 6, 4)]
        data, who, _ = interventional(7, 0.4, targets, 60, seed)
        score = make_score(criterion, data, interventions=who)
        other = make_score(criterion, data, interventions=who)
        other.__class__ = _FromTables
        a, b = SEARCHES[name](score), SEARCHES[name](other)
        assert a.score == pytest.approx(b.score)
        assert a.score == pytest.approx(score.score_dag(a.dag))
        assert not a.dag.parents(6)
        if name != "flop":  # which grows its families in another way
            assert a.cpdag == b.cpdag


@pytest.mark.parametrize("criterion", ["bdeu", "bic", "gaussian_bic", "bge"])
def test_the_greedy_searches_get_close_to_the_best_network(criterion: Any) -> None:
    rng = np.random.default_rng(1)
    kind = "categories" if criterion in ("bdeu", "bic") else "numbers"
    reached = {name: 0 for name in SEARCHES}
    for seed in range(6):
        targets = random_targets(rng, 6, 4)
        data, who, _ = interventional(6, 0.4, targets, 150, seed, kind)
        best = exact_search(make_score(criterion, data, interventions=who)).score
        for name, search in SEARCHES.items():
            found = search(make_score(criterion, data, interventions=who)).score
            assert found <= best + 1e-6
            reached[name] += found > best - 1e-6
    assert reached.get("exact, few parents", 6) >= 5
    assert min(reached["xges"], reached["orders"], reached["gies"]) >= 4
