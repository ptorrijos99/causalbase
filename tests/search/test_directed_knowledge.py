"""GES, XGES and hill climbing under knowledge of arcs, tiers, roots and leaves."""

from __future__ import annotations

import _reference_operators as ops  # next to this file
import numpy as np
import pytest
from test_engine import _sample, _score
from test_ges import _is_clique, _reached, _subsets

from _knowledge_cases import agrees, random_dag, random_knowledge
from causalbase import GES, XGES, HillClimbing, Knowledge
from causalbase.datasets import load_asia
from causalbase.graph import DAG, PDAG
from causalbase.graph.cpdag import dag_to_cpdag
from causalbase.knowledge import Constraints
from causalbase.search import ges, hill_climbing, xges
from causalbase.search._engine import DELETE, INSERT, REVERSE, Engine, rules_of


def _every(score, g: PDAG, y: int, kind: int):  # type: ignore[no-untyped-def]
    """Yield every valid operator of `kind` into `y`: its gain, the graph it makes and `x`."""
    s = score.local_score
    ne, pa = g.undirected_neighbors(y), g.parents(y)
    pool = {INSERT: set(range(g.num_nodes)) - g.adjacent(y) - {y}, DELETE: pa | ne}
    for x in sorted(pool.get(kind, g.children(y))):
        na, after_x = ne & g.adjacent(x), g.parents(x)
        for t in _subsets(sorted(na if kind == DELETE else ne - na), None):
            after = g.copy()
            if kind == DELETE:
                if not _is_clique(g, na - t):
                    continue
                base = (pa - {x}) | (na - t)
                delta = s(y, base) - s(y, base | {x})
                ops.apply_delete(after, x, y, t)
            else:
                base = pa | na | t
                block = na | t | (g.undirected_neighbors(x) if kind == REVERSE else set())
                skip = (y, x) if kind == REVERSE else (-1, -1)
                if not _is_clique(g, na | t) or x in _reached(g, y, block, skip):
                    continue
                delta = s(y, base | {x}) - s(y, base)
                if kind == REVERSE:
                    delta += s(x, after_x - {y}) - s(x, after_x)
                    ops.apply_reverse(after, x, y, t)
                else:
                    ops.apply_insert(after, x, y, t)
            yield delta, after, x


@pytest.mark.parametrize("kind", [INSERT, DELETE, REVERSE])
def test_the_best_operator_is_the_best_that_leaves_a_dag_that_agrees(kind: int) -> None:
    rng = np.random.default_rng(kind)
    barred = seen = 0
    for i in range(100):
        dag = random_dag(rng, 5, 0.5)
        knowledge = random_knowledge(rng, 5, truth=dag)
        known, graph = Constraints(knowledge, 5), dag_to_cpdag(dag)
        score = _score("gaussian_bic", _sample(5, 2.0, 200, i)[0])
        engine = Engine(score, allowed=rules_of(5, knowledge=known), knowledge=known)
        every = [op for y in range(5) for op in _every(score, graph, y, kind) if op[0] > 1e-7]
        good = [delta for delta, after, _ in every if known.member(after) is not None]
        found = [d for y in range(5) for d, _ in engine.operators(graph, kind, y).values()]
        assert max(found, default=0) == pytest.approx(max(good, default=0)), knowledge
        barred += len(good) < len(every)
        seen += bool(good)
    assert barred > 10 and seen > 10


def _total(score, dag: DAG) -> float:  # type: ignore[no-untyped-def]
    return sum(score.local_score(v, dag.parents(v)) for v in range(dag.num_nodes))


def _searches():  # type: ignore[no-untyped-def]
    return {
        "ges": ges,
        "xges": xges,
        "xges0": lambda s, **k: xges(s, extended=False, **k),
        "hc": hill_climbing,
        "tabu": lambda s, **k: hill_climbing(
            s, tabu_length=5, max_tabu_moves=10, n_restarts=2, perturbation=3, random_state=0, **k
        ),
    }


@pytest.mark.parametrize("name", ["ges", "xges", "xges0", "hc", "tabu"])
@pytest.mark.parametrize("criterion", ["gaussian_bic", "bdeu", "plain"])
def test_what_is_learned_agrees_with_it_and_cannot_be_improved(name: str, criterion: str) -> None:
    rng = np.random.default_rng(5)
    if name in ("hc", "tabu") and criterion == "plain":
        pytest.skip("hill climbing takes the scores of the library")
    search = _searches()[name]
    for seed in range(12):
        x, truth = _sample(8, 3.0, 300, seed)
        score = _score(criterion, x)
        knowledge = random_knowledge(rng, 8, truth=random_dag(rng, 8, 0.4) if seed % 2 else truth)
        known = Constraints(knowledge, 8)
        for start in (None, random_dag(rng, 8, 0.3)):
            result = search(score, initial_graph=start, knowledge=knowledge)
            assert agrees(result.dag, knowledge), knowledge
            assert result.cpdag == known.orient(dag_to_cpdag(result.dag))
            assert result.score == pytest.approx(_total(score, result.dag))
            if name in ("hc", "tabu"):
                continue
            graph = dag_to_cpdag(result.dag)
            must = {frozenset(map(int, e)) for e in np.argwhere(known.must)}
            for kind in (DELETE,) if name == "ges" else (INSERT, DELETE, REVERSE):
                left = [
                    delta
                    for y in range(8)
                    for delta, after, u in _every(score, graph, y, kind)
                    if (kind != DELETE or frozenset((u, y)) not in must)
                    and known.member(after) is not None
                ]
                assert max(left, default=0) < 1e-6, (knowledge, kind)


def test_the_estimators_take_it_by_name() -> None:
    data = load_asia().data
    knowledge = Knowledge(
        tiers=[["asia", "smoke"], ["tub", "lung", "bronc", "either"], ["xray", "dysp"]],
        required_arcs=[("asia", "tub")],
        roots="smoke",
    )
    for cls in (GES, XGES, HillClimbing):
        model = cls(knowledge=knowledge).fit(data)
        a = model.adjacency_
        assert a.loc["asia", "tub"] == 1 and a.loc["tub", "asia"] == 0
        assert a["smoke"].sum() == 0 and a.loc["smoke"].sum() > 0
        assert a.loc[["xray", "dysp"], ["tub", "lung", "bronc", "either"]].to_numpy().sum() == 0
    both = GES(knowledge=knowledge, forbidden=[("smoke", "lung")]).fit(data).adjacency_
    assert both.loc["smoke", "lung"] == 0 and both.loc["asia", "tub"] == 1
    with pytest.raises(ValueError, match="must be a Knowledge"):
        GES(knowledge={"asia": 0}).fit(data)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown variable"):
        GES(knowledge=Knowledge(roots="age")).fit(data)


def test_the_true_order_in_time_helps_and_costs_nothing_when_empty() -> None:
    x, truth = _sample(12, 2.5, 400, 3)
    score = _score("gaussian_bic", x)
    tiers = [[v] for v in truth.topological_order()]
    learned = ges(score, knowledge=Knowledge(tiers=tiers)).cpdag
    assert not learned.undirected_edges()
    free = ges(score)
    assert ges(score, knowledge=Knowledge()).cpdag == free.cpdag
    assert isinstance(free.dag, DAG)
