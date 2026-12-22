"""The compiled climb of GES and XGES against the operators in plain Python."""

from __future__ import annotations

import _reference_operators as ops  # next to this file
import numpy as np
import pytest

from causalbase.data import as_continuous, as_discrete
from causalbase.graph import DAG, PDAG
from causalbase.graph.cpdag import dag_to_cpdag
from causalbase.scores import make_score
from causalbase.scores._families import FamilyTables, known_family
from causalbase.search import _kernels as kernels
from causalbase.search import ges, xges
from causalbase.search._engine import DELETE, INSERT, REVERSE, Engine


class Plain:
    """A score known only by the two methods of the protocol."""

    def __init__(self, score) -> None:
        self._score, self.n_vars = score, score.n_vars
        self.score_equivalent = True

    def local_score(self, node, parents):
        return self._score.local_score(node, parents)

    def local_scores_with(self, node, parents, extra):
        return [self._score.local_score(node, set(parents) | {int(x)}) for x in extra]


def _sample(n_vars: int, degree: float, rows: int, seed: int) -> tuple[np.ndarray, DAG]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_vars)
    weights = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if rng.random() < 2 * degree / (n_vars - 1):
                weights[order[i], order[j]] = rng.uniform(0.4, 1.2) * rng.choice([-1, 1])
    x = np.zeros((rows, n_vars))
    for v in order:
        x[:, v] = x @ weights[:, v] + rng.normal(size=rows)
    edges = [(int(u), int(v)) for u, v in zip(*np.nonzero(weights), strict=True)]
    return x, DAG.from_edges(n_vars, edges)


def _score(name: str, x: np.ndarray):
    if name in ("gaussian_bic", "bge"):
        return make_score(name, as_continuous(x))
    terciles = as_discrete(np.argsort(np.argsort(x, axis=0), axis=0) * 3 // len(x))
    return Plain(make_score("bdeu", terciles)) if name == "plain" else make_score(name, terciles)


SCORES = ["gaussian_bic", "bge", "bdeu", "bic", "plain"]


def _perturbed(truth: DAG, seed: int) -> PDAG:
    """The class of `truth` without some of its edges and with others turned."""
    rng = np.random.default_rng(seed)
    dag = DAG(truth.num_nodes)
    for u, v in sorted(truth.edges()):
        if rng.random() < 0.8:
            a, b = (v, u) if rng.random() < 0.3 else (u, v)
            if not dag.has_path(b, a):
                dag.add_edge(a, b)
    return dag_to_cpdag(dag)


@pytest.mark.parametrize("name", SCORES)
@pytest.mark.parametrize(("max_t_size", "max_parents"), [(None, None), (1, 3)])
def test_the_operators_are_those_of_the_reference(name, max_t_size, max_parents) -> None:
    found_any = dict.fromkeys(("insert", "delete", "forced", "reverse"), 0)
    for seed in range(6):
        x, truth = _sample(9 + seed, 2.5, 300, seed)
        score = _score(name, x)
        for graph in (_perturbed(truth, seed), dag_to_cpdag(DAG(truth.num_nodes))):
            engine = Engine(score, max_t_size=max_t_size, max_parents=max_parents)
            for y in range(score.n_vars):
                pairs = {
                    "insert": (
                        engine.operators(graph, INSERT, y),
                        ops.inserts_into(score, graph, y, max_t_size, max_parents),
                    ),
                    "delete": (
                        engine.operators(graph, DELETE, y),
                        ops.deletes_into(score, graph, y),
                    ),
                    "forced": (
                        engine.operators(graph, DELETE, y, improving=False),
                        ops.deletes_into(score, graph, y, improving=False),
                    ),
                    "reverse": (
                        engine.operators(graph, REVERSE, y),
                        ops.reverses_into(score, graph, y, max_t_size, max_parents),
                    ),
                }
                for kind, (got, expected) in pairs.items():
                    assert got.keys() == expected.keys(), (kind, y)
                    found_any[kind] += len(got)
                    for u, (delta, subset) in got.items():
                        assert delta == pytest.approx(expected[u][0], rel=1e-6, abs=1e-7)
                        assert subset == expected[u][1], (kind, u, y)
    assert min(found_any.values()) > 0


def test_stars_with_more_neighbours_than_a_machine_word() -> None:
    """Undirected neighbours are kept as bits: 80 of them, and 100 variables, need two words."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 100))
    x[:, 1:81] += 0.5 * x[:, :1]
    x[:, 90] += x[:, 70] + x[:, 75]
    star = PDAG(100)
    for v in range(1, 81):
        star.add_undirected(0, v)
    star.add_undirected(70, 75)
    score = _score("gaussian_bic", x)
    engine = Engine(score)
    for y in (0, 70, 90):
        for kind, reference in (
            (INSERT, ops.inserts_into(score, star, y, None)),
            (DELETE, ops.deletes_into(score, star, y)),
        ):
            got = engine.operators(star, kind, y)
            assert got.keys() == reference.keys()
            for u, (delta, subset) in got.items():
                assert delta == pytest.approx(reference[u][0], rel=1e-6)
                assert subset == reference[u][1]


@pytest.mark.parametrize("name", SCORES)
def test_a_climb_gains_what_it_says_and_ends_where_the_reference_finds_nothing(name) -> None:
    for seed in range(4):
        x, truth = _sample(12, 2.0, 400, seed)
        score = _score(name, x)
        start = _perturbed(truth, seed)

        def value(graph, score=score):
            dag = graph.to_dag()
            return sum(score.local_score(v, dag.parents(v)) for v in range(dag.num_nodes))

        engine = Engine(score)
        climb = engine.start(start)
        steps = engine.climb(climb, (DELETE, REVERSE, INSERT))
        end = climb.pdag()
        assert steps > 0
        assert value(end) - value(start) == pytest.approx(climb.gain, rel=1e-6)
        assert end == dag_to_cpdag(end.to_dag())
        for y in range(score.n_vars):
            assert not ops.inserts_into(score, end, y, None)
            assert not ops.deletes_into(score, end, y)
            assert not ops.reverses_into(score, end, y, None)


def test_the_searches_end_when_a_variable_is_a_combination_of_others() -> None:
    """The floor of the residual then makes the scores differ within a class, and XGES
    went round for ever."""
    x, _ = _sample(8, 1.5, 300, 3)
    x = np.column_stack([x, x[:, 0] + x[:, 1], 2 * x[:, 2], np.zeros(len(x))])
    for name in ("gaussian_bic", "bge"):
        score = _score(name, x)
        for search in (ges, xges):
            result = search(score)
            assert np.isfinite(result.score)
            assert result.dag.num_edges > 0


def test_the_neighbour_lists_and_the_tables_grow() -> None:
    """A hub outgrows the first width of the lists, and many families the first tables."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 40))
    x[:, 0] = x[:, 1:].sum(axis=1) + rng.normal(size=500)
    result = ges(_score("gaussian_bic", x))
    assert len(result.dag.parents(0)) > 30
    levels = (np.argsort(np.argsort(x[:, :25], axis=0), axis=0) * 2 // 500).astype(int)
    score = make_score("bdeu", as_discrete(levels), expected_parents=None)
    score._tables = FamilyTables(score, rows=2)
    engine = Engine(score)
    climb = engine.start(dag_to_cpdag(DAG(25)))
    engine.climb(climb, (INSERT,))
    assert score._tables.rows.values.shape[0] > 2
    learned = climb.pdag()
    score._tables = None
    assert learned == ges(score, backward=False).cpdag
    # A limit empties the tables on the way, which changes nothing either.
    score._tables = FamilyTables(score, rows=2)
    score._tables.limit = 6_000
    assert learned == ges(score, backward=False).cpdag
    assert score._tables.n_cleared > 0


def test_reachability_stops_at_what_it_must_avoid() -> None:
    rng = np.random.default_rng(4)
    for seed in range(20):
        _, truth = _sample(12, 1.5, 10, seed)
        graph = dag_to_cpdag(truth)
        engine = Engine(_score("gaussian_bic", rng.normal(size=(50, 12))))
        climb = engine.start(graph)
        for source in range(12):
            avoid = frozenset(rng.choice(12, 3, replace=False).tolist()) - {source}
            mask = np.zeros(1, dtype=np.uint64)
            for v in avoid:
                mask[0] |= np.uint64(1 << v)
            seen = np.zeros(12, dtype=np.bool_)
            kernels.reach(climb.graph, source, mask, seen, np.zeros(12, dtype=np.int64))
            assert np.array_equal(seen, ops.semidirected_reachable(graph, source, avoid))


def test_a_family_known_as_an_extension_is_not_scored_again():
    data = as_discrete(np.random.default_rng(3).integers(0, 3, size=(200, 5)))
    score = make_score("bdeu", data)
    tables = FamilyTables(score)
    need = tables.need
    need.node[0], need.single[0], need.count[0] = 4, False, 2
    need.mask[0], need.xs[:2] = 0b0010, (0, 2)
    tables.serve()

    def known(mask):
        return known_family(tables.singles, tables.rows, 4, np.array([mask], dtype=np.uint64))

    assert known(0b0011) == score.local_score(4, {0, 1})
    assert known(0b0110) == score.local_score(4, {1, 2})
    assert np.isnan(known(0b1010))  # an extension that was not asked for
    assert np.isnan(known(0b0010))
    assert tables.singles.count[0] == 2  # both are kept where they are found at once
    assert known(0b0011) == score.local_score(4, {0, 1})
