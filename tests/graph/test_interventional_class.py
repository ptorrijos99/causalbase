"""The class of a DAG under interventions, against its definition (Hauser and Bühlmann, 2012)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from causalbase.graph import DAG, PDAG, dag_to_cpdag
from causalbase.graph import _kernels as k


def _every_dag(n: int) -> list[DAG]:
    pairs = list(itertools.combinations(range(n), 2))
    out = []
    for way in itertools.product((0, 1, 2), repeat=len(pairs)):
        edges = [(u, v) if w == 1 else (v, u) for (u, v), w in zip(pairs, way, strict=True) if w]
        try:
            out.append(DAG.from_edges(n, edges))
        except ValueError:
            continue
    return out


def _signature(dag: DAG, targets: list[set[int]]) -> object:
    """What the DAGs of a class share: skeleton, colliders and the arcs each target cuts."""
    n = dag.num_nodes
    skeleton = frozenset(frozenset(e) for e in dag.edges())
    colliders = frozenset(
        (v, frozenset(pair))
        for v in range(n)
        for pair in itertools.combinations(sorted(dag.parents(v)), 2)
        if frozenset(pair) not in skeleton
    )
    left = tuple(
        frozenset(frozenset(e) for e in dag.edges() if e[1] not in target) for target in targets
    )
    return skeleton, colliders, left


def _random_targets(rng: np.random.Generator, n: int) -> list[set[int]]:
    return [
        set(rng.choice(n, size=int(rng.integers(0, n)), replace=False).tolist())
        for _ in range(int(rng.integers(0, 4)))
    ]


@pytest.mark.parametrize("seed", range(12))
def test_an_edge_is_directed_when_every_dag_of_the_class_agrees(seed: int) -> None:
    rng = np.random.default_rng(seed)
    dags, targets = _every_dag(4), _random_targets(rng, 4)
    union: dict[object, np.ndarray] = {}
    for dag in dags:
        key = _signature(dag, targets)
        union[key] = union.get(key, np.zeros((4, 4), dtype=bool)) | dag.adjacency()
    for dag in dags:
        found = dag_to_cpdag(dag, targets)
        assert np.array_equal(found.adjacency(), union[_signature(dag, targets)]), targets


def test_the_graph_of_a_climb_is_completed_to_the_same_class() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 12))
        order = rng.permutation(n)
        dag = DAG.from_edges(
            n,
            [
                (int(order[i]), int(order[j]))
                for i in range(n)
                for j in range(i + 1, n)
                if rng.random() < 0.4
            ],
        )
        targets = _random_targets(rng, n)
        want = dag_to_cpdag(dag, targets).adjacency().astype(np.uint8)
        # Any graph with the same extensions will do: here some edges of the class are directed.
        start = want.copy()
        for u, v in dag.edges():
            if rng.random() < 0.3:
                start[v, u] = 0
        nbr, deg = PDAG.from_adjacency(start)._neighbour_lists()
        pairs, extends = k.complete_marks(start, nbr, deg, k.cut_by(n, targets))
        assert extends and np.array_equal(start, want)
        assert len(pairs) <= len(dag.edges())


def test_an_intervention_tells_the_direction_of_a_lone_edge() -> None:
    dag = DAG.from_edges(3, [(0, 1), (1, 2)])
    assert dag_to_cpdag(dag, [{0}]).directed_edges() == [(0, 1), (1, 2)]
    assert dag_to_cpdag(dag, [2]).undirected_edges() == [(0, 1)]
    assert dag_to_cpdag(dag, [{0, 1, 2}, ()]) == dag_to_cpdag(dag)


@pytest.mark.parametrize("targets", [[3], [{-1}], [{0, 7}]])
def test_a_target_that_is_not_a_node_is_refused(targets: list[object]) -> None:
    with pytest.raises(ValueError, match="node"):
        dag_to_cpdag(DAG(3), targets)
