"""Background knowledge, against the enumeration of every small DAG."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from _knowledge_cases import agrees, all_dags, random_dag, random_knowledge  # next to this file
from causalbase import Knowledge
from causalbase.graph import DAG
from causalbase.graph.cpdag import dag_to_cpdag
from causalbase.knowledge import Constraints

DAGS = all_dags(4)


def _by_class() -> dict[object, list[DAG]]:
    classes: dict[object, list[DAG]] = {}
    for dag in DAGS:
        classes.setdefault(dag_to_cpdag(dag), []).append(dag)
    return classes


def test_it_says_which_dags_agree_and_summarises_those_of_a_class() -> None:
    rng = np.random.default_rng(0)
    classes = _by_class()
    contradictory = settled = 0
    for _ in range(70):
        k = random_knowledge(rng, 4)
        good = [dag for dag in DAGS if agrees(dag, k)]
        if not good:
            contradictory += 1
            with pytest.raises(ValueError, match="make a cycle|required and forbidden"):
                Constraints(k, 4)
            continue
        c = Constraints(k, 4)
        assert [dag for dag in DAGS if c.satisfied_by(dag)] == good, k
        for cpdag, members in classes.items():
            left = [dag for dag in members if dag in good]
            found = c.member(cpdag)  # type: ignore[arg-type]
            if not left:
                assert found is None, k
                continue
            assert found in left
            marks = np.logical_or.reduce([dag.adjacency() for dag in left])
            assert np.array_equal(c.orient(cpdag).adjacency(), marks), k  # type: ignore[arg-type]
            settled += len(left) < len(members)
    assert contradictory > 5 and settled > 50


def test_imposing_it_keeps_the_dag_or_its_class_when_they_agree() -> None:
    rng = np.random.default_rng(1)
    for _ in range(300):
        k = random_knowledge(rng, 4, truth=DAGS[rng.integers(len(DAGS))])
        c = Constraints(k, 4)
        dag = DAGS[rng.integers(len(DAGS))]
        found = c.impose(dag)
        assert agrees(found, k), (k, dag.edges())
        if agrees(dag, k):
            assert found == dag
        elif c.member(dag_to_cpdag(dag)) is not None:
            assert dag_to_cpdag(found) == dag_to_cpdag(dag)


def test_the_order_respects_it_and_stays_when_it_already_does() -> None:
    rng = np.random.default_rng(2)
    for _ in range(200):
        truth = random_dag(rng, 6, 0.4)
        k = random_knowledge(rng, 6, truth=truth)
        c = Constraints(k, 6)
        along = c.order(truth.topological_order())
        assert all(along.index(u) < along.index(v) for u, v in truth.edges())
        order = [int(v) for v in rng.permutation(6)]
        found = c.order(order)
        assert sorted(found) == list(range(6))
        assert not any(c.before[v, u] for u, v in combinations(found, 2))
        assert c.order(found) == found


def test_variables_go_by_name_or_index_and_groups_may_be_a_single_one() -> None:
    names = ["age", "dose", "cured"]
    by_name = Knowledge(tiers=["age", ["dose", "cured"]], required_arcs=[("dose", "cured")])
    by_index = Knowledge(tiers={0: 1950, 1: 2000, 2: 2000}, required_arcs=[(1, 2)])
    assert np.array_equal(Constraints(by_name, 3, names).codes, Constraints(by_index, 3).codes)
    assert Knowledge(roots="age") == Knowledge(roots=["age"])
    assert not Knowledge() and by_name
    assert eval(repr(by_name)) == by_name


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"required": [("a", "z")]}, "unknown variable"),
        ({"forbidden": [(0, 3)]}, "no variable at index"),
        ({"required": [("a", "b")], "forbidden": [("b", "a")]}, "both required and forbidden"),
        ({"required_arcs": [("a", "b")], "tiers": ["b", "a"]}, "both required and forbidden"),
        ({"required_arcs": [("a", "b")], "roots": "b"}, "both required and forbidden"),
        ({"required_arcs": [("a", "b"), ("b", "c"), ("c", "a")]}, "make a cycle"),
        (
            {
                "required_arcs": [("a", "b"), ("b", "c")],
                "required": [("a", "c")],
                "forbidden_arcs": [("a", "c")],
            },
            "both required and forbidden",
        ),
        ({"required": [("a", 0)]}, "two distinct variables"),
        ({"roots": "z"}, "unknown variable"),
    ],
)
def test_it_rejects_what_no_graph_agrees_with(options: dict, message: str) -> None:  # type: ignore[type-arg]
    with pytest.raises(ValueError, match=message):
        Constraints(Knowledge(**options), 3, ["a", "b", "c"])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"required": [("a", "a")]}, "two distinct variables"),
        ({"required": ["ab"]}, "two distinct variables"),
        ({"required_arcs": "ab"}, "sequence of pairs"),
        ({"required": [(0, 1.7)]}, "neither"),
        ({"tiers": [["a"], ["a", "b"]]}, "two tiers"),
        ({"tiers": "ab"}, "sequence of groups"),
    ],
)
def test_it_rejects_what_is_not_a_pair_or_a_tier(options: dict, message: str) -> None:  # type: ignore[type-arg]
    with pytest.raises(ValueError, match=message):
        Knowledge(**options)


def test_impose_puts_in_what_is_required_and_takes_out_what_is_forbidden() -> None:
    chain = DAG.from_edges(4, [(0, 1), (1, 2), (2, 3)])
    pairs = Knowledge.from_pairs([("a", "d")], [("b", "c")], names=["a", "b", "c", "d"])
    assert sorted(pairs.impose(chain).edges()) == [(0, 1), (0, 3), (2, 3)]
    assert Knowledge(tiers=["b", "a"]).impose(chain, list("abcd")).has_edge(1, 0)
    assert Knowledge().impose(chain) == chain
