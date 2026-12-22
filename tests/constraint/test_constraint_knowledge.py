"""PC and CD-NOD under knowledge."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from _knowledge_cases import random_dag, random_knowledge
from causalbase import CDNOD, PC, Knowledge
from causalbase.constraint import (
    ChiSquare,
    CITest,
    CITestResult,
    DSeparation,
    FisherZ,
    cdnod,
    pc,
)
from causalbase.graph import DAG
from causalbase.graph.cpdag import dag_to_cpdag
from causalbase.knowledge import Constraints


def test_with_d_separation_pc_returns_the_dags_of_the_class_that_agree() -> None:
    rng = np.random.default_rng(0)
    fewer = settled = 0
    for i in range(300):
        n = 4 + i % 4
        truth = random_dag(rng, n, 0.5)
        knowledge = random_knowledge(rng, n, truth=truth)
        free, found = pc(DSeparation(truth)), pc(DSeparation(truth), knowledge=knowledge)
        expected = Constraints(knowledge, n).orient(dag_to_cpdag(truth))
        assert found.cpdag == expected, (truth.edges(), knowledge)
        fewer += found.n_tests < free.n_tests
        settled += found.cpdag != free.cpdag
    assert fewer > 100 and settled > 50


class _Noise(CITest):
    """Answers at random, the same each time."""

    def __init__(self, n: int, seed: int) -> None:
        self.n_vars, self.names = n, tuple(f"x{i}" for i in range(n))
        self._seed = seed

    def test(self, x: int, y: int, cond=()) -> CITestResult:  # type: ignore[no-untyped-def]
        key = [self._seed, min(x, y), max(x, y), *sorted(int(v) for v in cond)]
        return CITestResult(0.0, float(np.random.default_rng(key).random() ** 4), 1.0)


def test_whatever_the_tests_say_the_result_agrees_and_has_no_cycle() -> None:
    rng = np.random.default_rng(1)
    for seed in range(200):
        knowledge = random_knowledge(rng, 6, truth=random_dag(rng, 6, 0.5))
        known = Constraints(knowledge, 6)
        found = pc(_Noise(6, seed), knowledge=knowledge).cpdag
        a = found.adjacency().astype(bool)
        assert not (a & ~a.T & ~known.may).any()
        assert not (a & a.T & ~(known.may & known.may.T)).any()
        assert not (known.must & ~(a | a.T)).any()
        DAG.from_edges(6, [(int(u), int(v)) for u, v in np.argwhere(a & ~a.T)])  # no cycle


@pytest.mark.parametrize("kind", ["fisherz", "chisq"])
def test_the_compiled_levels_learn_what_single_tests_do(kind: str) -> None:
    class OneAtATime(CITest):
        def __init__(self, inner: CITest) -> None:
            self.inner, self.n_vars, self.names = inner, inner.n_vars, inner.names

        def test(self, x: int, y: int, cond=()) -> CITestResult:  # type: ignore[no-untyped-def]
            return self.inner.test(x, y, cond)

    rng = np.random.default_rng(2)
    for _ in range(6):
        truth = random_dag(rng, 7, 0.5)
        x = np.zeros((300, 7))
        for v in truth.topological_order():
            x[:, v] = rng.normal(size=300) + sum(0.7 * x[:, u] for u in truth.parents(v))
        knowledge = random_knowledge(rng, 7, truth=truth)
        test = FisherZ(x) if kind == "fisherz" else ChiSquare((x > 0).astype(int))
        a, b = pc(test, knowledge=knowledge), pc(OneAtATime(test), knowledge=knowledge)
        assert a.cpdag == b.cpdag and a.sepsets == b.sepsets and a.n_tests == b.n_tests


def test_cdnod_adds_that_nothing_causes_the_context() -> None:
    rng = np.random.default_rng(3)
    for _ in range(100):
        dag = random_dag(rng, 5, 0.5)
        knowledge = random_knowledge(rng, 5, truth=dag)
        changing = [v for v in range(5) if rng.random() < 0.4 and v not in knowledge.roots]
        truth = DAG.from_edges(6, [*dag.edges(), *((5, v) for v in changing)])
        found = cdnod(DSeparation(truth), knowledge=knowledge)
        known = Constraints(
            Knowledge(**{**vars(knowledge), "roots": [*knowledge.roots, 5]}),  # type: ignore[arg-type]
            6,
        )
        assert found.cpdag == known.orient(dag_to_cpdag(truth))
        assert found.changing == tuple(changing)


def test_the_estimators_take_it_by_name() -> None:
    rng = np.random.default_rng(4)
    a = rng.normal(size=2000)
    b = a + rng.normal(size=2000)
    frame = pd.DataFrame({"b": b, "a": a, "site": np.repeat([0, 1], 1000)})
    knowledge = Knowledge(tiers=["a", "b"])
    assert PC().fit(frame[["b", "a"]]).cpdag_.undirected_edges() == [(0, 1)]
    model = PC(knowledge=knowledge).fit(frame[["b", "a"]])
    assert model.cpdag_.directed_edges() == [(1, 0)]
    assert CDNOD(knowledge=knowledge).fit(frame, "site").cpdag_.directed_edges() == [(1, 0)]
    for cls, args in ((PC, ()), (CDNOD, ("site",))):
        with pytest.raises(ValueError, match="unknown variable"):
            cls(knowledge=Knowledge(roots="z")).fit(frame, *args)
