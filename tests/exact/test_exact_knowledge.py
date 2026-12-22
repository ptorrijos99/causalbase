"""The exact searches under knowledge, against every DAG that agrees with it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from _knowledge_cases import agrees, all_dags, random_dag, random_knowledge
from causalbase import ExactSearch, Knowledge
from causalbase.data import as_continuous, as_discrete
from causalbase.exact import exact_search
from causalbase.scores import FamilyScore, make_score

DAGS = all_dags(4)


class Other(FamilyScore):
    """A score without kernels of its own here."""

    def __init__(self, score: FamilyScore) -> None:
        self._score = score
        super().__init__(score.n_vars, expected_parents=None)

    def compute_family(self, node, parents):  # type: ignore[no-untyped-def]
        return self._score.local_score(node, parents)


def _score(criterion: str, n: int, rng: np.random.Generator):  # type: ignore[no-untyped-def]
    dag = random_dag(rng, n, 0.6)
    x = np.zeros((200, n))
    for v in dag.topological_order():
        x[:, v] = rng.normal(size=200) + sum(0.8 * x[:, u] for u in dag.parents(v))
    if criterion in ("gaussian_bic", "bge"):
        return make_score(criterion, as_continuous(x)), dag
    return make_score(criterion, as_discrete((x > 0).astype(int))), dag


@pytest.mark.parametrize("max_parents", [None, 2, 3])
@pytest.mark.parametrize("criterion", ["bdeu", "bic", "bds", "gaussian_bic", "bge"])
def test_it_finds_the_best_dag_that_agrees(criterion: str, max_parents: int | None) -> None:
    if max_parents is not None:
        pytest.importorskip("pyscipopt")
    rng = np.random.default_rng(3)
    infeasible = 0
    for i in range(15):
        score, truth = _score(criterion, 4, rng)
        knowledge = random_knowledge(rng, 4, truth=truth if i % 2 else random_dag(rng, 4, 0.7))
        cap = 4 if max_parents is None else max_parents
        good = [
            score.score_dag(dag)
            for dag in DAGS
            if agrees(dag, knowledge) and max(len(dag.parents(v)) for v in range(4)) <= cap
        ]
        if not good:
            infeasible += 1
            with pytest.raises(ValueError, match="agrees with the knowledge"):
                exact_search(score, max_parents=max_parents, knowledge=knowledge)
            continue
        result = exact_search(
            score, max_parents=max_parents, knowledge=knowledge, initial_order=range(4)
        )
        assert agrees(result.dag, knowledge), knowledge
        assert result.score == pytest.approx(max(good), abs=1e-7), knowledge
        assert score.score_dag(result.dag) == pytest.approx(result.score)


def test_too_many_required_parents_for_the_limit() -> None:
    pytest.importorskip("pyscipopt")
    score, _ = _score("bdeu", 4, np.random.default_rng(0))
    arcs = Knowledge(required_arcs=[(0, 3), (1, 3), (2, 3)])
    pairs = Knowledge(required=[(a, b) for a in range(4) for b in range(a)])
    for knowledge in (arcs, pairs):
        with pytest.raises(ValueError, match="at most 1 parents"):
            exact_search(score, max_parents=1, knowledge=knowledge)


def test_the_estimator_takes_it() -> None:
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, 500)
    b = np.where(rng.random(500) < 0.9, a, 1 - a)
    frame = pd.DataFrame({"a": a, "b": b})
    for cap in (None, 1):
        if cap is not None:
            pytest.importorskip("pyscipopt")
        model = ExactSearch(max_parents=cap, knowledge=Knowledge(tiers=["b", "a"])).fit(frame)
        assert model.adjacency_.loc["b", "a"] == 1 and model.adjacency_.loc["a", "b"] == 0


def test_a_score_without_kernels_takes_it_too() -> None:
    rng = np.random.default_rng(5)
    for _ in range(5):
        score, truth = _score("bic", 5, rng)
        knowledge = random_knowledge(rng, 5, truth=truth)
        known = exact_search(score, knowledge=knowledge)
        assert exact_search(Other(score), knowledge=knowledge).score == pytest.approx(known.score)
