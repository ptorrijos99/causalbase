"""RCD under knowledge."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from _knowledge_cases import agrees, random_dag, random_knowledge
from causalbase import RCD, Knowledge
from causalbase.graph import DAG


def _sample(dag: DAG, rows: int, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros((rows, dag.num_nodes))
    for v in dag.topological_order():
        x[:, v] = rng.laplace(size=rows) + sum(0.7 * x[:, u] for u in dag.parents(v))
    return x


@pytest.mark.parametrize("method", ["exact", "deflation", "ratio", "sort"])
@pytest.mark.parametrize("pruning", ["adaptive_lasso", None])
def test_what_is_learned_agrees_with_it(method, pruning) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(0)
    for i in range(20):
        truth = random_dag(rng, 6, 0.5)
        told = truth if i % 2 else random_dag(rng, 6, 0.5)
        knowledge = random_knowledge(rng, 6, truth=told)
        for selection in ("fixed", "bic"):
            model = RCD(method, 4, pruning, selection, knowledge).fit(_sample(truth, 400, rng))
            assert agrees(model.dag_, knowledge), knowledge
            at = {int(name[1:]): i for i, name in enumerate(model.causal_order_)}
            assert all(at[u] < at[v] for u, v in model.dag_.edges())


def test_the_true_order_leaves_only_the_coefficients_to_learn() -> None:
    rng = np.random.default_rng(1)
    truth = random_dag(rng, 8, 0.4)
    x = _sample(truth, 5000, rng)
    knowledge = Knowledge(tiers=[[v] for v in truth.topological_order()])
    model = RCD(knowledge=knowledge).fit(x)
    assert model.causal_order_ == [f"x{v}" for v in truth.topological_order()]
    assert set(model.dag_.edges()) == set(truth.edges())


def test_a_required_arc_survives_the_pruning() -> None:
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(rng.laplace(size=(1000, 2)), columns=["a", "b"])
    assert RCD().fit(frame).dag_.num_edges == 0
    model = RCD(knowledge=Knowledge(required_arcs=[("b", "a")])).fit(frame)
    assert model.dag_.edges() == [(1, 0)]
    with pytest.raises(ValueError, match="unknown variable"):
        RCD(knowledge=Knowledge(roots="z")).fit(frame)
