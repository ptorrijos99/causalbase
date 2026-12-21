"""CD-NOD against what the augmented graph implies, and the estimator's handling of C."""

from __future__ import annotations

import hypothesis.strategies as st
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from causalbase import CDNOD
from causalbase.constraint import CITest, CITestResult, DSeparation, FisherZ, GSquare, cdnod
from causalbase.graph import DAG, PDAG, dag_to_cpdag
from causalbase.graph.cpdag import apply_meek_rules


@st.composite
def _augmented(draw: st.DrawFn, max_nodes: int = 7) -> tuple[DAG, list[int]]:
    """A DAG over the variables plus C, the last node, with edges from C to the changing ones."""
    n = draw(st.integers(1, max_nodes))
    order = draw(st.permutations(range(n)))
    edges = [
        (order[i], order[j])
        for i in range(n)
        for j in range(i + 1, n)
        if draw(st.integers(0, 2)) == 0
    ]
    changing = sorted(draw(st.sets(st.integers(0, n - 1))))
    return DAG.from_edges(n + 1, edges + [(n, v) for v in changing]), changing


def _expected(dag: DAG) -> PDAG:
    """The class of the augmented DAG, every edge at C directed out of it, closed under Meek."""
    c = dag.num_nodes - 1
    expected = dag_to_cpdag(dag)
    for v in sorted(expected.undirected_neighbors(c)):
        expected.orient(c, v)
    apply_meek_rules(expected)
    return expected


@given(_augmented())
@settings(max_examples=300, deadline=None)
def test_with_d_separation_cdnod_returns_the_augmented_class_with_c_as_a_cause(
    case: tuple[DAG, list[int]],
) -> None:
    dag, changing = case
    result = cdnod(DSeparation(dag))
    assert result.changing == tuple(changing)
    assert result.cpdag == _expected(dag)


class _RandomTest(CITest):
    """A test whose p-values are noise: whatever it says, C must stay a root."""

    def __init__(self, n: int, seed: int) -> None:
        self.n_vars = n
        self.names = tuple(f"x{i}" for i in range(n))
        self.seed = seed

    def test(self, x: int, y: int, cond=()) -> CITestResult:  # type: ignore[no-untyped-def]
        key = (min(x, y), max(x, y), *sorted(cond))
        p = float(np.random.default_rng([self.seed, *key]).random())
        return CITestResult(p, p)


def test_c_is_never_a_child_whatever_the_tests_say() -> None:
    for seed in range(40):
        n = 3 + seed % 5
        result = cdnod(_RandomTest(n, seed), alpha=0.5)
        c = n - 1
        assert not result.cpdag.parents(c)
        assert not result.cpdag.undirected_neighbors(c)
        assert result.changing == tuple(sorted(result.cpdag.children(c)))


def _domains(n_per: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """x0 -> x1 -> x2 <- x3; the mechanisms of x0 and x2 change between three domains."""
    rng = np.random.default_rng(seed)
    c = np.repeat([0, 1, 2], n_per)
    n = len(c)
    x0 = rng.normal(size=n) + np.array([0.0, 1.5, 3.0])[c]
    x1 = 0.9 * x0 + rng.normal(size=n)
    x3 = rng.normal(size=n)
    x2 = 0.8 * x1 + 0.8 * x3 + np.array([0.0, -2.0, -4.0])[c] + rng.normal(size=n)
    return np.column_stack([x0, x1, x2, x3]), c


def test_changing_mechanisms_orient_what_pc_cannot() -> None:
    x, c = _domains(3000, 0)
    model = CDNOD(alpha=0.01).fit(x, c)
    assert model.changing_ == ["x0", "x2"]
    # C -> x0 -> x1 orients the chain; x2 is a collider of x1, x3 and C.
    assert model.cpdag_.directed_edges() == [(0, 1), (1, 2), (3, 2)]
    assert model.augmented_cpdag_.children(4) == frozenset({0, 2})
    assert model.context_name_ == "C"


def test_c_can_be_a_column_by_name_or_position() -> None:
    x, c = _domains(1000, 1)
    frame = pd.DataFrame(x, columns=["a", "b", "c", "d"]).assign(site=c)
    by_array = CDNOD().fit(x, c)
    by_name = CDNOD().fit(frame, "site")
    by_position = CDNOD().fit(np.column_stack([x, c]), -1)
    assert by_name.context_name_ == "site"
    assert list(by_name.feature_names_in_) == ["a", "b", "c", "d"]
    assert by_name.cpdag_ == by_array.cpdag_ == by_position.cpdag_
    assert by_name.n_features_in_ == 4


def test_discrete_tests_take_c_as_a_level() -> None:
    rng = np.random.default_rng(0)
    c = np.repeat(["h1", "h2"], 2000)
    a = (rng.random(4000) < np.where(c == "h1", 0.2, 0.7)).astype(int)
    b = (a + (rng.random(4000) < 0.2)) % 2
    model = CDNOD(test="gsq").fit(np.column_stack([a, b]), c)
    assert model.changing_ == ["x0"]
    assert model.cpdag_.directed_edges() == [(0, 1)]
    aug = np.column_stack([a, b, (c == "h2").astype(int)])
    assert model.augmented_cpdag_ == cdnod(GSquare(aug)).cpdag


def test_bad_contexts_are_refused() -> None:
    x, c = _domains(100, 0)
    with pytest.raises(ValueError, match="one per row"):
        CDNOD().fit(x, c[:-1])
    with pytest.raises(ValueError, match="no column"):
        CDNOD().fit(pd.DataFrame(x, columns=list("abcd")), "site")
    with pytest.raises(ValueError, match="no column names"):
        CDNOD().fit(x, "site")
    with pytest.raises(ValueError, match="not a column"):
        CDNOD().fit(x, 7)
    with pytest.raises(ValueError, match="context"):
        cdnod(FisherZ(x), context=4)


def test_the_estimator_contract() -> None:
    sklearn_base = pytest.importorskip("sklearn.base")
    assert repr(CDNOD()) == "CDNOD()"
    model = CDNOD(alpha=0.01, test="gsq")
    assert sklearn_base.clone(model).get_params() == model.get_params()
    x, c = _domains(100, 0)
    for kwargs, match in [({"alpha": 0.0}, "alpha"), ({"test": "kci"}, "test")]:
        with pytest.raises(ValueError, match=match):
            CDNOD(**kwargs).fit(x, c)
