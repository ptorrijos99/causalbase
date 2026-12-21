"""PC against the definition of what it learns, and the estimator's contract."""

from __future__ import annotations

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings

from causalbase import PC
from causalbase.constraint import (
    ChiSquare,
    CITest,
    CITestResult,
    DSeparation,
    FisherZ,
    GSquare,
    PCResult,
    pc,
)
from causalbase.datasets import load_asia, load_network
from causalbase.exceptions import NotFittedError
from causalbase.graph import DAG, PDAG, dag_to_cpdag


@st.composite
def _dags(draw: st.DrawFn, max_nodes: int = 8) -> DAG:
    n = draw(st.integers(1, max_nodes))
    order = draw(st.permutations(range(n)))
    edges = [
        (order[i], order[j])
        for i in range(n)
        for j in range(i + 1, n)
        if draw(st.integers(0, 2)) == 0
    ]
    return DAG.from_edges(n, edges)


@given(_dags())
@settings(max_examples=300, deadline=None)
def test_with_d_separation_pc_returns_the_cpdag_of_the_dag(dag: DAG) -> None:
    """With perfect tests PC is exact: same skeleton, same v-structures (Verma & Pearl)."""
    result = pc(DSeparation(dag))
    assert result.cpdag == dag_to_cpdag(dag)
    for (i, j), sepset in result.sepsets.items():
        assert DSeparation(dag).d_separated(i, j, sepset)


@pytest.mark.parametrize("name", ["asia", "child", "alarm"])
def test_with_d_separation_pc_recovers_the_bundled_networks(name: str) -> None:
    truth = load_network(name).truth
    assert pc(DSeparation(truth)).cpdag == dag_to_cpdag(truth)


def _linear_gaussian(dag: DAG, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros((n, dag.num_nodes))
    for v in dag.topological_order():
        x[:, v] = rng.normal(size=n)
        for p in dag.parents(v):
            x[:, v] += rng.uniform(0.5, 1.5) * rng.choice([-1.0, 1.0]) * x[:, p]
    return x


def test_the_skeleton_does_not_depend_on_the_order_of_the_variables() -> None:
    """PC-stable: the edges and separating nodes are the same in any column order."""
    truth = load_network("child").truth
    x = _linear_gaussian(truth, 500, 0)
    base = pc(FisherZ(x), alpha=0.05)
    for seed in range(3):
        perm = np.random.default_rng(seed).permutation(truth.num_nodes)
        result = pc(FisherZ(x[:, perm]), alpha=0.05)  # column i holds variable perm[i]
        adjacency = result.cpdag.adjacency()
        skeleton = adjacency | adjacency.T
        original = base.cpdag.adjacency() | base.cpdag.adjacency().T
        assert np.array_equal(skeleton[np.ix_(_inv(perm), _inv(perm))], original)
        nodes = {
            tuple(sorted((int(perm[i]), int(perm[j])))): frozenset(int(perm[k]) for k in s)
            for (i, j), s in result.separating_nodes.items()
        }
        assert nodes == base.separating_nodes


def _inv(perm: np.ndarray) -> np.ndarray:
    inverse = np.empty_like(perm)
    inverse[perm] = np.arange(len(perm))
    return inverse


def test_a_large_sample_recovers_a_small_network() -> None:
    # 0 -> 2 <- 1, 2 -> 3 -> 4: one v-structure, and Meek's first rule orients the chain.
    truth = DAG.from_edges(5, [(0, 2), (1, 2), (2, 3), (3, 4)])
    for seed in range(3):
        x = _linear_gaussian(truth, 20000, seed)
        assert pc(FisherZ(x), alpha=0.01).cpdag == dag_to_cpdag(truth)


class _Separations(CITest):
    """Independent exactly for the listed (pair, set): a sample whose tests contradict a DAG."""

    def __init__(self, n: int, separations: dict[tuple[int, int], set[int]]) -> None:
        self.n_vars = n
        self.names = tuple(f"x{i}" for i in range(n))
        self.separations = separations

    def test(self, x: int, y: int, cond=()) -> CITestResult:  # type: ignore[no-untyped-def]
        p = float(self.separations.get((min(x, y), max(x, y))) == set(cond))
        return CITestResult(p, p)


def _has_directed_cycle(pdag: PDAG) -> bool:
    adjacency = np.zeros((pdag.num_nodes, pdag.num_nodes), dtype=bool)
    for u, v in pdag.directed_edges():
        adjacency[u, v] = True
    try:
        DAG.from_amat(adjacency)
    except ValueError:
        return True
    return False


def test_meek_rules_never_close_a_directed_cycle() -> None:
    # Skeleton 0-1, 0-2, 0-3, 1-3, 3-4. The colliders 2 -> 0 <- 3 and 1 -> 3 <- 4
    # leave 1 -> 3 -> 0 next to 0 - 1; the first rule on 2 -> 0 - 1 would orient
    # 0 -> 1 and close a cycle, so only the second, 1 -> 0, may apply.
    test = _Separations(5, {(0, 4): {3}, (1, 2): {0}, (1, 4): set(), (2, 3): set(), (2, 4): set()})
    cpdag = pc(test).cpdag
    assert cpdag.directed_edges() == [(1, 0), (1, 3), (2, 0), (3, 0), (4, 3)]
    assert not _has_directed_cycle(cpdag)


def test_colliders_never_close_a_directed_cycle() -> None:
    # Skeleton: the square 0-1-2-3-0 with a leaf on each corner (7-0, 4-1, 5-2, 6-3).
    # Each leaf is separated from the corner before it by the empty set, so the
    # colliders 3 -> 0 <- 7, 0 -> 1 <- 4 and 1 -> 2 <- 5 come first and 2 -> 3 <- 6
    # would close the square into a cycle: it is skipped and 2 - 3 stays undirected.
    edges = {(0, 1), (1, 2), (2, 3), (0, 3), (1, 4), (2, 5), (3, 6), (0, 7)}
    shielded = {(0, 2): {1, 3}, (1, 3): {0, 2}, (1, 7): {0}, (2, 4): {1}, (3, 5): {2}, (0, 6): {3}}
    separations = {
        (i, j): shielded.get((i, j), set())
        for i in range(8)
        for j in range(i + 1, 8)
        if (i, j) not in edges
    }
    cpdag = pc(_Separations(8, separations)).cpdag
    assert cpdag.directed_edges() == [(0, 1), (1, 2), (3, 0), (4, 1), (5, 2), (7, 0)]
    assert cpdag.undirected_edges() == [(2, 3), (3, 6)]
    assert not _has_directed_cycle(cpdag)


def test_max_cond_size_limits_the_levels() -> None:
    truth = DAG.from_edges(3, [(0, 1), (1, 2)])
    x = _linear_gaussian(truth, 5000, 0)
    marginal = pc(FisherZ(x), max_cond_size=0)
    assert marginal.max_level == 0
    assert marginal.cpdag.undirected_edges() == [(0, 1), (0, 2), (1, 2)]
    assert pc(FisherZ(x)).cpdag.undirected_edges() == [(0, 1), (1, 2)]


def test_the_estimator_learns_named_results() -> None:
    bundle = load_asia()
    model = PC(test="chisq", alpha=0.01).fit(bundle.data)
    assert list(model.feature_names_in_) == list(bundle.data.names)
    assert model.adjacency_.shape == (8, 8)
    assert model.n_tests_ > 0
    assert model.cpdag_ == pc(ChiSquare(bundle.data), 0.01).cpdag
    for (a, b), sepset in model.sepsets_.items():
        assert a in model.feature_names_in_ and b in model.feature_names_in_
        assert set(sepset) <= set(model.feature_names_in_)
    if model.dag_ is not None:
        assert dag_to_cpdag(model.dag_) == model.cpdag_


def test_the_estimator_contract() -> None:
    sklearn_base = pytest.importorskip("sklearn.base")
    model = PC()
    assert repr(model) == "PC()"
    with pytest.raises(NotFittedError):
        _ = model.adjacency_
    assert sklearn_base.clone(PC(alpha=0.01)).get_params() == PC(alpha=0.01).get_params()
    x = np.random.default_rng(0).normal(size=(100, 3))
    for kwargs, match in [
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": 1.5}, "alpha"),
        ({"alpha": True}, "alpha"),
        ({"test": "kci"}, "test"),
        ({"max_cond_size": -1}, "max_cond_size"),
        ({"max_cond_size": 1.5}, "max_cond_size"),
    ]:
        with pytest.raises(ValueError, match=match):
            PC(**kwargs).fit(x)
    with pytest.raises(ValueError, match="no rows"):
        PC().fit(np.zeros((0, 3)))


class _OneAtATime(CITest):
    """The same test, through the generic loop that calls `test` once per conditioning set."""

    def __init__(self, inner: CITest) -> None:
        self.inner = inner
        self.n_vars = inner.n_vars
        self.names = inner.names

    def test(self, x: int, y: int, cond=()) -> CITestResult:  # type: ignore[no-untyped-def]
        return self.inner.test(x, y, cond)


def _same_search(a: PCResult, b: PCResult) -> bool:
    return (
        a.cpdag == b.cpdag
        and a.sepsets == b.sepsets
        and a.separating_nodes == b.separating_nodes
        and a.max_level == b.max_level
        and a.n_tests == b.n_tests
    )


def test_the_compiled_levels_learn_what_single_tests_do() -> None:
    """Reused factors and counts, and the sets skipped at the upper end, change nothing."""
    truth = load_network("child").truth
    x = _linear_gaussian(truth, 300, 1)
    assert _same_search(pc(FisherZ(x)), pc(_OneAtATime(FisherZ(x))))
    rng = np.random.default_rng(0)
    # Six levels each: few, many and very many configurations of the conditioning sets.
    codes = rng.integers(0, 6, size=(400, 8))
    codes[:, 1] = (codes[:, 0] + rng.integers(0, 2, size=400)) % 6
    codes[:, 2] = (codes[:, 1] + codes[:, 3]) % 6
    for cls in (ChiSquare, GSquare):
        for alpha in (0.05, 0.5):
            assert _same_search(pc(cls(codes), alpha), pc(_OneAtATime(cls(codes)), alpha))


def test_threads_do_not_change_the_result() -> None:
    bundle = load_network("alarm")
    one = pc(ChiSquare(bundle.data, n_jobs=1))
    every = pc(ChiSquare(bundle.data, n_jobs=-1))
    assert _same_search(one, every)
    x = _linear_gaussian(bundle.truth, 2000, 0)
    assert _same_search(pc(FisherZ(x, n_jobs=1)), pc(FisherZ(x, n_jobs=-1)))
