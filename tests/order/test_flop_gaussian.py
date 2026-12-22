"""The compiled FLOP of the Gaussian scores against the generic one."""

import importlib
import random

import numpy as np
import pytest

from causalbase.data import ContinuousDataset
from causalbase.order import _flop_kernels as kernels
from causalbase.order import flop
from causalbase.scores import BGeScore, GaussianBICScore
from causalbase.scores._families import gaussian_of

# `causalbase.order.flop` is the function, which hides the module of that name.
flop_module = importlib.import_module("causalbase.order.flop")


def linear_sample(n_vars, edges_per_node, rows, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_vars)
    weights = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if rng.random() < 2 * edges_per_node / (n_vars - 1):
                weights[order[i], order[j]] = rng.uniform(0.4, 1.0) * rng.choice([-1, 1])
    X = np.zeros((rows, n_vars))
    for v in order:
        X[:, v] = X @ weights[:, v] + rng.normal(size=rows)
    return ContinuousDataset(X, [f"V{i}" for i in range(n_vars)])


SCORES = {
    "bic": lambda d: GaussianBICScore(d, penalty_discount=2.0),
    "bic_dense": lambda d: GaussianBICScore(d, penalty_discount=0.5, expected_parents=None),
    "bge": lambda d: BGeScore(d),
}


class GreedyEvaluator(flop_module._Evaluator):
    """The generic evaluator, one family at a time, with the grow-shrink of the kernels."""

    def grow(self, v, P, cur, Z):
        while True:
            options = [(self.add(v, P, w), -w) for w in flop_module._bits(Z & ~P)]
            if not options or max(options)[0] <= cur:
                return P, cur
            cur, w = max(options)
            P |= 1 << -w

    def shrink(self, v, P, cur):
        while P:
            options = [(self.ls(v, P & ~(1 << w)), -w) for w in flop_module._bits(P)]
            if max(options)[0] <= cur:
                break
            cur, w = max(options)
            P &= ~(1 << -w)
        return P, cur


@pytest.mark.parametrize("name", SCORES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_compiled_search_makes_the_moves_of_the_generic_one(name, seed):
    score = SCORES[name](linear_sample(12 + 4 * seed, 2, 800, seed))
    n = score.n_vars
    perm = random.Random(seed).sample(range(n), n)

    reference = GreedyEvaluator(score, n, 0, None)
    compiled = flop_module._GaussianSearch(gaussian_of(score))
    order = np.array(perm)
    compiled._run(kernels.fit_all, order)
    masks, scores = [0] * n, [0.0] * n
    before = 0
    for v in perm:
        masks[v], scores[v] = reference.fit(v, before)
        before |= 1 << v

    def check():
        families = compiled.families
        got = [sum(1 << u for u in families.parents[v, : families.size[v]]) for v in range(n)]
        assert order.tolist() == perm and got == masks
        assert families.value[:n, kernels.SCORE] == pytest.approx(scores, rel=1e-9)

    check()
    moved = 0
    for _ in range(3):
        for v in list(perm):
            gain = flop_module._reinsert(reference, perm, masks, scores, v)
            assert compiled._run(kernels.reinsert, order, v) == pytest.approx(gain, abs=1e-6)
            moved += gain > 0
            check()
    assert moved > n // 2


@pytest.mark.parametrize("name", SCORES)
def test_the_local_search_ends_where_no_reinsertion_improves(name):
    score = SCORES[name](linear_sample(15, 2, 800, 9))
    perm, masks, scores = flop_module._GaussianSearch(gaussian_of(score)).local_search(
        list(range(15)), None
    )
    reference = GreedyEvaluator(score, 15, 0, None)
    for v in list(perm):
        assert flop_module._reinsert(reference, perm, masks, scores, v) == 0.0


def test_more_parents_than_the_kernels_first_make_room_for():
    # One sink of thirty independent causes.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 31))
    X[:, 30] = X[:, :30].sum(axis=1) + 0.1 * rng.normal(size=4000)
    score = GaussianBICScore(ContinuousDataset(X, [f"V{i}" for i in range(31)]))
    result = flop(score, list(range(31)), max_iter=0, random_state=0)
    assert result.dag.parents(30) == frozenset(range(30))
    assert result.score == pytest.approx(score.score_dag(result.dag), rel=1e-9)


def test_a_variable_that_others_determine_does_not_break_the_search():
    data = linear_sample(8, 1, 500, 3)
    X = np.column_stack([data.values, data.values[:, 0], data.values[:, 1] + data.values[:, 2]])
    X = np.column_stack([X, np.ones(500)])
    score = GaussianBICScore(ContinuousDataset(X, [f"V{i}" for i in range(11)]))
    result = flop(score, max_iter=3, random_state=0)
    assert np.isfinite(result.score)
    assert result.score == pytest.approx(score.score_dag(result.dag), rel=1e-9)


def test_a_score_of_ones_own_keeps_its_families():
    # A subclass may change any family, so the compiled formula does not apply to it.
    class NoEdgesIntoZero(GaussianBICScore):
        def compute_family(self, node, parents):
            value = super().compute_family(node, parents)
            return value - 1e9 * len(parents) if node == 0 else value

        def compute_extensions(self, node, parents, extra):
            return np.array(
                [self.compute_family(node, np.sort(np.append(parents, x))) for x in extra]
            )

    score = NoEdgesIntoZero(linear_sample(8, 2, 500, 0))
    assert flop(score, max_iter=3, random_state=0).dag.parents(0) == frozenset()


def test_the_same_random_state_gives_the_same_search():
    score = GaussianBICScore(linear_sample(20, 2, 1000, 4))
    one, two = (flop(score, max_iter=5, random_state=7) for _ in range(2))
    assert one.score == two.score and one.info["order"] == two.info["order"]
    limited = flop(score, time_limit=1e-6, random_state=7)
    assert limited.score == pytest.approx(score.score_dag(limited.dag), rel=1e-9)
