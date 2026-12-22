"""The BIC of mixed data: every variable a block of columns of one Gaussian."""

import itertools
import math

import numpy as np
import pytest

from _mixed_data import mixed_network, random_mixed
from _problems import random_dag, random_gaussian
from causalbase.data import MixedDataset, as_mixed
from causalbase.graph import DAG
from causalbase.graph.cpdag import dag_to_cpdag
from causalbase.scores import GaussianBICScore, MixedBICScore, log_likelihood, make_score
from causalbase.search import ges


def _block(data, j, degree):
    x = data.values[:, j]
    if data.discrete[j]:
        return np.eye(len(data.categories[j]))[x.astype(int)][:, 1:]
    z = (x - x.mean()) / x.std()
    return np.column_stack([x, *(z**k for k in range(2, degree + 1))])


def _log_det(matrix):
    return np.linalg.slogdet(np.atleast_2d(np.cov(matrix, rowvar=False, bias=True)))[1]


def _gain(data, node, parents, degree, discount=1.0):
    """The score of a family less that of no parents, straight from its definition."""
    y = _block(data, node, degree)
    p = np.column_stack([_block(data, u, degree) for u in parents])
    ratio = _log_det(np.column_stack([y, p])) - _log_det(p) - _log_det(y)
    n = data.n_rows
    return -n / 2 * ratio - discount * math.log(n) / 2 * y.shape[1] * p.shape[1]


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_families_follow_the_definition(degree):
    data = random_mixed(5, 400, seed=degree)
    score = MixedBICScore(data, degree=degree, expected_parents=None, penalty_discount=1.5)
    for node in range(5):
        others = [u for u in range(5) if u != node]
        alone = score.local_score(node, [])
        for k in (1, 2, 4):
            for parents in itertools.combinations(others, k):
                gain = score.local_score(node, parents) - alone
                assert gain == pytest.approx(_gain(data, node, parents, degree, 1.5), rel=1e-6)


def test_extensions_are_the_families():
    data = random_mixed(7, 300, seed=4)
    score, other = (MixedBICScore(data) for _ in range(2))
    for node, parents in ((0, []), (3, [1]), (6, [0, 2, 5])):
        extra = [u for u in range(7) if u != node and u not in parents]
        together = score.local_scores_with(node, frozenset(parents), extra)
        one_by_one = [other.local_score(node, [*parents, x]) for x in extra]
        np.testing.assert_allclose(together, one_by_one, rtol=1e-10)


def test_amounts_alone_with_degree_one_give_the_gaussian_bic():
    data = random_gaussian(5, 300, seed=1)
    mixed = MixedBICScore(as_mixed(data), degree=1, penalty_discount=2.0)
    gaussian = GaussianBICScore(data, penalty_discount=2.0)
    for node, parents in ((0, []), (1, [0]), (4, [0, 2, 3])):
        assert mixed.local_score(node, parents) == pytest.approx(
            gaussian.local_score(node, parents), rel=1e-10
        )


@pytest.mark.parametrize("seed", range(4))
def test_equivalent_dags_score_the_same(seed):
    score = MixedBICScore(random_mixed(6, 250, seed))
    dag = random_dag(6, 0.5, seed)
    other = dag_to_cpdag(dag).to_dag()
    assert score.score_dag(dag) == pytest.approx(score.score_dag(other), rel=1e-10)
    assert score.score_equivalent


def test_units_and_the_order_of_the_levels_do_not_matter():
    data = random_mixed(6, 400, seed=0)
    changed = data.values.copy()
    for j in range(6):
        if data.discrete[j]:
            changed[:, j] = len(data.categories[j]) - 1 - changed[:, j]
        else:
            changed[:, j] = 1e4 - 1e3 * changed[:, j]
    first = MixedBICScore(data)
    second = MixedBICScore(MixedDataset(changed, data.names, data.categories))
    for node, parents in ((0, [1, 2]), (3, [4]), (5, [0, 1, 2, 3, 4])):
        gains = [s.local_score(node, parents) - s.local_score(node, []) for s in (first, second)]
        assert gains[0] == pytest.approx(gains[1], rel=1e-6)


def test_columns_that_say_nothing_do_not_break_it():
    data = random_mixed(3, 200, seed=2)
    values = np.column_stack([data.values, np.full(200, 3.0), np.zeros(200), data.values[:, 0]])
    names = [*data.names, "constant", "one_level", "copy"]
    wide = MixedDataset(values, names, [*data.categories, None, ("a", "b"), data.categories[0]])
    score = MixedBICScore(wide, expected_parents=None)
    for parent in (3, 4):  # neither gains nor costs anything
        assert score.local_score(1, [0, parent]) == pytest.approx(score.local_score(1, [0]))
        assert np.isfinite(score.local_score(parent, [0]))
    assert score.local_score(5, [0]) > score.local_score(5, [])  # a copy is explained
    assert score.local_score(1, [0, 5]) < score.local_score(1, [0])  # and adds nothing
    assert np.isfinite(score.score_dag(DAG.from_edges(6, [(0, 5), (5, 1), (3, 1), (4, 2)])))


def test_ges_finds_the_network():
    data, dag = mixed_network(3000, seed=0)
    truth = dag_to_cpdag(dag)
    assert np.array_equal(ges(MixedBICScore(data)).cpdag.adjacency(), truth.adjacency())


def test_held_out_rows_prefer_the_true_network():
    data, dag = mixed_network(4000, seed=1)
    train, test = data.subset(np.arange(3000)), data.subset(np.arange(3000, 4000))
    true = log_likelihood(dag, train, test)
    assert true > log_likelihood(DAG(5), train, test) + 100
    assert true > log_likelihood(dag, train, test, degree=1) + 50
    fewer = DAG.from_edges(5, [(0, 1), (1, 2), (1, 4)])
    assert true > log_likelihood(fewer, train, test)


def test_the_likelihood_of_amounts_is_the_gaussian_one():
    data = random_gaussian(4, 300, seed=3)
    dag = DAG.from_edges(4, [(0, 1), (2, 1), (1, 3)])
    train, test = data.subset(np.arange(200)), data.subset(np.arange(200, 300))
    assert log_likelihood(dag, as_mixed(train), as_mixed(test), degree=1) == pytest.approx(
        log_likelihood(dag, train, test), rel=1e-8
    )


def test_wrong_parameters_are_refused():
    data = random_mixed(3, 50, seed=0)
    for degree in (0, 1.5, True):
        with pytest.raises(ValueError, match="degree"):
            MixedBICScore(data, degree=degree)
    with pytest.raises(ValueError, match="penalty_discount"):
        MixedBICScore(data, penalty_discount=0.0)
    with pytest.raises(TypeError, match="MixedDataset"):
        make_score("mixed_bic", random_gaussian(3, 50, 0))
    assert isinstance(make_score("mixed_bic", data, degree=2), MixedBICScore)
