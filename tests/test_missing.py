"""Learning from data with missing values."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kstest

from _constraint_data import linear_gaussian
from _mixed_data import mixed_network
from causalbase import CDNOD, FLOP, GES, PC, XGES, Bootstrap, HillClimbing
from causalbase.constraint import make_ci_test
from causalbase.data._incomplete import Incomplete, read_incomplete
from causalbase.data._moments import moments
from causalbase.datasets import load_network
from causalbase.graph import DAG
from causalbase.graph.cpdag import dag_to_cpdag
from causalbase.metrics import shd

CHAIN = DAG.from_edges(6, [(0, 1), (1, 2), (3, 2), (2, 4), (4, 5)])


def holes(frame, share, seed):
    """Leave out a share of the cells, whatever they hold."""
    gone = np.random.default_rng(seed).random(frame.shape) < share
    return frame.astype(object).mask(gone).infer_objects()


@pytest.fixture(scope="module")
def numbers():
    x = linear_gaussian(CHAIN, 3000, seed=2)
    return pd.DataFrame(x, columns=list("abcdef"))


@pytest.fixture(scope="module")
def child():
    bundle = load_network("child")
    return bundle.data.to_pandas(), dag_to_cpdag(bundle.truth)


# ---------------------------------------------------------------- reading


def test_missing_values_are_refused_by_default(numbers):
    table = holes(numbers, 0.1, seed=0)
    for model in (GES(criterion="gaussian_bic"), GES(criterion="mixed_bic"), GES(), PC()):
        with pytest.raises(ValueError, match=r"missing.*missing='em'"):
            model.fit(table)
    with pytest.raises(ValueError, match="missing must be one of"):
        GES(missing="drop").fit(numbers)


def test_reading_keeps_what_is_observed():
    frame = pd.DataFrame(
        {"u": [1.0, np.nan, 3.0, np.nan], "k": ["a", "b", None, None], "g": [0, 1, 1, np.nan]}
    )
    data = read_incomplete(frame, "mixed")
    assert isinstance(data, Incomplete)
    assert data.n_rows == 3  # the empty row says nothing
    assert data.missing.tolist() == [
        [False, False, False],
        [True, False, False],
        [False, True, False],
    ]
    assert data.filled.categories == (None, ("a", "b"), None)
    levels = read_incomplete(frame, "categories").filled.categories
    assert levels == (("1", "3"), ("a", "b"), ("0", "1"))  # not "1.0"
    part = data.subset(np.array([1, 2]))
    assert part.missing.tolist() == data.missing[1:].tolist() and part.names == ("u", "k", "g")


def test_a_column_without_values_is_named(numbers):
    with pytest.raises(ValueError, match="'b' has no values"):
        GES(criterion="gaussian_bic", missing="em").fit(numbers.assign(b=np.nan))


def test_complete_data_give_the_same_with_either(numbers, child):
    for model, table in ((GES(criterion="gaussian_bic"), numbers), (GES(), child[0])):
        plain = model.fit(table)
        asked = GES(criterion=model.criterion, missing="em").fit(table)
        assert asked.score_ == plain.score_ and asked.cpdag_ == plain.cpdag_


# ---------------------------------------------------------------- moments


def _em(x, steps):
    """The EM algorithm for the mean and covariance of a Gaussian, one row at a time."""
    n, p = x.shape
    mean, cov = np.nanmean(x, axis=0), np.diag(np.nanvar(x, axis=0))
    for _ in range(steps):
        total, square = np.zeros(p), np.zeros((p, p))
        for row in x:
            m = np.isnan(row)
            y, extra = row.copy(), np.zeros((p, p))
            if m.any():
                beta = cov[np.ix_(m, ~m)] @ np.linalg.inv(cov[np.ix_(~m, ~m)])
                y[m] = mean[m] + beta @ (row[~m] - mean[~m])
                extra[np.ix_(m, m)] = cov[np.ix_(m, m)] - beta @ cov[np.ix_(~m, m)]
            total += y
            square += np.outer(y, y) + extra
        mean = total / n
        cov = square / n - np.outer(mean, mean)
    return mean, cov


def test_moments_are_the_maximum_likelihood_ones():
    x = linear_gaussian(CHAIN, 150, seed=0)
    x[np.random.default_rng(1).random(x.shape) < 0.25] = np.nan
    found = moments(read_incomplete(x[~np.isnan(x).all(axis=1)], "numbers"))
    mean, cov = _em(x, 400)
    scale = np.sqrt(np.diag(cov))
    np.testing.assert_allclose(found.mean, mean, atol=2e-3 * scale.max())
    np.testing.assert_allclose(
        found.covariance / np.outer(scale, scale), cov / np.outer(scale, scale), atol=2e-3
    )
    assert 0.5 * 150 < found.n_rows < 0.75 * 150


def test_moments_survive_columns_that_others_determine(numbers):
    table = holes(numbers.assign(copy=numbers["a"], sum=numbers["a"] + numbers["b"]), 0.2, seed=1)
    found = moments(read_incomplete(table, "numbers"))
    assert np.isfinite(found.covariance).all()
    i, j = 0, 6
    r = found.covariance[i, j] / np.sqrt(found.covariance[i, i] * found.covariance[j, j])
    assert r > 0.999


# ---------------------------------------------------------------- learning


@pytest.mark.parametrize("model", [GES, XGES, HillClimbing, FLOP])
@pytest.mark.parametrize("criterion", ["gaussian_bic", "bge", "mixed_bic"])
def test_scores_of_amounts(numbers, model, criterion):
    more = {
        HillClimbing: {"tabu_length": 30, "max_tabu_moves": 30},
        FLOP: {"max_iter": 2, "time_limit": None},
    }.get(model, {})
    fitted = model(criterion=criterion, missing="em", degree=1, **more)
    fitted.fit(holes(numbers, 0.2, seed=0))
    assert fitted.cpdag_ == dag_to_cpdag(CHAIN)
    assert fitted.score_ > GES(criterion=criterion).fit(numbers).score_  # of fewer rows


def test_values_missing_where_another_variable_is_high(numbers):
    """The complete rows, and the mean in place of each gap, are both off."""
    gone = numbers["b"] > 0
    table = numbers.assign(c=numbers["c"].mask(gone), e=numbers["e"].mask(gone))
    fitted = GES(criterion="gaussian_bic", missing="em").fit(table)
    assert fitted.cpdag_ == dag_to_cpdag(CHAIN)
    mean = GES(criterion="gaussian_bic").fit(table.fillna(table.mean()))
    assert shd(dag_to_cpdag(CHAIN), mean.cpdag_) >= 2


@pytest.mark.parametrize("criterion", ["bdeu", "bic"])
def test_scores_of_categories(child, criterion):
    table, truth = child
    gaps = holes(table, 0.1, seed=0)
    fitted = GES(criterion=criterion, missing="em").fit(gaps)
    assert shd(truth, fitted.cpdag_) <= 1
    mode = GES(criterion=criterion).fit(gaps.fillna(gaps.mode().iloc[0]))
    assert shd(truth, mode.cpdag_) > shd(truth, fitted.cpdag_)
    again = GES(criterion=criterion, missing="em").fit(gaps)
    assert again.score_ == fitted.score_  # the draws are always the same


def test_mixed_data():
    data, dag = mixed_network(4000, seed=0)
    fitted = GES(criterion="mixed_bic", missing="em").fit(holes(data.to_pandas(), 0.1, seed=0))
    assert fitted.cpdag_ == dag_to_cpdag(dag)


def test_held_out_rows(numbers, child):
    train, test = numbers[:2000], numbers[2000:]
    full = GES(criterion="gaussian_bic").fit(train).score(test)
    gaps = GES(criterion="gaussian_bic", missing="em").fit(holes(train, 0.2, seed=0)).score(test)
    assert gaps == pytest.approx(full, abs=0.02)
    table = child[0]
    full = GES().fit(table[:4000]).score(table[4000:])
    gaps = GES(missing="em").fit(holes(table[:4000], 0.1, seed=0)).score(table[4000:])
    assert gaps == pytest.approx(full, abs=0.1)


def test_bootstrap_keeps_the_gaps(numbers):
    model = Bootstrap(GES(criterion="gaussian_bic", missing="em"), n_resamples=5, random_state=0)
    model.fit(holes(numbers, 0.2, seed=0))
    assert model.edge_frequencies_.loc["a", "b"] == 1.0


# ---------------------------------------------------------------- tests of independence


@pytest.mark.parametrize("test,kind", [("chisq", "categories"), ("gsq", "categories")])
def test_discrete_tests_use_the_rows_they_can(child, test, kind):
    gaps = holes(child[0].iloc[:, :6], 0.2, seed=0)
    ci = make_ci_test(test, read_incomplete(gaps, kind))
    for x, y, cond in ((0, 1, ()), (4, 2, (5,)), (1, 5, (0, 2))):
        rows = gaps.iloc[:, [x, y, *cond]].dropna()
        alone = make_ci_test(test, rows)
        expected = alone.test(0, 1, range(2, 2 + len(cond)))
        assert ci.test(x, y, cond).statistic == pytest.approx(expected.statistic, rel=1e-9)
        assert ci.test(x, y, cond).dof == expected.dof


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize("test", ["chisq", "fisherz", "mixed"])
def test_pc_with_gaps(child, numbers, test, n_jobs):
    if test == "chisq":
        table, truth = child
        full = PC(test=test, alpha=0.01).fit(table)
        fitted = PC(test=test, alpha=0.01, missing="em", n_jobs=n_jobs).fit(holes(table, 0.1, 0))
        assert shd(full.cpdag_, fitted.cpdag_) <= 0.5 * len(truth.adjacency())
    else:
        model = PC(test=test, alpha=0.001, missing="em", n_jobs=n_jobs, degree=1)
        assert model.fit(holes(numbers, 0.2, seed=0)).cpdag_ == dag_to_cpdag(CHAIN)


def test_the_compiled_search_runs_the_same_tests(child):
    from causalbase.constraint import CITest, pc

    fast = make_ci_test("chisq", read_incomplete(holes(child[0], 0.15, seed=0), "categories"))

    class Slow(CITest):
        n_vars, names = fast.n_vars, fast.names

        def test(self, x, y, cond=()):
            return fast.test(x, y, cond)

    a, b = pc(fast, 0.05, 2), pc(Slow(), 0.05, 2)
    assert a.cpdag == b.cpdag and (a.sepsets, a.n_tests) == (b.sepsets, b.n_tests)


def test_pvalues_under_independence_are_not_too_small():
    rng = np.random.default_rng(0)
    p = []
    for _ in range(400):
        z = rng.normal(size=300)
        x = np.column_stack([z + rng.normal(size=300), z + rng.normal(size=300), z])
        x[rng.random(x.shape) < 0.2] = np.nan
        ci = make_ci_test("fisherz", read_incomplete(x, "numbers"))
        p.append(ci.pvalue(0, 1, [2]))
    assert np.mean(np.array(p) < 0.05) < 0.09
    assert kstest(p, "uniform").statistic < 0.12


def test_cdnod(numbers):
    c = np.repeat([0, 1], 1500)
    table = numbers.assign(a=numbers["a"] + 2.0 * c, b=numbers["b"] + 1.5 * c)
    model = CDNOD(alpha=0.001, missing="em").fit(holes(table, 0.1, seed=0), c)
    assert "a" in model.changing_ and "f" not in model.changing_
    with pytest.raises(ValueError, match="c has missing values"):
        CDNOD(missing="em").fit(table, np.where(c == 0, np.nan, 1.0))
