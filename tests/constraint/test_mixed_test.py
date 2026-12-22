"""The likelihood-ratio test of mixed data, and the searches that use it."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from _mixed_data import mixed_network, random_mixed
from causalbase import CDNOD, PC
from causalbase.constraint import CITest, FisherZ, MixedTest, make_ci_test, pc
from causalbase.graph.cpdag import dag_to_cpdag


def _columns(data, nodes, degree):
    blocks = [np.zeros((data.n_rows, 0))]
    for j in nodes:
        x = data.values[:, j]
        if data.discrete[j]:
            blocks.append(np.eye(len(data.categories[j]))[x.astype(int)][:, 1:])
        else:
            z = (x - x.mean()) / x.std()
            blocks.append(np.column_stack([z**k for k in range(1, degree + 1)]))
    return np.column_stack(blocks)


def _reference(data, x, y, cond, degree):
    """Each variable as it is against the other with its powers; twice the smaller p-value.

    What is conditioned on has more powers than what is tested.
    """
    options = [_one_sided(data, x, y, cond, degree, *d) for d in ((1, degree), (degree, 1))]
    best = min(options, key=lambda o: o[2])
    curved = degree > 1 and not (data.discrete[x] and data.discrete[y])
    return *best[:2], min(1.0, 2 * best[2]) if curved else best[2]


def _one_sided(data, x, y, cond, degree, degree_x, degree_y):
    """Regress both on the conditioning set, and compare the residuals."""
    n = data.n_rows
    s = np.column_stack([np.ones(n), _columns(data, cond, 1 if degree == 1 else 2 * degree + 1)])
    residuals = []
    for v, d in ((x, degree_x), (y, degree_y)):
        block = _columns(data, [v], d)
        residuals.append(block - s @ np.linalg.lstsq(s, block, rcond=None)[0])
    both = np.column_stack(residuals)
    logs = [np.linalg.slogdet(m.T @ m)[1] for m in (both, *residuals)]
    dx, dy = residuals[0].shape[1], residuals[1].shape[1]
    stat = -(n - s.shape[1] - (dx + dy + 1) / 2) * (logs[0] - logs[1] - logs[2])
    return stat, dx * dy, chi2.sf(stat, dx * dy)


@pytest.mark.parametrize("degree", [1, 3])
def test_statistic_follows_the_definition(degree):
    data = random_mixed(6, 300, seed=1)
    test = MixedTest(data, degree=degree)
    for x, y, cond in ((0, 1, ()), (4, 2, (5,)), (1, 5, (0, 2, 3)), (3, 4, (0, 1, 2, 5))):
        stat, dof, p = _reference(data, x, y, cond, degree)
        result = test.test(x, y, cond)
        assert result.statistic == pytest.approx(stat, rel=1e-6)
        assert result.dof == dof
        assert result.pvalue == pytest.approx(p, rel=1e-6, abs=1e-12)
        assert test.pvalue(y, x, cond) == pytest.approx(result.pvalue, rel=1e-9)


def test_independent_variables_are_rarely_joined():
    rng = np.random.default_rng(0)
    p = []
    for _ in range(400):
        c = rng.integers(3, size=150)
        frame = pd.DataFrame({"x": rng.normal(size=150) + c, "y": rng.random(150) < 0.2 + 0.2 * c})
        frame["c"] = c.astype(str)
        p.append(MixedTest(frame).pvalue(0, 1, [2]))
    # Doubling the smaller of two related p-values errs on the safe side.
    assert 0.01 < np.mean(np.array(p) < 0.05) < 0.07


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_the_compiled_level_does_what_one_test_at_a_time_does(n_jobs):
    data = random_mixed(9, 250, seed=3)
    fast = MixedTest(data, n_jobs=n_jobs)

    class Slow(CITest):
        n_vars, names = fast.n_vars, fast.names

        def test(self, x, y, cond=()):
            return fast.test(x, y, cond)

    a, b = pc(fast, 0.05), pc(Slow(), 0.05)
    assert np.array_equal(a.cpdag.adjacency(), b.cpdag.adjacency())
    assert (a.sepsets, a.n_tests) == (b.sepsets, b.n_tests)


def test_what_determines_a_variable_leaves_nothing_to_test():
    data = random_mixed(3, 200, seed=2)
    frame = pd.DataFrame({"u": data.values[:, 0], "v": data.values[:, 1]})
    frame["copy"], frame["constant"] = frame["u"], 1.0
    test = MixedTest(frame)
    assert test.pvalue(0, 1, [2]) == 1.0
    assert test.pvalue(0, 3) == 1.0
    assert test.pvalue(0, 2) < 1e-10


def test_amounts_alone_agree_with_fisher():
    x = np.random.default_rng(0).normal(size=(400, 3))
    x[:, 1] += 0.15 * x[:, 0]
    pair = FisherZ(x).pvalue(0, 1, [2]), MixedTest(x, degree=1).pvalue(0, 1, [2])
    assert pair[0] == pytest.approx(pair[1], rel=0.1)


def test_pc_finds_the_network_from_a_table():
    data, dag = mixed_network(4000, seed=0)
    frame = data.to_pandas()
    assert frame["a"].iloc[0] in {"p", "q", "r"}
    model = PC(alpha=0.01, test="mixed").fit(frame)
    assert np.array_equal(model.cpdag_.adjacency(), dag_to_cpdag(dag).adjacency())
    assert model.sepsets_[("a", "z")] == ("x",)


def test_cdnod_reads_the_labels_of_the_context_as_categories():
    rng = np.random.default_rng(0)
    site = np.repeat(["one", "two", "three"], 600)
    shift = np.repeat([0.0, 2.0, 0.0], 600)  # not in the order of any numbering
    x = shift + rng.normal(size=1800)
    kind = np.where(x + rng.logistic(size=1800) > 0.5, "high", "low")
    model = CDNOD(test="mixed").fit(pd.DataFrame({"x": x, "kind": kind}), site)
    assert model.changing_ == ["x"]
    assert model.cpdag_.directed_edges() == [(0, 1)]


def test_make_ci_test_and_degree():
    frame = pd.DataFrame({"u": np.arange(20.0), "v": ["a", "b"] * 10})
    assert isinstance(make_ci_test("mixed", frame, degree=2), MixedTest)
    with pytest.raises(ValueError, match="degree"):
        MixedTest(frame, degree=0)
    with pytest.raises(ValueError, match="degree"):
        PC(test="mixed", degree=0).fit(frame)
