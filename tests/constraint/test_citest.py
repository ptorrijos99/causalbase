"""The conditional independence tests against their definitions, computed with SciPy."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import stats

from causalbase.constraint import ChiSquare, DSeparation, FisherZ, GSquare, make_ci_test
from causalbase.graph import DAG


def _partial_correlation(x: np.ndarray, i: int, j: int, cond: tuple[int, ...]) -> float:
    """By regression: the correlation of the residuals of i and j on cond."""
    design = np.column_stack([np.ones(len(x)), x[:, list(cond)]])
    ri = x[:, i] - design @ np.linalg.lstsq(design, x[:, i], rcond=None)[0]
    rj = x[:, j] - design @ np.linalg.lstsq(design, x[:, j], rcond=None)[0]
    return float(np.corrcoef(ri, rj)[0, 1])


def _gaussian_data(n: int, p: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mixing = rng.normal(size=(p, p)) * (rng.random((p, p)) < 0.4)
    return rng.normal(size=(n, p)) @ (np.eye(p) + np.triu(mixing, 1))


def test_fisher_z_is_the_normal_test_of_the_partial_correlation() -> None:
    for seed in range(5):
        x = _gaussian_data(300 + 100 * seed, 6, seed)
        test = FisherZ(x)
        for i, j in itertools.combinations(range(6), 2):
            others = [v for v in range(6) if v not in (i, j)]
            for size in range(4):
                for cond in itertools.combinations(others, size):
                    r = _partial_correlation(x, i, j, cond)
                    z = np.sqrt(len(x) - size - 3) * np.arctanh(r)
                    result = test.test(i, j, cond)
                    assert result.statistic == pytest.approx(z, rel=1e-8, abs=1e-8)
                    assert result.pvalue == pytest.approx(
                        2 * stats.norm.sf(abs(z)), rel=1e-7, abs=1e-12
                    )
                    assert test.pvalue(j, i, cond[::-1]) == pytest.approx(result.pvalue, abs=1e-12)


def test_fisher_z_survives_degenerate_data() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    x = np.column_stack(
        [z + rng.normal(size=500), z + rng.normal(size=500), z, 2 * z, np.ones(500)]
    )
    test = FisherZ(x)
    # A conditioning variable the others determine adds nothing.
    assert test.pvalue(0, 1, [2, 3]) == pytest.approx(test.pvalue(0, 1, [2]), abs=1e-9)
    # A variable the conditioning set determines, or a constant one, is independent of anything.
    assert test.pvalue(2, 0, [3]) == 1.0
    assert test.pvalue(4, 0) == 1.0
    # Too few rows to say anything.
    assert FisherZ(x[:4]).pvalue(0, 1, [2, 3]) == 1.0


def _stratified(x: np.ndarray, i: int, j: int, cond: tuple[int, ...], g: bool) -> tuple:
    """Pearson's or the G statistic, summed over the strata of cond, by SciPy."""
    keys = [tuple(row) for row in x[:, list(cond)]] if cond else [()] * len(x)
    stat, dof = 0.0, 0
    for key in set(keys):
        rows = np.array([k == key for k in keys])
        table = np.zeros((x[:, i].max() + 1, x[:, j].max() + 1))
        np.add.at(table, (x[rows, i], x[rows, j]), 1)
        table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
        if min(table.shape) < 2:
            continue
        s, _, d, _ = stats.chi2_contingency(
            table, correction=False, lambda_="log-likelihood" if g else None
        )
        stat, dof = stat + s, dof + d
    return stat, dof, (1.0 if dof == 0 else stats.chi2.sf(stat, dof))


def test_chi_square_and_g_test_sum_scipy_over_the_strata() -> None:
    for seed in range(4):
        rng = np.random.default_rng(seed)
        n, p = 400, 5
        x = rng.integers(0, 3, size=(n, p))
        x[:, 1] = (x[:, 0] + rng.integers(0, 2, size=n)) % 3  # dependent on x0
        x[:, 3] = rng.integers(0, 4, size=n) * (x[:, 2] > 0)  # some strata leave levels empty
        for cls, g in ((ChiSquare, False), (GSquare, True)):
            test = cls(x)
            for i, j in itertools.combinations(range(p), 2):
                others = [v for v in range(p) if v not in (i, j)]
                for size in range(3):
                    for cond in itertools.combinations(others, size):
                        stat, dof, pvalue = _stratified(x, i, j, cond, g)
                        result = test.test(i, j, cond)
                        assert result.dof == dof
                        assert result.statistic == pytest.approx(stat, rel=1e-9, abs=1e-9)
                        assert result.pvalue == pytest.approx(pvalue, rel=1e-8, abs=1e-14)


def test_the_chi_square_tail_is_accurate_far_from_the_mean() -> None:
    rng = np.random.default_rng(1)
    for levels in (2, 5, 30):
        x = rng.integers(0, levels, size=(20000, 2))
        x[:500, 1] = x[:500, 0]  # weak dependence, for p-values between 0 and 1
        for cls in (ChiSquare, GSquare):
            result = cls(x).test(0, 1)
            assert result.dof == (levels - 1) ** 2
            assert result.pvalue == pytest.approx(
                stats.chi2.sf(result.statistic, result.dof), rel=1e-9, abs=1e-300
            )


def test_strata_that_pin_a_variable_leave_no_freedom() -> None:
    # Given x2, x0 takes a single value, so no stratum can show dependence.
    x = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 1], [1, 1, 1]] * 25)
    for cls in (ChiSquare, GSquare):
        result = cls(x).test(0, 1, [2])
        assert result.dof == 0
        assert result.pvalue == 1.0


def test_many_strata_count_the_same_as_few() -> None:
    """Conditioning sets with more configurations than rows are counted by sorting."""
    rng = np.random.default_rng(2)
    x = rng.integers(0, 6, size=(300, 7))
    x[:, 1] = x[:, 0]
    for cls, g in ((ChiSquare, False), (GSquare, True)):
        result = cls(x).test(0, 1, [2, 3, 4, 5, 6])
        stat, dof, pvalue = _stratified(x, 0, 1, (2, 3, 4, 5, 6), g)
        assert result.dof == dof
        assert result.statistic == pytest.approx(stat, rel=1e-9)


def test_d_separation_reads_the_graph() -> None:
    # 0 -> 2 <- 1, 2 -> 3
    test = DSeparation(DAG.from_edges(4, [(0, 2), (1, 2), (2, 3)]))
    assert test.pvalue(0, 1) == 1.0
    assert test.pvalue(0, 1, [2]) == 0.0
    assert test.pvalue(0, 1, [3]) == 0.0  # a descendant of the collider opens it too
    assert test.pvalue(0, 3) == 0.0
    assert test.pvalue(0, 3, [2]) == 1.0


def test_bad_queries_are_refused() -> None:
    test = FisherZ(_gaussian_data(50, 3, 0))
    with pytest.raises(ValueError, match="distinct"):
        test.pvalue(0, 0)
    with pytest.raises(ValueError, match="distinct"):
        test.pvalue(0, 1, [1])
    with pytest.raises(IndexError):
        test.pvalue(0, 3)
    with pytest.raises(ValueError, match="test must be one of"):
        make_ci_test("kci", np.zeros((3, 3)))  # type: ignore[arg-type]
    assert isinstance(make_ci_test("gsq", np.zeros((3, 3), dtype=int)), GSquare)
