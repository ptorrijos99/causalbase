"""Conditional independence tests: Fisher's z, Pearson's chi-square, the G-test and d-separation."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numba
import numpy as np

from causalbase._parallel import n_threads, numba_threads
from causalbase.constraint import _kernels as kernels
from causalbase.data import ContinuousDataset, as_continuous, as_discrete

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt
    import pandas as pd

    from causalbase.data.dataset import DiscreteLike
    from causalbase.graph import DAG

__all__ = [
    "CI_TESTS",
    "CITest",
    "CITestResult",
    "ChiSquare",
    "DSeparation",
    "FisherZ",
    "GSquare",
    "TestName",
    "make_ci_test",
]

TestName = Literal["fisherz", "chisq", "gsq"]
"""The tests :func:`make_ci_test` builds by name."""

CI_TESTS: tuple[TestName, ...] = ("fisherz", "chisq", "gsq")
"""The names :func:`make_ci_test` accepts: Fisher's z (continuous), chi-square and G (discrete)."""


@dataclass(frozen=True)
class CITestResult:
    """The outcome of one conditional independence test.

    Attributes
    ----------
    statistic : float
        The test statistic: Fisher's z for :class:`FisherZ`, Pearson's
        chi-square or the G statistic for the discrete tests.
    pvalue : float
        The p-value under the null hypothesis of conditional independence.
    dof : int or None
        Degrees of freedom of the chi-square reference distribution; None
        for Fisher's z, whose reference is the standard normal.
    """

    statistic: float
    pvalue: float
    dof: int | None = None


Level = tuple[
    "npt.NDArray[np.bool_]",
    "npt.NDArray[np.int64]",
    "npt.NDArray[np.bool_]",
    "npt.NDArray[np.int64]",
]
"""What a level of the skeleton search learns of each pair: found, first set, used, tests run."""

_CHUNK = 4
"""Pairs a thread takes at a time: few, since the cost of a pair varies widely."""


def _cond_array(cond: Iterable[int]) -> npt.NDArray[np.int64]:
    return np.asarray(sorted(int(v) for v in cond), dtype=np.int64)


def _level_outputs(n_pairs: int, depth: int, width: int) -> Level:
    return (
        np.zeros(n_pairs, dtype=bool),
        np.full((n_pairs, depth), -1, dtype=np.int64),
        np.zeros((n_pairs, width if depth else 0), dtype=bool),
        np.zeros(n_pairs, dtype=np.int64),
    )


def _run_level(name: Literal["fisher", "discrete"], threads: int, *args: Any) -> None:
    """Run a level kernel on `threads` threads, handing out pairs a few at a time."""
    if threads == 1:
        getattr(kernels, f"{name}_level")(*args)
        return
    kernel = getattr(kernels, f"{name}_level_parallel")
    with numba_threads(threads):
        previous = numba.set_parallel_chunksize(_CHUNK)
        try:
            kernel(*args)
        finally:
            numba.set_parallel_chunksize(previous)


class CITest:
    """A test of ``x _||_ y | cond`` over the variables of one dataset, by column index.

    Subclasses implement :meth:`test`. The skeleton search of
    :func:`~causalbase.constraint.pc` calls :meth:`_separate_level`, which by
    default runs :meth:`test` on each pair and conditioning set in turn; the
    built-in tests replace it with a compiled loop over threads.

    Attributes
    ----------
    n_vars : int
        Number of variables.
    names : tuple of str
        Their names.

    Examples
    --------
    A test of one's own sets `n_vars` and `names` and implements :meth:`test`.
    This one is Spearman's partial correlation, Fisher's z on the ranks, which
    sees any monotone dependence:

    >>> import numpy as np
    >>> from scipy.stats import rankdata
    >>> from causalbase.constraint import CITest, FisherZ, pc
    >>> class Spearman(CITest):
    ...     def __init__(self, data):
    ...         self._ranks = FisherZ(np.apply_along_axis(rankdata, 0, data))
    ...         self.n_vars, self.names = self._ranks.n_vars, self._ranks.names
    ...
    ...     def test(self, x, y, cond=()):
    ...         return self._ranks.test(x, y, cond)
    >>> data = np.random.default_rng(0).normal(size=(500, 3))
    >>> data[:, 2] += np.exp(2 * data[:, 0])
    >>> pc(Spearman(data)).cpdag.undirected_edges()
    [(0, 2)]
    """

    n_vars: int
    names: tuple[str, ...]

    def test(self, x: int, y: int, cond: Iterable[int] = ()) -> CITestResult:
        """Test whether `x` and `y` are independent given the variables in `cond`."""
        raise NotImplementedError

    def pvalue(self, x: int, y: int, cond: Iterable[int] = ()) -> float:
        """Return the p-value of :meth:`test`."""
        return self.test(x, y, cond).pvalue

    def __call__(self, x: int, y: int, cond: Iterable[int] = ()) -> float:
        """Return the p-value of :meth:`test`, so a test reads like causal-learn's."""
        return self.pvalue(x, y, cond)

    def _separate_level(
        self,
        adj: npt.NDArray[np.bool_],
        nbr: npt.NDArray[np.int64],
        deg: npt.NDArray[np.int64],
        xs: npt.NDArray[np.int64],
        ys: npt.NDArray[np.int64],
        depth: int,
        alpha: float,
    ) -> Level:
        """Test each pair ``(xs[t], ys[t])`` given subsets of the other neighbours of ``xs[t]``.

        `adj` is the adjacency at the start of the level, and the neighbours of
        ``x`` are ``nbr[x, :deg[x]]``, in increasing order. The subsets, of
        size `depth`, are
        visited in lexicographic order; from the upper end of a pair, those
        made only of neighbours of the lower end may be skipped, since the
        lower end tests them. Returns, for each pair, whether some subset gave
        a p-value above `alpha`, the first such subset, which positions of the
        candidates belong to at least one, and the number of tests run.
        """
        width = int(deg.max(initial=0))
        found, first, used, n_tests = _level_outputs(len(xs), depth, width)
        for t, (x, y) in enumerate(zip(xs.tolist(), ys.tolist(), strict=True)):
            cand = [v for v in nbr[x, : deg[x]].tolist() if v != y]
            lo, hi = min(x, y), max(x, y)
            for subset in itertools.combinations(range(len(cand)), depth):
                cond = tuple(cand[i] for i in subset)
                if x > y and all(adj[y, v] for v in cond):
                    continue  # the lower end tests it
                n_tests[t] += 1
                if self.pvalue(lo, hi, cond) > alpha:
                    if not found[t]:
                        found[t] = True
                        first[t] = cond
                    used[t, list(subset)] = True
        return found, first, used, n_tests

    def _check(self, x: int, y: int, cond: Iterable[int]) -> npt.NDArray[np.int64]:
        c = _cond_array(cond)
        nodes = [int(x), int(y), *c.tolist()]
        if any(v < 0 or v >= self.n_vars for v in nodes):
            raise IndexError(f"variable indices must be in [0, {self.n_vars}), got {nodes}")
        if x == y or len(set(nodes)) != len(nodes):
            raise ValueError(
                f"x, y and cond must be distinct variables, got {x}, {y}, {c.tolist()}"
            )
        return c


class FisherZ(CITest):
    """Fisher's z test of zero partial correlation, for continuous data.

    The partial correlation ``r`` of `x` and `y` given `cond` comes from the
    correlation matrix of the data, and ``sqrt(n - |cond| - 3) * atanh(r)`` is
    compared with the standard normal, two-sided. Under a linear Gaussian
    model zero partial correlation is conditional independence.

    Parameters
    ----------
    data : ContinuousDataset, pandas.DataFrame or array-like
        Real-valued data of shape (n_rows, n_vars).
    n_jobs : int, default=1
        Threads of the skeleton search's compiled loop; -1 is every thread
        numba has. The results do not depend on it.

    Notes
    -----
    A conditioning variable that the others determine is dropped, from the
    partial correlation and from ``|cond|``, so collinear data do not break
    the test, and a constant column is uncorrelated with everything. When `x`
    or `y` is determined by `cond`, or the sample has no more than
    ``|cond| + 3`` rows, the test cannot reject independence and the p-value
    is 1.

    Examples
    --------
    >>> import numpy as np
    >>> from causalbase.constraint import FisherZ
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=1000)
    >>> x = np.column_stack([z + rng.normal(size=1000), z + rng.normal(size=1000), z])
    >>> test = FisherZ(x)
    >>> test.pvalue(0, 1) < 0.01, test.pvalue(0, 1, [2]) > 0.01
    (True, True)
    """

    def __init__(
        self, data: ContinuousDataset | pd.DataFrame | npt.ArrayLike, n_jobs: int = 1
    ) -> None:
        self.n_jobs = n_jobs
        self._threads = n_threads(n_jobs)
        dataset = as_continuous(data)
        values = np.asarray(dataset.values, dtype=float)
        self.n_rows = dataset.n_rows
        self.n_vars = dataset.n_vars
        self.names = tuple(dataset.names)
        centred = values - values.mean(axis=0) if self.n_rows else values
        scale = np.sqrt((centred**2).sum(axis=0))
        live = scale > 0
        corr = np.zeros((self.n_vars, self.n_vars))
        if self.n_rows:
            unit = centred[:, live] / scale[live]
            corr[np.ix_(live, live)] = unit.T @ unit
        np.fill_diagonal(corr, 1.0)
        self.correlation = corr

    def test(self, x: int, y: int, cond: Iterable[int] = ()) -> CITestResult:
        """Test whether `x` and `y` have zero partial correlation given `cond`."""
        c = self._check(x, y, cond)
        z, p = kernels.fisher_statistic(self.correlation, self.n_rows, int(x), int(y), c)
        return CITestResult(float(z), float(p))

    def _separate_level(
        self,
        adj: npt.NDArray[np.bool_],
        nbr: npt.NDArray[np.int64],
        deg: npt.NDArray[np.int64],
        xs: npt.NDArray[np.int64],
        ys: npt.NDArray[np.int64],
        depth: int,
        alpha: float,
    ) -> Level:
        width = int(deg.max(initial=0))
        out = _level_outputs(len(xs), depth, width)
        _run_level(
            "fisher",
            self._threads,
            self.correlation,
            self.n_rows,
            adj,
            nbr,
            deg,
            xs,
            ys,
            depth,
            float(alpha),
            *out,
        )
        return out


class ChiSquare(CITest):
    """Pearson's chi-square test of conditional independence, for discrete data.

    The statistic is summed over the configurations of `cond` that occur in
    the data. Each contributes ``(r - 1)(c - 1)`` degrees of freedom, where
    ``r`` and ``c`` count the levels of `x` and `y` seen in it: an empty row
    or column of the table has no expected count to compare with, so it
    contributes no freedom. With no degrees of freedom left, as when a
    configuration pins one variable to a single level, the p-value is 1.

    Parameters
    ----------
    data : DiscreteDataset, pandas.DataFrame or array-like
        Of shape (n_rows, n_vars); every distinct value of a column is a level.
    n_jobs : int, default=1
        Threads of the skeleton search's compiled loop; -1 is every thread
        numba has. The results do not depend on it.

    Examples
    --------
    >>> from causalbase.constraint import ChiSquare
    >>> from causalbase.datasets import load_cancer
    >>> test = ChiSquare(load_cancer().data)
    >>> 0.0 <= test.pvalue(0, 1) <= 1.0
    True
    """

    g_square = False

    def __init__(self, data: DiscreteLike, n_jobs: int = 1) -> None:
        self.n_jobs = n_jobs
        self._threads = n_threads(n_jobs)
        dataset = as_discrete(data)
        self.n_rows = dataset.n_rows
        self.n_vars = dataset.n_vars
        self.names = tuple(dataset.names)
        # Column-major, since the kernels read one column at a time.
        self.codes = np.asfortranarray(dataset.values, dtype=np.int32)
        self.cardinalities = np.asarray(dataset.cardinalities, dtype=np.int64)

    def test(self, x: int, y: int, cond: Iterable[int] = ()) -> CITestResult:
        """Test whether `x` and `y` are independent given `cond`."""
        c = self._check(x, y, cond)
        stat, dof, p = kernels.discrete_statistic(
            self.codes, self.cardinalities, int(x), int(y), c, self.g_square
        )
        return CITestResult(float(stat), float(p), int(dof))

    def _separate_level(
        self,
        adj: npt.NDArray[np.bool_],
        nbr: npt.NDArray[np.int64],
        deg: npt.NDArray[np.int64],
        xs: npt.NDArray[np.int64],
        ys: npt.NDArray[np.int64],
        depth: int,
        alpha: float,
    ) -> Level:
        width = int(deg.max(initial=0))
        out = _level_outputs(len(xs), depth, width)
        _run_level(
            "discrete",
            self._threads,
            self.codes,
            self.cardinalities,
            self.g_square,
            adj,
            nbr,
            deg,
            xs,
            ys,
            depth,
            float(alpha),
            *out,
        )
        return out


class GSquare(ChiSquare):
    """The G-test (likelihood-ratio test) of conditional independence, for discrete data.

    The statistic is ``2 sum O log(O / E)``, twice the conditional mutual
    information times the number of rows; strata and degrees of freedom are
    those of :class:`ChiSquare`.

    Parameters
    ----------
    data : DiscreteDataset, pandas.DataFrame or array-like
        Of shape (n_rows, n_vars); every distinct value of a column is a level.
    n_jobs : int, default=1
        Threads of the skeleton search's compiled loop; -1 is every thread
        numba has. The results do not depend on it.

    Examples
    --------
    >>> from causalbase.constraint import GSquare
    >>> from causalbase.datasets import load_asia
    >>> data = load_asia().data
    >>> test = GSquare(data)
    >>> smoke, lung, either = (data.names.index(v) for v in ("smoke", "lung", "either"))
    >>> test.pvalue(smoke, lung) < 0.01, test.pvalue(smoke, either, [lung]) > 0.05
    (True, True)
    """

    g_square = True


class DSeparation(CITest):
    """The oracle test of a known DAG: p-value 1 if d-separated, else 0.

    With it, :func:`~causalbase.constraint.pc` returns the CPDAG of the DAG,
    which checks a constraint-based search apart from the noise of a sample.

    Parameters
    ----------
    dag : DAG
        The graph whose d-separations are reported.
    names : sequence of str, optional
        Names of its nodes; ``x0, x1, ...`` by default.

    Examples
    --------
    >>> from causalbase.constraint import DSeparation
    >>> from causalbase.graph import DAG
    >>> test = DSeparation(DAG.from_edges(3, [(0, 1), (1, 2)]))
    >>> test.pvalue(0, 2), test.pvalue(0, 2, [1])
    (0.0, 1.0)
    """

    def __init__(self, dag: DAG, names: Iterable[str] | None = None) -> None:
        self.dag = dag
        self.n_vars = dag.num_nodes
        self.names = (
            tuple(names) if names is not None else tuple(f"x{i}" for i in range(self.n_vars))
        )

    def d_separated(self, x: int, y: int, cond: Iterable[int] = ()) -> bool:
        """Return whether `x` and `y` are d-separated by `cond` in the DAG.

        By the moral graph of the ancestors of ``{x, y} | cond`` (Lauritzen et
        al., 1990): d-separated exactly when removing `cond` from it
        disconnects `x` from `y`.
        """
        c = set(self._check(x, y, cond).tolist())
        keep = {int(x), int(y), *c}
        stack = list(keep)
        while stack:
            for parent in self.dag.parents(stack.pop()):
                if parent not in keep:
                    keep.add(parent)
                    stack.append(parent)
        neighbours: dict[int, set[int]] = {v: set() for v in keep}
        for v in keep:
            parents = sorted(self.dag.parents(v))
            for p in parents:
                neighbours[v].add(p)
                neighbours[p].add(v)
            for p, q in itertools.combinations(parents, 2):
                neighbours[p].add(q)
                neighbours[q].add(p)
        seen = {int(x)}
        stack = [int(x)]
        while stack:
            for w in neighbours[stack.pop()]:
                if w == y:
                    return False
                if w not in seen and w not in c:
                    seen.add(w)
                    stack.append(w)
        return True

    def test(self, x: int, y: int, cond: Iterable[int] = ()) -> CITestResult:
        """Return p-value 1 when `x` and `y` are d-separated by `cond`, and 0 otherwise."""
        p = 1.0 if self.d_separated(x, y, cond) else 0.0
        return CITestResult(p, p)


def make_ci_test(
    name: TestName, data: DiscreteLike | ContinuousDataset | npt.ArrayLike, n_jobs: int = 1
) -> CITest:
    """Build the test `name` on `data`.

    Parameters
    ----------
    name : {"fisherz", "chisq", "gsq"}
        :class:`FisherZ` (continuous data), :class:`ChiSquare` or
        :class:`GSquare` (discrete data).
    data : DiscreteDataset, ContinuousDataset, pandas.DataFrame or array-like
        Of shape (n_rows, n_vars).
    n_jobs : int, default=1
        Threads of the skeleton search; -1 is every thread numba has.

    Returns
    -------
    CITest

    Raises
    ------
    ValueError
        If `name` is not one of :data:`CI_TESTS`, or `n_jobs` is neither a
        positive integer nor -1.
    """
    if name == "fisherz":
        return FisherZ(data, n_jobs)  # type: ignore[arg-type]
    if name == "chisq":
        return ChiSquare(data, n_jobs)  # type: ignore[arg-type]
    if name == "gsq":
        return GSquare(data, n_jobs)  # type: ignore[arg-type]
    raise ValueError(f"test must be one of {CI_TESTS}, got {name!r}")
