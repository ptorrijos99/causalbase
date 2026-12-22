"""The constraint-based estimators: PC, FCI and CD-NOD."""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase._base import Estimator, is_frame, named_adjacency
from causalbase._validation import check_n_jobs
from causalbase.constraint.citest import CI_TESTS, make_ci_test
from causalbase.constraint.fci import FCIResult, fci
from causalbase.constraint.pc import _check_args, cdnod, pc
from causalbase.data import ContinuousDataset, DiscreteDataset, MixedDataset, as_mixed
from causalbase.data._blocks import check_degree
from causalbase.data._incomplete import Incomplete, check_missing, read
from causalbase.graph import PAG, PDAG
from causalbase.knowledge import constraints_of

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt
    import pandas as pd
    from typing_extensions import Self

    from causalbase.constraint.citest import TestName
    from causalbase.constraint.pc import PCResult
    from causalbase.data._incomplete import Kind, Missing
    from causalbase.data.dataset import DiscreteLike
    from causalbase.graph import DAG
    from causalbase.knowledge import Knowledge

__all__ = ["CDNOD", "FCI", "PC"]


def _check(
    alpha: object,
    test: object,
    max_cond_size: object,
    n_jobs: object,
    degree: object,
    missing: object,
) -> None:
    if test not in CI_TESTS:
        raise ValueError(f"test must be one of {CI_TESTS}, got {test!r}")
    _check_args(alpha, max_cond_size)
    check_n_jobs(n_jobs)
    check_degree(degree)
    check_missing(missing)


def _encode(
    test: TestName,
    X: DiscreteLike | ContinuousDataset | MixedDataset | npt.ArrayLike,
    missing: Missing,
) -> DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete:
    kinds: dict[TestName, Kind] = {"mixed": "mixed", "fisherz": "numbers"}
    data: DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete
    data = read(X, kinds.get(test, "categories"), missing)
    if data.n_rows == 0:
        raise ValueError("X has no rows")
    return data


def _named_sepsets(
    result: PCResult | FCIResult, names: Sequence[str]
) -> dict[tuple[str, str], tuple[str, ...]]:
    return {
        (names[i], names[j]): tuple(names[k] for k in s) for (i, j), s in result.sepsets.items()
    }


class _ConstraintEstimator(Estimator):
    alpha: float
    test: TestName
    max_cond_size: int | None
    n_jobs: int
    degree: int
    missing: Missing
    knowledge: Knowledge | None

    cpdag_: PDAG
    feature_names_in_: npt.NDArray[np.object_]

    @property
    def adjacency_(self) -> pd.DataFrame:
        """pandas.DataFrame: The learned graph as a named adjacency matrix."""
        self._check_fitted("cpdag_")
        return named_adjacency(self.cpdag_, self.feature_names_in_)


class PC(_ConstraintEstimator):
    """Learn a causal structure with the PC algorithm.

    The search is :func:`~causalbase.constraint.pc` (Spirtes, Glymour and
    Scheines, 2000) in its order-independent form, PC-stable (Colombo and
    Maathuis, 2014): it removes the edges between variables that a
    conditional independence test finds independent given some set of their
    neighbours, by levels of growing set size, then orients the unshielded
    colliders and closes the graph under Meek's rules.

    Parameters
    ----------
    alpha : float, default=0.05
        Significance level of the tests; a pair is independent when the
        p-value exceeds it, so smaller values keep more edges.
    test : {"fisherz", "chisq", "gsq", "mixed"}, default="fisherz"
        The test: Fisher's z of the partial correlation, for continuous data;
        Pearson's chi-square or the G-test, for discrete data; or a likelihood
        ratio for data with both. See :class:`~causalbase.constraint.FisherZ`,
        :class:`~causalbase.constraint.ChiSquare`,
        :class:`~causalbase.constraint.GSquare` and
        :class:`~causalbase.constraint.MixedTest`.
    max_cond_size : int or None, default=None
        Largest conditioning set tested. ``None`` is no limit.
    n_jobs : int, default=1
        Threads that test the pairs of a level of the skeleton search; -1 is
        every thread numba has. The result does not depend on it.
    degree : int, default=3
        Highest power of the amounts for ``"mixed"``; 1 tests linear relations
        only.
    missing : {"error", "em"}, default="error"
        What to do with missing values (NaN or None): refuse them, or learn
        from the values that are there, taking the others to be missing at
        random. With ``"em"``, ``"fisherz"`` and ``"mixed"`` estimate the
        moments of the data by expectation maximisation, and the discrete
        tests leave out of each test the rows that lack one of its variables.
    knowledge : Knowledge, optional
        What is known of the graph beforehand, such as arcs, forbidden arcs or the
        order in time of the variables; see :class:`~causalbase.Knowledge`.

    Attributes
    ----------
    cpdag_ : PDAG
        The learned Markov equivalence class. With conflicting tests it may
        have no DAG in it.
    dag_ : DAG or None
        A DAG of `cpdag_`, or None if there is none.
    adjacency_ : pandas.DataFrame
        `cpdag_` with the variable names: ``A[i, j] = 1`` and ``A[j, i] = 0`` is
        ``i -> j``, and both set is an undirected edge.
    sepsets_ : dict of (str, str) to tuple of str
        For each pair of variables found independent, keyed by their names in
        column order, the first set that separated them.
    n_tests_ : int
        Conditional independence tests run.
    n_features_in_ : int
        Number of variables.
    feature_names_in_ : ndarray of str
        Variable names.

    Notes
    -----
    PC and :class:`~causalbase.search.GES` learn the same object, the Markov
    equivalence class, by different means: GES climbs a score, PC keeps the
    separations that tests find. PC needs no score and so takes any test,
    including one of one's own (:class:`~causalbase.constraint.CITest`), and
    its separating sets tell why each missing edge is missing.

    ``"fisherz"`` tests partial correlations, which describe dependence when
    the variables are linear with Gaussian noise; on other continuous data it
    still sees linear dependences. On categorical data ``"chisq"`` and
    ``"gsq"`` nearly always agree, the G-test being the likelihood ratio.
    `alpha` trades extra edges for missing ones: on tens of thousands of rows
    the tests find weak dependences, and 0.01 or lower keeps the graph sparse,
    while on a few hundred rows 0.05 already loses edges.

    The cost is the number of tests, which follows the number of subsets of
    each variable's neighbours rather than the number of variables: a variable
    that the tests leave adjacent to dozens of others can make one level run
    hundreds of millions of tests. `max_cond_size` bounds that, at the price
    of the separations that need larger sets, and `n_tests_` shows how many
    were run. The algorithm and its implementation are described in
    :doc:`/algorithms`.

    On a sample the tests may contradict each other: two colliders may claim
    one edge in opposite directions, or an orientation may close a directed
    cycle. The first collider keeps the edge, no orientation that closes a
    cycle is made, and `dag_` is None when no DAG is left in the class.

    Examples
    --------
    >>> from causalbase import PC
    >>> from causalbase.datasets import load_asia
    >>> model = PC(test="chisq").fit(load_asia().data)
    >>> model.cpdag_
    PDAG(num_nodes=8, directed=..., undirected=...)
    >>> model.n_tests_ > 0, model.sepsets_[("smoke", "asia")]
    (True, ())
    """

    def __init__(
        self,
        alpha: float = 0.05,
        test: TestName = "fisherz",
        max_cond_size: int | None = None,
        n_jobs: int = 1,
        degree: int = 3,
        missing: Missing = "error",
        knowledge: Knowledge | None = None,
    ) -> None:
        self.alpha = alpha
        self.test = test
        self.max_cond_size = max_cond_size
        self.n_jobs = n_jobs
        self.degree = degree
        self.missing = missing
        self.knowledge = knowledge

    def fit(
        self, X: DiscreteLike | ContinuousDataset | MixedDataset | npt.ArrayLike, y: None = None
    ) -> Self:
        """Learn the structure of `X`.

        Parameters
        ----------
        X : DiscreteDataset, ContinuousDataset, MixedDataset, pandas.DataFrame or array-like
            Of shape (n_rows, n_vars): real-valued for ``"fisherz"``; for the
            discrete tests every distinct value of a column is a level; and for
            ``"mixed"`` the columns of numbers are amounts and the others
            categories.
        y : None
            Ignored.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If `X` has no rows, or missing values with ``missing="error"``, a
            hyperparameter is out of range, or no graph agrees with `knowledge`.
        """
        _check(self.alpha, self.test, self.max_cond_size, self.n_jobs, self.degree, self.missing)
        data = _encode(self.test, X, self.missing)
        test = make_ci_test(self.test, data, self.n_jobs, self.degree)
        known = constraints_of(self.knowledge, data.n_vars, data.names)
        result = pc(test, self.alpha, self.max_cond_size, known)
        self.cpdag_ = result.cpdag
        self.dag_: DAG | None = result.dag
        self.sepsets_ = _named_sepsets(result, data.names)
        self.n_tests_ = result.n_tests
        self.n_features_in_ = data.n_vars
        self.feature_names_in_ = np.asarray(data.names, dtype=object)
        return self


class FCI(_ConstraintEstimator):
    """Learn a causal structure when some variables may not be in the data, with FCI.

    An unobserved common cause of two variables makes them dependent whatever is
    held fixed, and the estimators that take every common cause to be in the
    data draw an arc between them. FCI (Spirtes, Meek and Richardson, 1995;
    Zhang, 2008) learns a :class:`~causalbase.graph.PAG` instead, whose edges
    tell the cases apart: ``a --> b`` when `a` causes `b`, ``a <-> b`` when a
    latent variable causes both, and circles where the data do not settle it.
    See :func:`~causalbase.constraint.fci`.

    Parameters
    ----------
    alpha : float, default=0.05
        Significance level of the tests; a pair is independent when the
        p-value exceeds it, so smaller values keep more edges.
    test : {"fisherz", "chisq", "gsq", "mixed"}, default="fisherz"
        The test: Fisher's z of the partial correlation, for continuous data;
        Pearson's chi-square or the G-test, for discrete data; or a likelihood
        ratio for data with both. See :class:`~causalbase.constraint.FisherZ`,
        :class:`~causalbase.constraint.ChiSquare`,
        :class:`~causalbase.constraint.GSquare` and
        :class:`~causalbase.constraint.MixedTest`.
    max_cond_size : int or None, default=None
        Largest conditioning set tested. ``None`` is no limit.
    max_dsep_size : int or None, default=3
        Largest conditioning set of the second search, over the sets that go
        beyond the neighbours. ``None`` is no limit, and its tests can then be
        billions with some tens of variables.
    n_jobs : int, default=1
        Threads that test the pairs of a level of the skeleton search; -1 is
        every thread numba has. The result does not depend on it.
    degree : int, default=3
        Highest power of the amounts for ``"mixed"``; 1 tests linear relations
        only.
    missing : {"error", "em"}, default="error"
        What to do with missing values (NaN or None): refuse them, or learn
        from the values that are there, taking the others to be missing at
        random. With ``"em"``, ``"fisherz"`` and ``"mixed"`` estimate the
        moments of the data by expectation maximisation, and the discrete
        tests leave out of each test the rows that lack one of its variables.
    knowledge : Knowledge, optional
        The order in time of the variables, as the ``tiers``, ``roots`` and
        ``leaves`` of a :class:`~causalbase.Knowledge`. Required and forbidden
        edges are refused, since an edge of a PAG need not be an arc.

    Attributes
    ----------
    pag_ : PAG
        The learned graph. Its ``causes(i, j)`` says whether a variable causes
        another.
    adjacency_ : pandas.DataFrame
        The marks of `pag_` with the variable names: ``A[i, j]`` is the mark at
        ``j`` of the edge between ``i`` and ``j``, 1 a circle, 2 an arrowhead and
        3 a tail, and 0 without an edge.
    sepsets_ : dict of (str, str) to tuple of str
        For each pair of variables found independent, keyed by their names in
        column order, the first set that separated them.
    n_tests_ : int
        Conditional independence tests run.
    n_features_in_ : int
        Number of variables.
    feature_names_in_ : ndarray of str
        Variable names.

    Notes
    -----
    The price of asking for less is learning less: with every common cause in
    the data, FCI leaves circles where PC draws arcs. It also runs more tests,
    because two variables may only be separated by sets that have more than
    their neighbours; `max_dsep_size` bounds that second search.

    The data must not be selected by a consequence of the variables, as when
    only the patients admitted to a hospital are recorded.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from causalbase import FCI
    >>> rng = np.random.default_rng(0)
    >>> a, d, latent = rng.normal(size=(3, 5000))
    >>> data = pd.DataFrame({"a": a, "b": a + latent + rng.normal(size=5000)})
    >>> data["c"] = d + latent + rng.normal(size=5000)
    >>> data["d"] = d
    >>> model = FCI(alpha=0.01).fit(data)
    >>> model.pag_.edges()
    [(0, 'o->', 1), (1, '<->', 2), (3, 'o->', 2)]
    """

    pag_: PAG

    def __init__(
        self,
        alpha: float = 0.05,
        test: TestName = "fisherz",
        max_cond_size: int | None = None,
        max_dsep_size: int | None = 3,
        n_jobs: int = 1,
        degree: int = 3,
        missing: Missing = "error",
        knowledge: Knowledge | None = None,
    ) -> None:
        self.alpha = alpha
        self.test = test
        self.max_cond_size = max_cond_size
        self.max_dsep_size = max_dsep_size
        self.n_jobs = n_jobs
        self.degree = degree
        self.missing = missing
        self.knowledge = knowledge

    @property
    def adjacency_(self) -> pd.DataFrame:
        """pandas.DataFrame: The marks of the learned graph, with the variable names."""
        import pandas as pd

        self._check_fitted("feature_names_in_")
        names = self.feature_names_in_
        return pd.DataFrame(self.pag_.marks.astype(int), index=names, columns=names)

    def fit(
        self, X: DiscreteLike | ContinuousDataset | MixedDataset | npt.ArrayLike, y: None = None
    ) -> Self:
        """Learn the structure of `X`.

        Parameters
        ----------
        X : DiscreteDataset, ContinuousDataset, MixedDataset, pandas.DataFrame or array-like
            Of shape (n_rows, n_vars): real-valued for ``"fisherz"``; for the
            discrete tests every distinct value of a column is a level; and for
            ``"mixed"`` the columns of numbers are amounts and the others
            categories.
        y : None
            Ignored.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If `X` has no rows, or missing values with ``missing="error"``, a
            hyperparameter is out of range, or `knowledge` has something else than an
            order.
        """
        _check(self.alpha, self.test, self.max_cond_size, self.n_jobs, self.degree, self.missing)
        data = _encode(self.test, X, self.missing)
        test = make_ci_test(self.test, data, self.n_jobs, self.degree)
        result = fci(test, self.alpha, self.max_cond_size, self.knowledge, self.max_dsep_size)
        self.pag_ = result.pag
        self.sepsets_ = _named_sepsets(result, data.names)
        self.n_tests_ = result.n_tests
        self.n_features_in_ = data.n_vars
        self.feature_names_in_ = np.asarray(data.names, dtype=object)
        return self


class CDNOD(_ConstraintEstimator):
    """Learn a causal structure from nonstationary or heterogeneous data with CD-NOD.

    CD-NOD (Huang et al., JMLR 2020) adds to the variables a context
    variable C, such as the domain, site, hospital or time index, which stands
    for the unobserved factors that change between contexts, and runs PC over
    both. A variable left adjacent to C has a causal mechanism that changes
    with it. Edges at C are oriented out of it, since nothing causes the
    context, and the changes orient more edges than PC alone could: for
    ``C -> x - y`` with C and y apart, ``x -> y`` if ``x`` separates them and
    ``C -> x <- y`` otherwise. See :func:`~causalbase.constraint.cdnod`.

    Parameters
    ----------
    alpha : float, default=0.05
        Significance level of the tests.
    test : {"fisherz", "chisq", "gsq", "mixed"}, default="fisherz"
        The test, which also runs on C: with ``"fisherz"`` C is read as a
        number, so the test sees changes that are linear in it (any change,
        with two contexts); with the discrete tests each value of C is a level;
        with ``"mixed"`` it is a category if it is text, and an amount if it is
        a number.
    max_cond_size : int or None, default=None
        Largest conditioning set tested. ``None`` is no limit.
    n_jobs : int, default=1
        Threads that test the pairs of a level of the skeleton search; -1 is
        every thread numba has. The result does not depend on it.
    degree : int, default=3
        Highest power of the amounts for ``"mixed"``; 1 tests linear relations
        only.
    missing : {"error", "em"}, default="error"
        What to do with missing values (NaN or None): refuse them, or learn
        from the values that are there, taking the others to be missing at
        random. With ``"em"``, ``"fisherz"`` and ``"mixed"`` estimate the
        moments of the data by expectation maximisation, and the discrete
        tests leave out of each test the rows that lack one of its variables.
    knowledge : Knowledge, optional
        What is known of the graph beforehand, such as arcs, forbidden arcs or the
        order in time of the variables; see :class:`~causalbase.Knowledge`.

    Attributes
    ----------
    cpdag_ : PDAG
        The learned graph over the variables of `X`, C left out.
    augmented_cpdag_ : PDAG
        The graph over the variables and C, which is its last node.
    changing_ : list of str
        The variables whose mechanisms change with C, in the order of `X`.
    context_name_ : str
        The name C goes by in `augmented_cpdag_` and `sepsets_`.
    adjacency_ : pandas.DataFrame
        `cpdag_` with the variable names: ``A[i, j] = 1`` and ``A[j, i] = 0`` is
        ``i -> j``, and both set is an undirected edge.
    sepsets_ : dict of (str, str) to tuple of str
        For each pair found independent, C included, keyed by their names in
        column order (C last), the first set that separated them.
    n_tests_ : int
        Conditional independence tests run.
    n_features_in_ : int
        Number of variables, C left out.
    feature_names_in_ : ndarray of str
        Variable names, C left out.

    Notes
    -----
    C is any variable that tells the contexts apart: the domain or site of
    each row, or the time for data that drift. With ``"fisherz"`` it is read
    as a number, so the test sees the changes that are linear in it: any
    change between two domains, but with several the changes must follow
    their numbering, as they do along a time index and need not across site
    labels; for those, the discrete tests read each value of C as a level, and
    ``"mixed"`` does if C is given as text.

    A variable in `changing_` is one whose own mechanism, how it depends on
    its parents, changes with C; one that only inherits a change from a parent
    is separated from C by that parent and is not listed. Pooling the contexts
    and running PC without C would instead join two changing variables by an
    edge, since C makes them dependent given everything else.

    The edges between two changing variables are oriented by colliders and
    Meek's rules only: the third step of the paper, which compares the changes
    of two mechanisms through kernel embeddings, is not implemented (nor is it
    in causal-learn).

    Examples
    --------
    >>> import numpy as np
    >>> from causalbase import CDNOD
    >>> rng = np.random.default_rng(0)
    >>> c = np.repeat([0, 1], 1000)
    >>> x0 = rng.normal(size=2000) + 2.0 * c  # its mechanism changes between the domains
    >>> x1 = 0.8 * x0 + rng.normal(size=2000)
    >>> model = CDNOD().fit(np.column_stack([x0, x1]), c)
    >>> model.changing_, model.cpdag_.directed_edges()
    (['x0'], [(0, 1)])
    """

    def __init__(
        self,
        alpha: float = 0.05,
        test: TestName = "fisherz",
        max_cond_size: int | None = None,
        n_jobs: int = 1,
        degree: int = 3,
        missing: Missing = "error",
        knowledge: Knowledge | None = None,
    ) -> None:
        self.alpha = alpha
        self.test = test
        self.max_cond_size = max_cond_size
        self.n_jobs = n_jobs
        self.degree = degree
        self.missing = missing
        self.knowledge = knowledge

    def fit(
        self,
        X: DiscreteLike | ContinuousDataset | MixedDataset | npt.ArrayLike,
        c: npt.ArrayLike | str | int,
        y: None = None,
    ) -> Self:
        """Learn the structure of `X`, whose mechanisms may change with `c`.

        Parameters
        ----------
        X : DiscreteDataset, ContinuousDataset, MixedDataset, pandas.DataFrame or array-like
            Of shape (n_rows, n_vars): real-valued for ``"fisherz"``; for the
            discrete tests every distinct value of a column is a level; and for
            ``"mixed"`` the columns of numbers are amounts and the others
            categories.
        c : array-like of shape (n_rows,), str or int
            The context of each row (domain, site or time index), or the name
            or position of the column of `X` that holds it, which is then
            taken out of the variables.
        y : None
            Ignored.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If `X` has no rows, or missing values with ``missing="error"``, `c`
            has some or does not have one value per row, it names no column, a
            hyperparameter is out of range, or no graph agrees with `knowledge`.
        """
        _check(self.alpha, self.test, self.max_cond_size, self.n_jobs, self.degree, self.missing)
        X, context, name = _split_context(X, c)
        if any(value is None or value != value for value in context.tolist()):
            raise ValueError("c has missing values")
        data = _encode(self.test, X, self.missing)
        if len(context) != data.n_rows:
            raise ValueError(f"c has {len(context)} values, expected one per row ({data.n_rows})")
        if name is None:
            name = "C"
            while name in data.names:
                name += "_"
        augmented = _augment(data, context, name)
        test = make_ci_test(self.test, augmented, self.n_jobs, self.degree)
        result = cdnod(test, -1, self.alpha, self.max_cond_size, self.knowledge)

        n = data.n_vars
        cpdag = PDAG(n)
        for u, v in result.cpdag.directed_edges():
            if u < n and v < n:
                cpdag.add_directed(u, v)
        for u, v in result.cpdag.undirected_edges():
            if u < n and v < n:
                cpdag.add_undirected(u, v)
        self.cpdag_ = cpdag
        self.augmented_cpdag_ = result.cpdag
        self.changing_ = [data.names[v] for v in result.changing]
        self.context_name_ = name
        self.sepsets_ = _named_sepsets(result, augmented.names)
        self.n_tests_ = result.n_tests
        self.n_features_in_ = n
        self.feature_names_in_ = np.asarray(data.names, dtype=object)
        return self


def _split_context(
    X: Any, c: npt.ArrayLike | str | int
) -> tuple[Any, npt.NDArray[Any], str | None]:
    """Return `X` without the context column if `c` names one, the context, and its name."""
    if isinstance(c, (str, Integral)) and not isinstance(c, bool):
        if is_frame(X):
            columns = [str(col) for col in X.columns]
            if isinstance(c, str):
                if c not in columns:
                    raise ValueError(f"c names no column of X: {c!r}")
                j = columns.index(c)
            else:
                j = int(c)
            if not -len(columns) <= j < len(columns):
                raise ValueError(f"c is not a column of X: {c!r}")
            j %= len(columns)
            return X.drop(columns=X.columns[j]), X.iloc[:, j].to_numpy(), columns[j]
        if isinstance(X, (ContinuousDataset, DiscreteDataset, MixedDataset)):
            frame = _frame(X) if isinstance(X, ContinuousDataset) else X.to_pandas()
            return _split_context(frame, c)
        if isinstance(c, str):
            raise ValueError(f"c names a column, but X has no column names: {c!r}")
        array = np.asarray(X)
        if array.ndim != 2 or not -array.shape[1] <= int(c) < array.shape[1]:
            raise ValueError(f"c is not a column of X: {c!r}")
        j = int(c) % array.shape[1]
        return np.delete(array, j, axis=1), array[:, j], f"x{j}"
    return X, np.asarray(c).ravel(), None


def _frame(data: ContinuousDataset) -> pd.DataFrame:
    import pandas as pd

    return pd.DataFrame(data.values, columns=list(data.names))


def _augment(
    data: DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete,
    context: npt.NDArray[Any],
    name: str,
) -> DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete:
    """Return `data` with `context` as its last column, named `name`."""
    if isinstance(data, Incomplete):
        filled: Any = _augment(data.filled, context, name)
        return Incomplete(filled, np.pad(data.missing, ((0, 0), (0, 1))))
    if isinstance(data, MixedDataset):
        import pandas as pd

        extra = as_mixed(pd.DataFrame({name: context}).infer_objects())
        return MixedDataset(
            np.column_stack([data.values, extra.values]),
            [*data.names, name],
            [*data.categories, *extra.categories],
        )
    if isinstance(data, ContinuousDataset):
        try:
            values = np.asarray(context, dtype=float)
        except (TypeError, ValueError):
            # Labels: their codes in sorted order.
            values = np.unique(context.astype(str), return_inverse=True)[1].astype(float)
        return ContinuousDataset(np.column_stack([data.values, values]), [*data.names, name])
    labels, codes = np.unique(np.asarray(context).astype(str), return_inverse=True)
    return DiscreteDataset(
        np.column_stack([data.values, codes]),
        [*data.cardinalities.tolist(), len(labels)],
        [*data.names, name],
        [*data.categories, tuple(labels.tolist())],
    )
