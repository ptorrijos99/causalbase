"""How much of a learned structure the data support: resample, learn again, count.

:class:`Bootstrap` fits any estimator to many resamples of the rows and counts
how often each edge comes back, and in which direction (Friedman, Goldszmidt and
Wyner, UAI 1999; Meinshausen and Buhlmann, JRSS B 2010).
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase._base import Estimator, is_frame, named_adjacency
from causalbase._parallel import n_threads
from causalbase._validation import check_count, check_n_jobs, check_positive, resolve_seed
from causalbase.data import ContinuousDataset, DiscreteDataset, MixedDataset
from causalbase.data._incomplete import Incomplete
from causalbase.data._interventions import groups_of, read_interventions
from causalbase.graph import PDAG

if TYPE_CHECKING:
    import numpy.typing as npt
    import pandas as pd
    from typing_extensions import Self

    from causalbase.data.dataset import DiscreteLike

__all__ = ["Bootstrap"]


class Bootstrap(Estimator):
    """How often an estimator learns each edge when the rows are resampled.

    An edge that nearly every resample returns is one the data support; one
    that comes and goes depends on a few rows. The same holds for directions,
    counted apart, since the data may settle that two variables are adjacent
    and not which one causes the other.

    Parameters
    ----------
    estimator : estimator
        What learns each graph: any estimator of the package, or an object
        with ``get_params``, ``fit(X)`` and a named matrix ``adjacency_`` as
        theirs. It is copied, never fitted itself.
    n_resamples : int, default=100
        Resamples, and graphs learned.
    sample_size : float, default=1.0
        Rows of a resample, as a fraction of those of the data.
    replace : bool, default=True
        Draw the rows with replacement. The bootstrap repeats rows, and scores
        and tests take the repeats for new evidence, so it returns some edges
        that the whole data would not. ``replace=False`` with
        ``sample_size=0.5`` learns from halves of the data, which repeat
        nothing: fewer false edges, and more of the weak true ones missed.
    threshold : float, default=0.5
        Frequency from which an edge is in `graph_`.
    n_jobs : int, default=1
        Resamples learned at once, each on one thread if the estimator's own
        ``n_jobs`` is 1; -1 for as many as there are cores. The result does
        not depend on it.
    random_state : int or None, default=None
        Seeds the resamples; None draws a fresh seed.

    Attributes
    ----------
    edge_frequencies_ : pandas.DataFrame
        Fraction of the graphs in which two variables are adjacent, a
        symmetric matrix with their names.
    arrow_frequencies_ : pandas.DataFrame
        Fraction of the graphs with the arrow from the row to the column. An
        edge without direction counts for neither.
    edges_ : pandas.DataFrame
        The edges found at least once, most frequent first: ``from`` and
        ``to``, with ``frequency``, and ``forward`` and ``backward`` for the
        arrows. ``from`` is the end the arrows leave more often.
    graph_ : PDAG
        The edges at least as frequent as `threshold`, directed when more than
        half of the graphs with the edge agree on the direction. It summarises
        the graphs and need not be an equivalence class.
    adjacency_ : pandas.DataFrame
        `graph_` as a named matrix: ``A[i, j] = 1`` and ``A[j, i] = 0`` is
        ``i -> j``, and both set is an edge without direction.
    n_features_in_ : int
    feature_names_in_ : ndarray of str

    Examples
    --------
    >>> from causalbase import GES, Bootstrap
    >>> from causalbase.datasets import load_asia
    >>> model = Bootstrap(GES(), n_resamples=20, random_state=0).fit(
    ...     load_asia().data
    ... )
    >>> float(model.edge_frequencies_.loc["tub", "either"])
    1.0
    """

    def __init__(
        self,
        estimator: Any,
        n_resamples: int = 100,
        sample_size: float = 1.0,
        replace: bool = True,
        threshold: float = 0.5,
        n_jobs: int = 1,
        random_state: int | None = None,
    ) -> None:
        self.estimator = estimator
        self.n_resamples = n_resamples
        self.sample_size = sample_size
        self.replace = replace
        self.threshold = threshold
        self.n_jobs = n_jobs
        self.random_state = random_state

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the hyperparameters by name, with the estimator's as ``estimator__name``."""
        params = super().get_params()
        if deep:
            inner = self.estimator.get_params()
            params.update({f"estimator__{name}": value for name, value in inner.items()})
        return params

    def set_params(self, **params: Any) -> Self:
        """Set hyperparameters by name, the estimator's as ``estimator__name``."""
        own = {k: v for k, v in params.items() if not k.startswith("estimator__")}
        super().set_params(**own)
        inner = {k[len("estimator__") :]: v for k, v in params.items() if k not in own}
        if inner:
            self.estimator.set_params(**inner)
        return self

    def _check(self) -> None:
        check_count("n_resamples", self.n_resamples)
        if self.n_resamples < 1:
            raise ValueError(f"n_resamples must be at least 1, got {self.n_resamples!r}")
        check_positive("sample_size", self.sample_size)
        if not self.replace and self.sample_size > 1:
            raise ValueError(
                f"sample_size must be at most 1 without replacement, got {self.sample_size!r}"
            )
        _check_threshold(self.threshold)
        check_n_jobs(self.n_jobs)

    def fit(
        self,
        X: DiscreteLike | ContinuousDataset | MixedDataset | npt.ArrayLike,
        y: None = None,
        interventions: Any = None,
    ) -> Self:
        """Learn a graph from each resample of `X`, and count its edges.

        Parameters
        ----------
        X : DiscreteDataset, ContinuousDataset, MixedDataset, pandas.DataFrame or array-like
            What `estimator` takes, of shape (n_rows, n_vars).
        y : None
            Ignored.
        interventions : array-like, pandas.DataFrame or sequence, optional
            Which variables each row intervened on, for an `estimator` whose
            ``fit`` takes it, such as :class:`~causalbase.GIES`. Each resample
            has the rows of every experiment in the proportion of `X`.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If `X` has no rows, or a hyperparameter is out of range.
        TypeError
            If the estimator learns a PAG.
        """
        self._check()
        if "pag_" in getattr(type(self.estimator), "__annotations__", {}):
            name = type(self.estimator).__name__
            raise TypeError(f"Bootstrap counts arcs, and {name} learns a PAG, which has none")
        encode = getattr(self.estimator, "_encode", None)
        # Encoded once: a level that a resample lacks is still a level.
        data = X if encode is None else encode(X)
        if not isinstance(
            data, (DiscreteDataset, ContinuousDataset, MixedDataset, Incomplete)
        ) and not is_frame(data):
            data = np.asarray(data)
        kept: Any = data
        n_rows = int(kept.n_rows if hasattr(kept, "n_rows") else len(kept))
        if n_rows == 0:
            raise ValueError("X has no rows")
        size = max(1, round(self.sample_size * n_rows))
        rng = np.random.default_rng(resolve_seed(self.random_state))
        names = getattr(kept, "names", None)
        if names is None:
            names = kept.columns if is_frame(kept) else [f"x{i}" for i in range(kept.shape[1])]
        set_by = read_interventions(interventions, n_rows, [str(x) for x in names])
        experiments = [np.arange(n_rows)]
        if set_by is not None:
            _, which = groups_of(set_by)
            experiments = [np.flatnonzero(which == i) for i in range(int(which.max()) + 1)]
        draws = [
            np.sort(
                np.concatenate(
                    [
                        rng.choice(
                            rows,
                            size=max(1, round(size * len(rows) / n_rows)),
                            replace=self.replace,
                        )
                        for rows in experiments
                    ]
                )
            )
            for _ in range(self.n_resamples)
        ]

        def learn(rows: npt.NDArray[np.int64]) -> pd.DataFrame:
            model = copy.deepcopy(self.estimator)
            some = {} if set_by is None else {"interventions": set_by[rows]}
            model.fit(_take(data, rows), **some)
            found: pd.DataFrame = model.adjacency_
            return found

        jobs = min(n_threads(self.n_jobs), self.n_resamples)
        if jobs == 1:
            learned = [learn(rows) for rows in draws]
        else:
            with ThreadPoolExecutor(jobs) as pool:
                learned = list(pool.map(learn, draws))
        names = np.asarray(learned[0].columns, dtype=object)
        marks = np.stack([frame.to_numpy() != 0 for frame in learned])
        flipped = marks.transpose(0, 2, 1)
        self._edges = (marks | flipped).mean(axis=0)
        self._arrows = (marks & ~flipped).mean(axis=0)
        self.n_features_in_ = len(names)
        self.feature_names_in_ = names
        self.edge_frequencies_ = self._named(self._edges)
        self.arrow_frequencies_ = self._named(self._arrows)
        self.edges_ = self._table()
        self.graph_ = self.graph(self.threshold)
        return self

    def _named(self, matrix: npt.NDArray[np.float64]) -> pd.DataFrame:
        import pandas as pd

        return pd.DataFrame(matrix, index=self.feature_names_in_, columns=self.feature_names_in_)

    def _table(self) -> pd.DataFrame:
        import pandas as pd

        E, A, names = self._edges, self._arrows, self.feature_names_in_
        rows = []
        for i, j in np.argwhere(np.triu(E) > 0).tolist():
            u, v = (i, j) if A[i, j] >= A[j, i] else (j, i)
            rows.append((names[u], names[v], float(E[u, v]), float(A[u, v]), float(A[v, u])))
        rows.sort(key=lambda row: -row[2])
        return pd.DataFrame(rows, columns=["from", "to", "frequency", "forward", "backward"])

    def graph(self, threshold: float, agreement: float = 0.5) -> PDAG:
        """Return what `graph_` would be with another `threshold`.

        An arrow that would close a directed cycle with more frequent ones
        stays an edge without direction.

        Parameters
        ----------
        threshold : float
            How frequent an edge has to be.
        agreement : float, default=0.5
            Of the graphs with the edge, the fraction that has to be exceeded
            by those with the same arrow for the edge to have a direction. At
            0.9, an edge whose direction flips in a fifth of them has none.

        Returns
        -------
        PDAG
        """
        self._check_fitted("edge_frequencies_")
        _check_threshold(threshold)
        if not 0.5 <= agreement < 1:
            raise ValueError(f"agreement must be at least 0.5 and less than 1, got {agreement!r}")
        E, A = self._edges, self._arrows
        n = self.n_features_in_
        kept = [(i, j) for i, j in np.argwhere(np.triu(E) > 0).tolist() if E[i, j] >= threshold]
        arrows = [
            (u, v) for i, j in kept for u, v in ((i, j), (j, i)) if A[u, v] > agreement * E[u, v]
        ]
        arrows.sort(key=lambda a: (-A[a], a))
        reaches = np.eye(n, dtype=bool)
        graph = PDAG(n)
        for u, v in arrows:
            if not reaches[v, u]:
                graph.add_directed(u, v)
                reaches |= np.outer(reaches[:, u], reaches[v])
        for i, j in kept:
            if j not in graph.adjacent(i):
                graph.add_undirected(i, j)
        return graph

    @property
    def adjacency_(self) -> pd.DataFrame:
        """pandas.DataFrame: `graph_` as a named adjacency matrix."""
        self._check_fitted("graph_")
        return named_adjacency(self.graph_, self.feature_names_in_)


def _check_threshold(threshold: object) -> None:
    check_positive("threshold", threshold, allow_zero=True)
    if threshold > 1:  # type: ignore[operator]
        raise ValueError(f"threshold must be at most 1, got {threshold!r}")


def _take(data: Any, rows: npt.NDArray[np.int64]) -> Any:
    """Return some rows of a dataset, a DataFrame or an array."""
    if isinstance(data, (DiscreteDataset, ContinuousDataset, MixedDataset, Incomplete)):
        return data.subset(rows)
    return data.iloc[rows].reset_index(drop=True) if is_frame(data) else data[rows]
