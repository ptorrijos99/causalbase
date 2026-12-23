"""The base of every estimator: the score it searches, fit, and the results it keeps."""

from __future__ import annotations

import math
import warnings
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from causalbase._base import Estimator, named_adjacency
from causalbase._structural_em import structural_em
from causalbase._validation import check_n_jobs, check_positive
from causalbase.data import (
    ContinuousDataset,
    DiscreteDataset,
    MixedDataset,
    as_continuous,
    as_discrete,
    as_mixed,
)
from causalbase.data._blocks import check_degree
from causalbase.data._incomplete import Incomplete, check_missing, read
from causalbase.data._interventions import groups_of, read_interventions
from causalbase.graph import DAG, PDAG
from causalbase.knowledge import check_knowledge, constraints_of
from causalbase.scores import CONTINUOUS_SCORES, PRIORS, SCORE_NAMES, make_score
from causalbase.scores.likelihood import likelihood_of, log_likelihood

if TYPE_CHECKING:
    import numpy.typing as npt
    import pandas as pd
    from typing_extensions import Self

    from causalbase.data._incomplete import Kind, Missing
    from causalbase.data.dataset import DiscreteLike
    from causalbase.knowledge import Constraints, Knowledge
    from causalbase.scores import FamilyScore, Prior, ScoreName
    from causalbase.search._result import SearchResult

__all__ = ["SCORE_PARAMETERS", "Init", "ScoreEstimator", "initial_order"]

Init = Literal["ges", "xges"]
"""The algorithms whose network gives an order search its first order."""

SCORE_PARAMETERS = """\
    criterion : {"bdeu", "bds", "bic", "gaussian_bic", "bge", "mixed_bic"}, default="bdeu"
        The score: BDeu, BDs or BIC over categorical data, the BIC or BGe of a
        linear Gaussian model over continuous data, or the BIC of data with
        both (:class:`~causalbase.scores.MixedBICScore`). BDs (Scutari, 2016)
        spreads BDeu's equivalent sample size over the parent configurations
        seen in the data only; it is not score-equivalent (see
        :class:`~causalbase.scores.BDeuScore`).
    ess : float, default=1.0
        Equivalent sample size: of the BDeu prior, or of BGe's prior on the
        mean. Also the prior of the parameters behind :meth:`score` on
        categorical data.
    expected_parents : float or None, default=1.0
        Expected in-degree under the structure prior, for every criterion; see
        :class:`~causalbase.scores.FamilyScore`. ``None`` is a uniform prior.
    prior : {"bernoulli", "tetrad"}, default="bernoulli"
        The structure prior: the Bernoulli prior of
        :class:`~causalbase.scores.FamilyScore`, or, for BDeu and BDs only, Tetrad
        7.6.5's, with `expected_parents` as Tetrad's structure prior (see
        :class:`~causalbase.scores.BDeuScore`).
    penalty_discount : float, default=1.0
        Multiplier of the penalty of the three BIC criteria; larger values give
        sparser structures.
    alpha_w : float or None, default=None
        Degrees of freedom of BGe's Wishart prior, above ``n_vars + 1``;
        ``None`` is ``n_vars + 2``. See :class:`~causalbase.scores.BGeScore`.
    degree : int, default=3
        Highest power of the amounts for ``"mixed_bic"``; 1 sees linear
        relations only.
    missing : {"error", "em"}, default="error"
        What to do with missing values (NaN or None): refuse them, or learn
        from the values that are there, taking the others to be missing at
        random. ``"em"`` estimates the moments of the data by expectation
        maximisation for the continuous and mixed criteria, and for the
        discrete ones fills the gaps with draws from the network learned last,
        and learns again until it stays the same.
"""
"""The numpydoc entries of the score's hyperparameters, shared by every estimator."""

RESULT_ATTRIBUTES = """\
    dag_ : DAG
        The learned network.
    cpdag_ : PDAG
        Its Markov equivalence class, or the part of it that agrees with
        `knowledge`.
    score_ : float
        The score of `dag_` under `criterion`, with the structure prior chosen
        (with ``prior="tetrad"``, the value Tetrad reports).
    adjacency_ : pandas.DataFrame
        `cpdag_` with the variable names: ``A[i, j] = 1`` and ``A[j, i] = 0`` is
        ``i -> j``, and both set is an undirected edge.
    n_features_in_ : int
        Number of variables.
    feature_names_in_ : ndarray of str
        Variable names.
    targets_ : list of tuple of int, or None
        The distinct sets of columns that the rows intervened on, an empty one
        for observations; None if :meth:`fit` got no interventions.
"""
"""The numpydoc entries of the results every estimator keeps after ``fit``."""


def initial_order(score: FamilyScore, init: Init, knowledge: Constraints | None) -> list[int]:
    """Return a topological order of the network that `init` learns on `score`."""
    from causalbase.order.polished import ges_order

    return ges_order(score, init, knowledge)


def warn_of_constants(data: DiscreteDataset) -> None:
    """Warn if a variable takes one of its states only, which misleads BDeu without a prior."""
    several = np.flatnonzero(data.cardinalities > 1)
    names = [data.names[j] for j in several if np.all(data.values[:, j] == data.values[0, j])]
    if not names:
        return
    shown = ", ".join(repr(name) for name in names[:5])
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
    warnings.warn(
        f"{shown}{more} {'takes' if len(names) == 1 else 'take'} a single value in these rows but "
        "can take others. Without a structure prior BDeu may join such variables to many others, "
        "and the search may take very long; leave expected_parents at 1.0, or fit "
        "X.to_pandas(), which has only the values that appear",
        UserWarning,
        stacklevel=3,
    )


class ScoreEstimator(Estimator):
    """Fit, score and results of every estimator: a search over one local score.

    A subclass stores its hyperparameters (the score's are those of
    :data:`SCORE_PARAMETERS`, plus ``n_jobs``), extends :meth:`_check` with
    its own, and implements :meth:`_search`, which runs the search on the
    score of the training data and returns its
    :class:`~causalbase.search.SearchResult`.
    """

    criterion: ScoreName
    ess: float
    expected_parents: float | None
    prior: Prior
    penalty_discount: float
    alpha_w: float | None
    degree: int
    missing: Missing
    n_jobs: int
    knowledge: Knowledge | None

    def _check(self) -> None:
        """Raise ValueError if a hyperparameter is out of range."""
        if self.criterion not in SCORE_NAMES:
            raise ValueError(f"criterion must be one of {SCORE_NAMES}, got {self.criterion!r}")
        check_positive("ess", self.ess)
        if self.prior not in PRIORS:
            raise ValueError(f"prior must be one of {PRIORS}, got {self.prior!r}")
        if self.prior != "bernoulli" and self.criterion not in ("bdeu", "bds"):
            raise ValueError(
                f"prior={self.prior!r} is a prior of the 'bdeu' and 'bds' criteria only, "
                f"not {self.criterion!r}"
            )
        if self.expected_parents is not None:
            check_positive(
                "expected_parents", self.expected_parents, allow_zero=self.prior == "tetrad"
            )
        check_positive("penalty_discount", self.penalty_discount)
        if not math.isfinite(self.penalty_discount):
            raise ValueError(f"penalty_discount must be finite, got {self.penalty_discount!r}")
        if self.alpha_w is not None:
            check_positive("alpha_w", self.alpha_w)
        check_degree(self.degree)
        check_missing(self.missing)
        check_n_jobs(self.n_jobs)
        check_knowledge(self.knowledge)
        random_state = getattr(self, "random_state", None)
        if random_state is not None and (
            isinstance(random_state, bool) or not isinstance(random_state, Integral)
        ):
            raise ValueError(f"random_state must be an integer or None, got {random_state!r}")

    def _search(
        self, score: FamilyScore, initial_graph: DAG | None, knowledge: Constraints | None
    ) -> SearchResult:
        """Run the search on `score`, from `initial_graph` if given, and return what it found."""
        raise NotImplementedError

    def _knowledge(self) -> Knowledge | None:
        """Return what the hyperparameters say of the graph."""
        return self.knowledge

    def _encode(
        self, X: DiscreteLike | ContinuousDataset | MixedDataset | npt.ArrayLike
    ) -> DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete:
        kind: Kind = "categories"
        if self.criterion == "mixed_bic":
            kind = "mixed"
        elif self.criterion in CONTINUOUS_SCORES:
            kind = "numbers"
        found: DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete
        found = read(X, kind, self.missing)
        return found

    def _score(
        self,
        data: DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete,
        set_by: npt.NDArray[np.bool_] | None = None,
    ) -> FamilyScore:
        """Return the score of `criterion` over `data`."""
        return make_score(
            self.criterion,
            data,  # type: ignore[arg-type]
            ess=self.ess,
            expected_parents=self.expected_parents,
            prior=self.prior,
            penalty_discount=self.penalty_discount,
            alpha_w=self.alpha_w,
            n_jobs=self.n_jobs,
            degree=self.degree,
            interventions=set_by,
        )

    def fit(
        self,
        X: DiscreteLike | ContinuousDataset | MixedDataset | npt.ArrayLike,
        y: None = None,
        initial_graph: DAG | PDAG | None = None,
        interventions: Any = None,
    ) -> Self:
        """Learn the structure of `X`.

        Parameters
        ----------
        X : DiscreteDataset, ContinuousDataset, MixedDataset, pandas.DataFrame or array-like
            Of shape (n_rows, n_vars). For the discrete criteria every distinct
            value of a column is a level; for ``"gaussian_bic"`` and ``"bge"``
            the columns are real-valued; for ``"mixed_bic"`` the columns of
            numbers are amounts and the others (text, booleans, pandas
            categories) categories.
        y : None
            Ignored.
        initial_graph : DAG or PDAG, optional
            Where the search starts, over the columns of `X`: the graph itself
            for the searches over graphs and equivalence classes, a
            topological order of it for the searches over orders, and the
            first solution of the integer program for ``ExactSearch`` with a
            parent limit (the dynamic programming has no starting point). A
            PDAG stands for a DAG it extends to. By default each estimator's
            own start, which its docstring gives.
        interventions : array-like, pandas.DataFrame or sequence, optional
            Which variables each row intervened on, if some come from
            experiments: one entry per row, with a variable by name or by
            column, several of them, or None; or a matrix of booleans of the
            shape of `X`. The causes of a variable are then learned from the
            rows that did not set it (Cooper and Yoo, 1999), and `cpdag_`
            holds the DAGs that the interventions cannot tell apart either
            (Hauser and Bühlmann, 2012), with more directions than those of
            observations. A variable that every row sets, such as the
            treatment of a randomised trial, is left without causes.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If `X` has no rows, or missing values with ``missing="error"``,
            `initial_graph` has another number of nodes,
            no graph agrees with `knowledge` or it names an unknown variable,
            or a hyperparameter is out of range (including ``prior="tetrad"``
            with a criterion other than ``"bdeu"``), or `interventions` does
            not fit the data, or comes with missing categories or with
            ``prior="tetrad"``.
        """
        self._check()
        data = self._encode(X)
        if data.n_rows == 0:
            raise ValueError("X has no rows")
        if (
            self.criterion == "bdeu"
            and self.expected_parents is None
            and isinstance(data, DiscreteDataset)
        ):
            warn_of_constants(data)
        start = None
        if initial_graph is not None:
            if initial_graph.num_nodes != data.n_vars:
                raise ValueError(
                    f"initial_graph has {initial_graph.num_nodes} nodes, expected {data.n_vars}"
                )
            start = initial_graph if isinstance(initial_graph, DAG) else initial_graph.to_dag()
        known = constraints_of(self._knowledge(), data.n_vars, data.names)
        set_by = read_interventions(interventions, data.n_rows, data.names)
        if isinstance(data, Incomplete) and isinstance(data.filled, DiscreteDataset):
            if set_by is not None:
                raise ValueError("missing categories cannot be filled in rows from interventions")
            seed = getattr(self, "random_state", None) or 0
            result, data = structural_em(
                data, lambda table: self._search(self._score(table), start, known), int(seed)
            )
            score = self._score(data)
        else:
            score = self._score(data, set_by)
            result = self._search(score, start, known)
        self.dag_ = result.dag
        self.cpdag_ = result.cpdag
        self.score_ = score.score_dag(result.dag)
        self.n_iter_ = int(result.n_iter)
        self.trace_ = result.trace
        self.n_features_in_ = data.n_vars
        self.feature_names_in_ = np.asarray(data.names, dtype=object)
        self.targets_ = None
        if set_by is not None:
            self.targets_ = [tuple(np.flatnonzero(t).tolist()) for t in groups_of(set_by)[0]]
        self._data = data
        self._set_by = set_by
        return self

    def score(
        self,
        X: DiscreteLike | ContinuousDataset | MixedDataset | npt.ArrayLike,
        y: None = None,
        interventions: Any = None,
    ) -> float:
        """Return the mean log likelihood per row of `X` under the learned network.

        The parameters are learned from the training data: by a BDeu prior of
        equivalent sample size `ess` for categorical data, by maximum
        likelihood for continuous and mixed data. Higher is better, so a scikit-learn
        parameter search can select the hyperparameters on held-out rows.

        Parameters
        ----------
        X : DiscreteDataset, ContinuousDataset, MixedDataset, pandas.DataFrame or array-like
            Rows over the training variables, with no missing value and no
            level the training data lacks.
        y : None
            Ignored.
        interventions : array-like, pandas.DataFrame or sequence, optional
            Which variables each row of `X` intervened on, as in :meth:`fit`.
            How likely the values that an intervention set are is left out.

        Returns
        -------
        float

        Raises
        ------
        ValueError
            If `X` has other variables, or a level the training data lacks.
        """
        self._check_fitted("dag_")
        train = self._data
        kind = train.filled if isinstance(train, Incomplete) else train
        if isinstance(kind, DiscreteDataset):
            test: DiscreteDataset | ContinuousDataset | MixedDataset = as_discrete(
                X,  # type: ignore[arg-type]
                kind.categories,
            )
        elif isinstance(kind, MixedDataset):
            test = as_mixed(X, kind.categories)
        else:
            test = as_continuous(X)  # type: ignore[arg-type]
        given = read_interventions(interventions, test.n_rows, test.names)
        if self._set_by is None and given is None:
            total = log_likelihood(self.dag_, train, test, ess=self.ess, degree=self.degree)
            return total / max(test.n_rows, 1)
        n = train.n_vars
        before = np.zeros((train.n_rows, n), np.bool_) if self._set_by is None else self._set_by
        after = np.zeros((test.n_rows, n), np.bool_) if given is None else given
        # The variables that take the same rows, together.
        sets, which = groups_of(np.vstack([before, after]).T)
        total = 0.0
        for i, out in enumerate(sets):
            known, new = (np.flatnonzero(~rows) for rows in np.split(out, [train.n_rows]))
            if known.size and new.size:
                total += likelihood_of(
                    np.flatnonzero(which == i).tolist(),
                    self.dag_,
                    train.subset(known),
                    test.subset(new),
                    ess=self.ess,
                    degree=self.degree,
                )
        return total / max(test.n_rows, 1)

    @property
    def adjacency_(self) -> pd.DataFrame:
        """pandas.DataFrame: The learned CPDAG as a named adjacency matrix."""
        self._check_fitted("cpdag_")
        return named_adjacency(self.cpdag_, self.feature_names_in_)
