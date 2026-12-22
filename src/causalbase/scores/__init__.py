"""Scoring functions for candidate causal structures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from causalbase.scores._family import FamilyScore
from causalbase.scores.base import Score
from causalbase.scores.bdeu import PRIORS, BDeuScore, BICScore, Prior
from causalbase.scores.bge import BGeScore
from causalbase.scores.gaussian import GaussianBICScore
from causalbase.scores.likelihood import log_likelihood
from causalbase.scores.mixed import MixedBICScore

if TYPE_CHECKING:
    from causalbase.data import ContinuousDataset, DiscreteDataset, MixedDataset

__all__ = [
    "PRIORS",
    "CONTINUOUS_SCORES",
    "SCORE_NAMES",
    "BDeuScore",
    "BGeScore",
    "BICScore",
    "FamilyScore",
    "GaussianBICScore",
    "MixedBICScore",
    "Prior",
    "Score",
    "ScoreName",
    "log_likelihood",
    "make_score",
]

ScoreName = Literal["bdeu", "bds", "bic", "gaussian_bic", "bge", "mixed_bic"]
"""The scores the estimators take by name: three discrete, two continuous, one for both."""

SCORE_NAMES: tuple[ScoreName, ...] = ("bdeu", "bds", "bic", "gaussian_bic", "bge", "mixed_bic")

CONTINUOUS_SCORES: tuple[ScoreName, ...] = ("gaussian_bic", "bge")
"""The scores among :data:`SCORE_NAMES` that take a ``ContinuousDataset``."""


def make_score(
    name: ScoreName,
    data: DiscreteDataset | ContinuousDataset | MixedDataset,
    *,
    ess: float = 1.0,
    expected_parents: float | None = 1.0,
    prior: Prior = "bernoulli",
    penalty_discount: float = 1.0,
    alpha_w: float | None = None,
    n_jobs: int = 1,
    degree: int = 3,
    interventions: Any = None,
) -> FamilyScore:
    """Return the score called `name` over `data`.

    Every estimator builds its score here, so each parameter means the same in
    all of them; one a score does not use is ignored.

    Parameters
    ----------
    name : {"bdeu", "bds", "bic", "gaussian_bic", "bge", "mixed_bic"}
        :class:`BDeuScore` (``"bds"`` is ``BDeuScore(sparse=True)``) and
        :class:`BICScore` take a ``DiscreteDataset``,
        :class:`GaussianBICScore` and :class:`BGeScore` a ``ContinuousDataset``,
        and :class:`MixedBICScore` a ``MixedDataset``.
    data : DiscreteDataset, ContinuousDataset or MixedDataset
        The data to score against.
    ess : float, default=1.0
        Equivalent sample size: of the BDeu prior, and of BGe's prior on the
        mean (its `alpha_mu`).
    expected_parents : float or None, default=1.0
        Structure prior, for every score; see :class:`FamilyScore`.
    prior : {"bernoulli", "tetrad"}, default="bernoulli"
        Which structure prior; ``"tetrad"`` (Tetrad 7.6.5's) for BDeu and BDs only,
        see :class:`BDeuScore`.
    penalty_discount : float, default=1.0
        Multiplier of the penalty of the three BIC scores.
    alpha_w : float or None, default=None
        Degrees of freedom of BGe's Wishart prior; see :class:`BGeScore`.
    n_jobs : int, default=1
        Threads of the score's compiled kernels; -1 is every thread numba has.
    degree : int, default=3
        Highest power of the amounts, for ``"mixed_bic"``; see
        :class:`MixedBICScore`.
    interventions : array-like, pandas.DataFrame or sequence, optional
        Which variables each row intervened on: one entry per row, with a
        variable by name or by column, several of them, or None; or a matrix
        of booleans of the shape of the data. The families of a variable are
        then scored without the rows that set it (Cooper and Yoo, 1999), and
        a search returns the class of graphs that the interventions leave
        (Hauser and Bühlmann, 2012).

    Returns
    -------
    FamilyScore

    Raises
    ------
    ValueError
        If `name` is not one of the six, `prior` is unknown or not one of
        the score's, a parameter is out of the score's range, or
        `interventions` does not fit the data or comes with Tetrad's prior.
    TypeError
        If `data` is not the kind of dataset the score takes.

    Examples
    --------
    >>> from causalbase.datasets import load_asia
    >>> from causalbase.scores import make_score
    >>> from causalbase.search import ges
    >>> bundle = load_asia()
    >>> result = ges(make_score("bdeu", bundle.data, ess=10))
    >>> len(result.dag.edges())
    10
    """
    from causalbase.data import ContinuousDataset, DiscreteDataset, MixedDataset
    from causalbase.data._incomplete import Incomplete
    from causalbase.data._interventions import read_interventions
    from causalbase.scores._interventional import InterventionalScore

    if name not in SCORE_NAMES:
        raise ValueError(f"score must be one of {SCORE_NAMES}, got {name!r}")
    if prior not in PRIORS:
        raise ValueError(f"prior must be one of {PRIORS}, got {prior!r}")
    if prior != "bernoulli" and name not in ("bdeu", "bds"):
        raise ValueError(
            f"prior={prior!r} is a prior of the 'bdeu' and 'bds' scores only, not {name!r}"
        )
    wanted: type = DiscreteDataset
    if name in CONTINUOUS_SCORES:
        wanted = ContinuousDataset
    elif name == "mixed_bic":
        wanted = MixedDataset
    # The scores of amounts read the moments, which a table with gaps has too.
    given: Any = data
    kind = data.filled if isinstance(data, Incomplete) else data
    if not isinstance(kind, wanted) or (kind is not given and wanted is DiscreteDataset):
        raise TypeError(f"the {name!r} score takes a {wanted.__name__}, got {type(data).__name__}")
    set_by = read_interventions(interventions, given.n_rows, kind.names)
    if set_by is not None:
        if prior == "tetrad":
            raise ValueError("prior='tetrad' depends on the rows, and does not take interventions")
        options: dict[str, Any] = {
            "ess": ess,
            "expected_parents": expected_parents,
            "penalty_discount": penalty_discount,
            "alpha_w": alpha_w,
            "n_jobs": n_jobs,
            "degree": degree,
        }
        return InterventionalScore(
            given,
            set_by,
            lambda some: make_score(name, some, **options),
            expected_parents,
            n_jobs,
        )
    if isinstance(kind, MixedDataset):
        return MixedBICScore(
            given,
            degree=degree,
            penalty_discount=penalty_discount,
            expected_parents=expected_parents,
            n_jobs=n_jobs,
        )
    if isinstance(kind, ContinuousDataset):
        if name == "bge":
            return BGeScore(
                given,
                alpha_mu=ess,
                alpha_w=alpha_w,
                expected_parents=expected_parents,
                n_jobs=n_jobs,
            )
        return GaussianBICScore(
            given,
            penalty_discount=penalty_discount,
            expected_parents=expected_parents,
            n_jobs=n_jobs,
        )
    if name in ("bdeu", "bds"):
        return BDeuScore(
            given,
            ess=ess,
            expected_parents=expected_parents,
            prior=prior,
            sparse=name == "bds",
            n_jobs=n_jobs,
        )
    return BICScore(
        given, penalty_discount=penalty_discount, expected_parents=expected_parents, n_jobs=n_jobs
    )
