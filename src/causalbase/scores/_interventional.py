"""Scores of data in which some rows come from interventions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase.data import ContinuousDataset
from causalbase.data._interventions import groups_of
from causalbase.data._moments import without_rows
from causalbase.graph._kernels import cut_of
from causalbase.scores._family import FamilyScore

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import numpy.typing as npt

__all__ = ["AlwaysSet", "InterventionalScore", "score_at"]


class AlwaysSet(FamilyScore):
    """The score of a variable that every row intervenes on: whatever its causes, none acts.

    Any parent costs more than a graph can gain elsewhere.
    """

    score_equivalent = True

    def __init__(self, n_vars: int, n_rows: int, expected_parents: float | None) -> None:
        super().__init__(n_vars, expected_parents)
        self.cost = 1e4 * (n_rows + 1)

    def compute_family(self, node: int, parents: npt.NDArray[np.int64]) -> float:
        """Return 0 less the cost of each parent."""
        return -self.cost * parents.size

    def _superset_bound(self, node: int, parents: npt.NDArray[np.int64]) -> float:
        k = parents.size + 1
        return -self.cost * k + self._prior_bound(k)


class InterventionalScore(FamilyScore):
    """A score that takes each variable's family from the rows that did not intervene on it.

    An intervention on a variable replaces what gives it its value and leaves
    the rest as it was, so the likelihood of the data is a product of families
    in which that of the variable lacks those rows (Cooper and Yoo, 1999;
    Hauser and Bühlmann, 2012). Two DAGs score the same if they are equivalent
    under the interventions (:func:`~causalbase.graph.dag_to_cpdag`).

    Parameters
    ----------
    data : DiscreteDataset, ContinuousDataset, MixedDataset or Incomplete
        All the rows.
    intervened : ndarray of bool
        Of shape (n_rows, n_vars): which variables each row intervened on.
    make : callable
        Returns the score over some of the rows.
    expected_parents : float or None
        The structure prior of `make`.
    n_jobs : int, default=1
        Its threads.

    Attributes
    ----------
    parts : list of FamilyScore
        The scores over the distinct sets of rows that a variable needs.
    which : ndarray of int
        The part that scores each variable.
    """

    def __init__(
        self,
        data: Any,
        intervened: npt.NDArray[np.bool_],
        make: Callable[[Any], FamilyScore],
        expected_parents: float | None,
        n_jobs: int = 1,
    ) -> None:
        super().__init__(data.n_vars, expected_parents, n_jobs=n_jobs)
        self.data = data
        self.n_rows = data.n_rows
        self.which: npt.NDArray[np.int64]
        left_out, self.which = groups_of(intervened.T)
        some = [out for out in left_out if not out.all()]
        rows: Iterator[Any] = (data.subset(np.flatnonzero(~out)) for out in some)
        if isinstance(data, ContinuousDataset):  # a copy of the rows per part could be large
            rows = without_rows(data, some)
        self.parts: list[FamilyScore] = [
            AlwaysSet(self.n_vars, self.n_rows, expected_parents) if out.all() else make(next(rows))
            for out in left_out
        ]
        self.score_equivalent = all(part.score_equivalent for part in self.parts)
        self._cut = cut_of(groups_of(intervened)[0])
        self._formula: Any = None  # what causalbase.scores._families.gaussian_of returns

    def _part(self, node: int) -> FamilyScore:
        return self.parts[int(self.which[node])]

    def compute_family(self, node: int, parents: npt.NDArray[np.int64]) -> float:
        """Return the score of `node` given `parents` over the rows that did not set it."""
        return self._part(node).compute_family(node, parents)

    def compute_extensions(
        self, node: int, parents: npt.NDArray[np.int64], extra: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.float64]:
        """Return the score of every extension over the rows that did not set `node`."""
        return self._part(node).compute_extensions(node, parents, extra)

    def _superset_bound(self, node: int, parents: npt.NDArray[np.int64]) -> float:
        return self._part(node)._superset_bound(node, parents)


def score_at(score: Any, node: int) -> Any:
    """Return the score over one set of rows that gives the families of `node`."""
    return score._part(node) if isinstance(score, InterventionalScore) else score
