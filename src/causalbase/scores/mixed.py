"""The BIC of data with amounts and categories."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from causalbase.data._blocks import check_degree
from causalbase.data._moments import moments
from causalbase.scores._family import FamilyScore
from causalbase.scores._mixed_kernels import block_extensions, block_family

if TYPE_CHECKING:
    import numpy.typing as npt

    from causalbase.data import MixedDataset

__all__ = ["MixedBICScore"]


class MixedBICScore(FamilyScore):
    """BIC local score of data in which some variables are amounts and some categories.

    Each variable becomes a block of columns, and the columns of all of them one
    Gaussian: a category with ``K`` levels gives ``K - 1`` indicators (the
    degenerate Gaussian score of Andrews, Ramsey and Cooper, 2019), and an
    amount its powers up to `degree`, so that parents act along curves and not
    only straight lines (the basis function score of Ramsey, Andrews and
    Spirtes, 2025). The score of a node is the maximised log likelihood of its
    columns given those of its parents, less ``penalty_discount * log(n) / 2``
    per parameter, plus the structure prior of
    :class:`~causalbase.scores.FamilyScore`. Markov equivalent DAGs score the
    same.

    Parameters
    ----------
    data : MixedDataset
        The data to score against.
    degree : int, default=3
        Highest power of the amounts. 1 sees linear relations only, with fewer
        parameters; with amounts alone, it is
        :class:`~causalbase.scores.GaussianBICScore`.
    penalty_discount : float, default=1.0
        Multiplies the penalty; larger values give sparser structures.
    expected_parents : float or None, default=1.0
        Expected number of parents per node under the structure prior, as in
        :class:`~causalbase.scores.BDeuScore`. ``None`` is the plain BIC.
    n_jobs : int, default=1
        Kept for the searches that use threads. Results do not depend on it.

    Raises
    ------
    ValueError
        If `degree` is not an integer of at least 1, or another parameter is out
        of range.

    Notes
    -----
    An amount with up to ``degree + 1`` distinct values scores as the category
    with those levels.

    Not safe to share between threads, since it caches every family it
    computes; use one score per thread.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from causalbase.data import as_mixed
    >>> from causalbase.scores import MixedBICScore
    >>> dose = np.random.default_rng(0).normal(size=500)
    >>> table = pd.DataFrame(
    ...     {"dose": dose, "ill": np.where(abs(dose) > 1, "yes", "no")}
    ... )
    >>> score = MixedBICScore(as_mixed(table))
    >>> score.local_score(1, [0]) > score.local_score(1, [])  # not a line
    True
    """

    score_equivalent = True

    def __init__(
        self,
        data: MixedDataset,
        *,
        degree: int = 3,
        penalty_discount: float = 1.0,
        expected_parents: float | None = 1.0,
        n_jobs: int = 1,
    ) -> None:
        check_degree(degree)
        if not 0 < penalty_discount < math.inf:
            raise ValueError(
                f"penalty_discount must be positive and finite, got {penalty_discount}"
            )
        super().__init__(data.n_vars, expected_parents, n_jobs=n_jobs)
        self.data = data
        self.degree = int(degree)
        self.penalty_discount = float(penalty_discount)
        found = moments(data, self.degree)
        assert found.blocks is not None
        self.n_rows = found.n_rows
        self._start = found.blocks.start
        self._size = np.diff(self._start)
        self.covariance = np.ascontiguousarray(found.covariance)
        self._per_parameter = self.penalty_discount * math.log(max(self.n_rows, 1)) / 2
        self._full: dict[int, float] = {}

    def _value(self, node: int, log_det: float, width: int) -> float:
        """Return the score of `node` from its determinant and the columns of its parents."""
        size = int(self._size[node])
        fit = -self.n_rows / 2 * (log_det + size * (math.log(2 * math.pi) + 1))
        return fit - self._per_parameter * (size * width + size + size * (size + 1) / 2)

    def compute_family(self, node: int, parents: npt.NDArray[np.int64]) -> float:
        """Return the score of `node` given `parents`, without the structure prior."""
        log_det = block_family(self.covariance, self._start, node, parents)
        return self._value(node, float(log_det), int(self._size[parents].sum()))

    def compute_extensions(
        self, node: int, parents: npt.NDArray[np.int64], extra: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.float64]:
        """Return the score of every extension, from one factorisation of the parents."""
        log_dets = block_extensions(self.covariance, self._start, node, parents, extra)
        out: npt.NDArray[np.float64] = self._value(node, 0.0, int(self._size[parents].sum())) - (
            self.n_rows / 2 * log_dets + self._per_parameter * self._size[node] * self._size[extra]
        )
        return out

    def _superset_bound(self, node: int, parents: npt.NDArray[np.int64]) -> float:
        """Return an upper bound on the score of every strict superset of `parents`.

        No family of `node` leaves less of it than that of every other variable,
        nor has a superset fewer columns than one more parent brings. It gives way
        by a little more than the rounding.
        """
        others = np.setdiff1d(np.arange(self.n_vars), [node, *parents.tolist()])
        if others.size == 0:
            return -math.inf
        best = self._full.get(node)
        if best is None:
            rest = np.array([u for u in range(self.n_vars) if u != node], dtype=np.int64)
            best = float(block_family(self.covariance, self._start, node, rest))
            best -= 1e-9 * (abs(best) + 1.0)
            self._full[node] = best
        width = int(self._size[parents].sum() + self._size[others].min())
        return self._value(node, best, width) + self._prior_bound(parents.size + 1)
