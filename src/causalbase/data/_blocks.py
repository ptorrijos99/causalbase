"""Mixed data as columns of one Gaussian, a block of them per variable.

A categorical variable with ``K`` levels becomes ``K - 1`` indicator columns
(Andrews, Ramsey and Cooper, 2019), and an amount its powers up to some degree
(a truncated basis, as in Ramsey, Andrews and Spirtes, 2025). What the scores
and tests compute from a block depends only on the space its columns span, so
it does not matter which level has no indicator, nor which basis of
polynomials is used; the powers are made orthogonal, for accuracy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

    from causalbase.data.mixed import MixedDataset

__all__ = ["Blocks", "check_degree"]

_TOLERANCE = 1e-8
"""A power whose part orthogonal to the lower ones is relatively smaller adds nothing."""


def check_degree(degree: object) -> None:
    """Raise ValueError unless `degree` is an integer of at least 1."""
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or degree < 1:
        raise ValueError(f"degree must be an integer of at least 1, got {degree!r}")


class _Powers:
    """The columns of an amount: itself, then the powers above it, orthogonal to the lower ones."""

    def __init__(self, x: npt.NDArray[np.float64], degree: int) -> None:
        low, high = (float(x.min()), float(x.max())) if x.size else (0.0, 0.0)
        self._centre = (low + high) / 2
        self._scale = (high - low) / 2
        self.size = 0
        if not self._scale > 0:  # constant: no column
            return
        basis = np.polynomial.legendre.legvander(self._unit(x), degree)
        _, r = np.linalg.qr(basis) if len(x) > degree else np.linalg.qr(basis, mode="complete")
        diagonal = np.abs(np.diag(r))
        norms = np.sqrt((basis**2).sum(axis=0))[: len(diagonal)]
        live = diagonal > _TOLERANCE * norms
        # As many powers as there are distinct values, less one, can differ.
        self.size = int(np.argmin(live)) - 1 if not live.all() else len(diagonal) - 1
        self.size = max(self.size, 1)
        k = self.size + 1
        self._change = np.linalg.inv(r[:k, :k])[:, 2:] * np.sqrt(len(x))

    def _unit(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        z: npt.NDArray[np.float64] = (x - self._centre) / self._scale
        return z

    def columns(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return the columns of other values of the variable."""
        if self.size == 0:
            return np.zeros((len(x), 0))
        basis = np.polynomial.legendre.legvander(self._unit(x), self.size)
        out: npt.NDArray[np.float64] = np.column_stack([x, basis @ self._change])
        return out


class _Indicators:
    """The columns of a category: one per level seen, but the first."""

    def __init__(self, x: npt.NDArray[np.float64]) -> None:
        self._levels = np.unique(x)[1:]
        self.size = len(self._levels)

    def columns(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return the columns of other values of the variable."""
        out: npt.NDArray[np.float64] = (x[:, np.newaxis] == self._levels).astype(np.float64)
        return out


class Blocks:
    """How the variables of a dataset become the columns of a Gaussian.

    Attributes
    ----------
    start : ndarray of int
        Variable ``j`` has the columns ``start[j]`` to ``start[j + 1]``.

    Notes
    -----
    `gaps` marks the values that are missing, which do not count.
    """

    def __init__(
        self, data: MixedDataset, degree: int, gaps: npt.NDArray[np.bool_] | None = None
    ) -> None:
        self._blocks: list[_Powers | _Indicators] = []
        for j, levels in enumerate(data.categories):
            seen = data.values[:, j] if gaps is None else data.values[~gaps[:, j], j]
            self._blocks.append(_Powers(seen, degree) if levels is None else _Indicators(seen))
        self.start = np.concatenate([[0], np.cumsum([b.size for b in self._blocks])]).astype(
            np.int64
        )

    def columns(self, data: MixedDataset) -> npt.NDArray[np.float64]:
        """Return the columns of every variable of `data`, over the same variables."""
        out = np.empty((data.n_rows, int(self.start[-1])), order="F")
        for j, block in enumerate(self._blocks):
            out[:, self.start[j] : self.start[j + 1]] = block.columns(data.values[:, j])
        return out
