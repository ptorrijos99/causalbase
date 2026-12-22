"""The mean and covariance matrix of a dataset, with or without missing values."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numba import njit

from causalbase.data._blocks import Blocks
from causalbase.data._incomplete import Incomplete
from causalbase.data.continuous import ContinuousDataset
from causalbase.data.mixed import MixedDataset

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import numpy.typing as npt

__all__ = ["Moments", "Summary", "covariance_of", "moments", "without_rows"]

_TOLERANCE = 1e-4
"""Largest change of a mean or covariance, of standardised columns, at which EM stops."""

_MAX_STEPS = 200

_RIDGE = 1e-7
"""Added to the variances, of standardised columns, to invert their covariance."""


class Moments(NamedTuple):
    """What a Gaussian model needs of the data.

    Attributes
    ----------
    n_rows : int
        The rows; with missing values, as many complete ones as say the same
        of a pair of variables, on average.
    mean, covariance : ndarray
        The maximum likelihood estimates.
    blocks : Blocks or None
        The columns of each variable, for mixed data.
    """

    n_rows: int
    mean: npt.NDArray[np.float64]
    covariance: npt.NDArray[np.float64]
    blocks: Blocks | None


def covariance_of(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the maximum likelihood covariance of the columns of `values`.

    ``np.cov(values, rowvar=False)`` reads a single row as a single variable,
    and no rows as NaN; both are all zeros here.
    """
    n_rows, n_vars = values.shape
    if n_rows <= 1 or n_vars == 0:
        return np.zeros((n_vars, n_vars))
    cov: npt.NDArray[np.float64] = np.atleast_2d(np.cov(values, rowvar=False, bias=True))
    return cov


class Summary(ContinuousDataset):
    """Some rows of a dataset, of which only the moments are kept."""

    def __init__(self, names: tuple[str, ...], found: Moments) -> None:
        self.names = names
        self.found = found

    @property
    def n_rows(self) -> int:
        """int: The rows."""
        return self.found.n_rows

    @property
    def n_vars(self) -> int:
        """int: The variables."""
        return len(self.names)


def without_rows(
    data: ContinuousDataset, left_out: Iterable[npt.NDArray[np.bool_]]
) -> Iterator[Summary]:
    """Yield the moments of `data` without each set of rows.

    They are those of all the rows less those left out, or come from the rows
    kept if these are fewer, or vary so little next to the rest that the
    difference would lose their digits.
    """
    centre = data.values.mean(axis=0)
    values = data.values - centre
    total = values.T @ values
    spread = np.diagonal(total)
    for out in left_out:
        n = data.n_rows - int(out.sum())
        if 2 * n > data.n_rows:
            gone = values[out]
            squares, mean = total - gone.T @ gone, -gone.sum(axis=0) / n
            covariance = squares / n - np.outer(mean, mean)
            if (np.diagonal(covariance) * n >= 1e-2 * spread).all():
                yield Summary(data.names, Moments(n, centre + mean, covariance, None))
                continue
        kept = values[~out]
        mean = kept.mean(axis=0)
        yield Summary(data.names, Moments(n, centre + mean, covariance_of(kept), None))


def moments(data: Any, degree: int = 1) -> Moments:
    """Return the moments of a dataset.

    Those of a :class:`~causalbase.data.MixedDataset` are over the columns that
    its variables become, with the powers of the amounts up to `degree`. With
    missing values they come from the EM algorithm for a Gaussian (Little and
    Rubin, 2019), which takes the values to be missing at random.
    """
    if isinstance(data, Summary):
        return data.found
    if isinstance(data, Incomplete):
        found: Moments | None = data.known_moments.get(degree)
        if found is None:
            found = data.known_moments[degree] = _incomplete(data, degree)
        return found
    blocks = None
    values = np.asarray(data.values, dtype=np.float64)
    if isinstance(data, MixedDataset):
        blocks = Blocks(data, degree)
        values = blocks.columns(data)
    mean = values.mean(axis=0) if len(values) else np.zeros(values.shape[1])
    return Moments(data.n_rows, mean, covariance_of(values), blocks)


def _incomplete(data: Incomplete, degree: int) -> Moments:
    gaps, blocks = data.missing, None
    if isinstance(data.filled, MixedDataset):
        blocks = Blocks(data.filled, degree, gaps)
        values = blocks.columns(data.filled)
        gaps = np.repeat(gaps, np.diff(blocks.start), axis=1)
    else:
        values = np.asarray(data.filled.values, dtype=np.float64)
    mean, cov = _em(values, gaps)
    # The rows that have a pair of variables, on average over the pairs.
    counts = data.pair_counts()
    p = len(counts)
    rows = counts[np.triu_indices(p, 1)].mean() if p > 1 else float(counts.sum())
    return Moments(max(1, round(float(rows))), mean, cov, blocks)


def _em(
    values: npt.NDArray[np.float64], gaps: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    n, p = values.shape
    seen = np.maximum((~gaps).sum(axis=0), 1)
    centre = np.where(gaps, 0.0, values).sum(axis=0) / seen
    scale = np.sqrt(np.where(gaps, 0.0, (values - centre) ** 2).sum(axis=0) / seen)
    scale[scale == 0.0] = 1.0  # a constant stays at zero
    standard = np.where(gaps, 0.0, (values - centre) / scale)
    holed = gaps.any(axis=1)
    whole = standard[~holed]
    sums, squares = whole.sum(axis=0), whole.T @ whole
    # Rows with the same gaps together, which share a factorisation.
    y, g = standard[holed], gaps[holed]
    order = np.lexsort(g.T)
    y, g = np.ascontiguousarray(y[order]), np.ascontiguousarray(g[order])
    new = np.ones(len(g), dtype=bool)
    new[1:] = (g[1:] != g[:-1]).any(axis=1)
    mean, cov = np.zeros(p), np.eye(p)
    for _ in range(_MAX_STEPS):
        precision = np.linalg.inv(cov + _RIDGE * np.eye(p))
        spread = _expect(y, g, new, mean, np.ascontiguousarray((precision + precision.T) / 2))
        next_mean = (sums + y.sum(axis=0)) / n
        next_cov = (squares + y.T @ y + spread) / n - np.outer(next_mean, next_mean)
        change = max(np.abs(next_mean - mean).max(), np.abs(next_cov - cov).max())
        mean, cov = next_mean, next_cov
        if change < _TOLERANCE:
            break
    return centre + scale * mean, cov * np.outer(scale, scale)


@njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _expect(
    y: np.ndarray, gaps: np.ndarray, new: np.ndarray, mean: np.ndarray, precision: np.ndarray
) -> np.ndarray:
    """Write to `y` the expected value of what is missing in each row, given the rest of it.

    Returns the sum over the rows of the covariance of what is missing. `new`
    marks the rows whose gaps are not those of the row before.
    """
    n, p = y.shape
    spread = np.zeros((p, p))
    holes = np.empty(p, np.int64)
    L = np.zeros((p, p))
    inverse = np.zeros((p, p))
    b = np.zeros((p, p))
    pull = np.empty(p)
    off = np.empty(p)
    m = 0
    for i in range(n):
        if new[i]:
            m = 0
            for v in range(p):
                if gaps[i, v]:
                    holes[m] = v
                    m += 1
            for a in range(m):
                for c in range(a + 1):
                    s = 0.0
                    for t in range(c):
                        s += L[a, t] * L[c, t]
                    s = precision[holes[a], holes[c]] - s
                    if a == c:
                        L[a, a] = np.sqrt(max(s, 1e-300))
                    else:
                        L[a, c] = s / L[c, c]
            # The inverse of the factor, in the rows of `b`, and then that of the block.
            for a in range(m):
                b[a, : a + 1] = 0.0
                b[a, a] = 1.0
                for t in range(a):
                    s = L[a, t]
                    for c in range(t + 1):
                        b[a, c] -= s * b[t, c]
                s = 1.0 / L[a, a]
                for c in range(a + 1):
                    b[a, c] *= s
            inverse[:m, :m] = 0.0
            for t in range(m):
                for a in range(t + 1):
                    s = b[t, a]
                    for c in range(t + 1):
                        inverse[a, c] += s * b[t, c]
        for v in range(p):
            off[v] = 0.0 if gaps[i, v] else y[i, v] - mean[v]
        for a in range(m):
            h = holes[a]
            s = 0.0
            for v in range(p):
                s -= precision[h, v] * off[v]
            pull[a] = s
        for a in range(m):
            s = mean[holes[a]]
            for c in range(m):
                s += inverse[a, c] * pull[c]
            for c in range(m):
                spread[holes[a], holes[c]] += inverse[a, c]
            y[i, holes[a]] = s
    return spread
