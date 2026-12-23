"""Tables with missing values."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from causalbase._base import is_frame
from causalbase.data._kind import MISSING_HINT, gaps_of, read_categories, read_mixed, read_numbers
from causalbase.data.dataset import _as_frame

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from causalbase.data.continuous import ContinuousDataset
    from causalbase.data.dataset import DiscreteDataset
    from causalbase.data.mixed import MixedDataset

__all__ = ["MISSING", "Incomplete", "Kind", "Missing", "check_missing", "read", "read_incomplete"]

Kind = Literal["categories", "numbers", "mixed"]
"""What the columns of a table hold."""

Missing = Literal["error", "em"]
"""What an estimator does with missing values."""

MISSING: tuple[Missing, ...] = ("error", "em")

_READERS: dict[
    str,
    Callable[[Any], DiscreteDataset]
    | Callable[[Any], ContinuousDataset]
    | Callable[[Any], MixedDataset],
] = {
    "categories": read_categories,
    "numbers": read_numbers,
    "mixed": read_mixed,
}


def check_missing(missing: object) -> None:
    """Raise ValueError unless `missing` is one of :data:`MISSING`."""
    if missing not in MISSING:
        raise ValueError(f"missing must be one of {MISSING}, got {missing!r}")


class Incomplete:
    """A dataset with some of its values missing.

    Attributes
    ----------
    filled : DiscreteDataset, ContinuousDataset or MixedDataset
        The data, with some value of the column in place of each missing one.
    missing : ndarray of bool
        Which values are missing, of shape (n_rows, n_vars).
    """

    def __init__(
        self,
        filled: DiscreteDataset | ContinuousDataset | MixedDataset,
        missing: npt.NDArray[np.bool_],
    ) -> None:
        self.filled = filled
        self.missing = missing
        #: Moments by degree, since estimating them takes a while (causalbase.data._moments).
        self.known_moments: dict[int, Any] = {}

    @property
    def names(self) -> tuple[str, ...]:
        """Tuple of str: The names of the variables."""
        return self.filled.names

    @property
    def n_rows(self) -> int:
        """int: Number of rows."""
        return self.filled.n_rows

    @property
    def n_vars(self) -> int:
        """int: Number of variables."""
        return self.filled.n_vars

    def subset(self, rows: npt.NDArray[Any]) -> Incomplete:
        """Return some of the rows."""
        return Incomplete(self.filled.subset(rows), self.missing[rows])

    def pair_counts(self) -> npt.NDArray[np.int64]:
        """Return how many rows have both of each two variables."""
        seen = (~self.missing).astype(np.float64)
        return np.rint(seen.T @ seen).astype(np.int64)


def read_incomplete(
    X: Any, kind: Kind
) -> DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete:
    """Read `X` as the dataset of its `kind`, or as an :class:`Incomplete` if values are missing.

    Rows without any value are left out. The levels of a category are those
    seen, and whole numbers that pandas turned into real ones to make room for
    a NaN are read as whole again.
    """
    gaps = gaps_of(X)
    if gaps is None:
        return _READERS[kind](X)
    frame = _as_frame(X)
    if not is_frame(X):
        frame = frame.infer_objects()
    empty = np.flatnonzero(gaps.all(axis=0))
    if empty.size:
        raise ValueError(f"column {str(frame.columns[empty[0]])!r} has no values")
    kept, had_gaps = ~gaps.all(axis=1), gaps.any(axis=0)
    frame, gaps = frame.loc[kept].reset_index(drop=True), gaps[kept]
    columns = {}
    for j in range(frame.shape[1]):
        column = frame.iloc[:, j]
        seen = ~gaps[:, j]
        if not seen.all():
            column = column.where(seen, column[seen].iloc[0]).infer_objects()
        if kind == "categories" and had_gaps[j] and getattr(column.dtype, "kind", "O") == "f":
            whole = column.to_numpy(dtype=np.float64)
            if np.isfinite(whole).all() and np.array_equal(whole, np.rint(whole)):
                column = column.astype(np.int64)
        columns[j] = column
    names = list(frame.columns)
    filled = type(frame)(columns)
    filled.columns = names
    return Incomplete(_READERS[kind](filled), gaps)


def read(
    X: Any, kind: Kind, missing: Missing
) -> DiscreteDataset | ContinuousDataset | MixedDataset | Incomplete:
    """Read the table given to an estimator, refusing missing values unless told otherwise."""
    if isinstance(X, Incomplete):
        return X
    if missing == "em":
        return read_incomplete(X, kind)
    gaps = gaps_of(X)
    if gaps is not None:
        j = int(np.flatnonzero(gaps.any(axis=0))[0])
        name = str(X.columns[j]) if is_frame(X) else f"x{j}"
        raise ValueError(f"column {name!r} has missing values; {MISSING_HINT}")
    return _READERS[kind](X)
