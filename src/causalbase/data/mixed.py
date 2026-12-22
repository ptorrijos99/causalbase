"""Fully observed data whose columns are some amounts and some categories."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase._base import is_frame
from causalbase.data.continuous import ContinuousDataset
from causalbase.data.dataset import DiscreteDataset, _as_frame, _check_unique_names

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    import numpy.typing as npt
    import pandas as pd

__all__ = ["MixedDataset", "as_mixed"]


class MixedDataset:
    """A fully observed dataset in which each variable is an amount or a category.

    :func:`as_mixed` and :meth:`from_pandas` build it from a table, by the
    type of each column.

    Parameters
    ----------
    values : array-like of shape (n_rows, n_vars)
        The amounts, and for a categorical variable the code of each row's
        level, an index into its `categories`.
    names : sequence of str
        Variable names.
    categories : sequence of (sequence of str) or None
        The levels of each variable; None for an amount.

    Attributes
    ----------
    values : ndarray of float
    names : tuple of str
    categories : tuple of (tuple of str) or None
    discrete : ndarray of bool
        Which variables are categorical.

    Raises
    ------
    ValueError
        If the lengths do not match, two variables share a name, an amount is
        NaN or infinite, or a code has no level.

    Examples
    --------
    >>> import pandas as pd
    >>> from causalbase.data import as_mixed
    >>> as_mixed(pd.DataFrame({"age": [30, 41, 25], "sex": ["m", "f", "f"]}))
    MixedDataset(n_rows=3, n_vars=2, discrete=['sex'])
    """

    values: npt.NDArray[np.float64]
    names: tuple[str, ...]
    categories: tuple[tuple[str, ...] | None, ...]

    def __init__(
        self,
        values: npt.ArrayLike,
        names: Sequence[str],
        categories: Sequence[Sequence[str] | None],
    ) -> None:
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f"values must be 2-D (n_rows, n_vars), got shape {array.shape}")
        n_vars = array.shape[1]
        for what, given in (("names", names), ("categories", categories)):
            if len(given) != n_vars:
                raise ValueError(f"{what} must have {n_vars} entries, got {len(given)}")
        _check_unique_names(names)
        for j, levels in enumerate(categories):
            column = array[:, j]
            if levels is None:
                if not np.isfinite(column).all():
                    raise ValueError(f"column {names[j]!r} has missing or infinite values")
            elif not np.isin(column, np.arange(len(levels))).all():
                raise ValueError(
                    f"column {names[j]!r} has a code that is not one of its {len(levels)} levels"
                )
        self.values = np.asfortranarray(array)
        self.names = tuple(names)
        self.categories = tuple(None if c is None else tuple(c) for c in categories)

    @property
    def n_rows(self) -> int:
        """int: Number of rows (observations) in the dataset."""
        return int(self.values.shape[0])

    @property
    def n_vars(self) -> int:
        """int: Number of variables (columns) in the dataset."""
        return int(self.values.shape[1])

    @property
    def discrete(self) -> npt.NDArray[np.bool_]:
        """numpy.ndarray of bool: Which variables are categorical."""
        return np.array([levels is not None for levels in self.categories], dtype=bool)

    def subset(self, rows: npt.NDArray[np.integer[Any]] | npt.NDArray[np.bool_]) -> MixedDataset:
        """Return some of the rows, over the same variables and levels.

        Parameters
        ----------
        rows : ndarray
            Row indices, or a boolean mask of length `n_rows`.

        Returns
        -------
        MixedDataset
        """
        part: MixedDataset = object.__new__(MixedDataset)
        part.values = np.asfortranarray(self.values[np.asarray(rows)])
        part.names, part.categories = self.names, self.categories
        return part

    @classmethod
    def from_pandas(
        cls,
        df: pd.DataFrame,
        discrete: Collection[str] = (),
        categories: Sequence[Sequence[str] | None] | None = None,
    ) -> MixedDataset:
        """Build a dataset from a DataFrame, by the type of each column.

        Columns of numbers are amounts; text, booleans and pandas categories
        are categories, whose levels are the distinct values as text, sorted.

        Parameters
        ----------
        df : pandas.DataFrame
            One column per variable, one row per observation.
        discrete : collection of str, optional
            Columns of numbers that are categories too, such as codes. The same
            as ``df.astype({"column": "category"})``.
        categories : sequence of (sequence of str) or None, optional
            The levels of each column and None for the amounts, as another
            dataset has them; the types are then not looked at.

        Returns
        -------
        MixedDataset

        Raises
        ------
        ValueError
            If a column has missing values, holds dates, or has a value outside
            its `categories`, or `discrete` names no column.
        """
        import pandas as pd

        names = [str(c) for c in df.columns]
        _check_unique_names(names)
        unknown = [name for name in discrete if str(name) not in names]
        if unknown:
            raise ValueError(f"discrete names no column of the table: {unknown}")
        declared = {str(name) for name in discrete}
        values = np.empty((len(df), len(names)))
        levels: list[tuple[str, ...] | None] = []
        for j, name in enumerate(names):
            column = df.iloc[:, j]
            if categories is None:
                number = pd.api.types.is_numeric_dtype(column) and not (
                    pd.api.types.is_bool_dtype(column) or name in declared
                )
            else:
                number = categories[j] is None
            if number:
                try:
                    values[:, j] = column.to_numpy(dtype=np.float64, na_value=np.nan)
                except (TypeError, ValueError):
                    raise ValueError(f"column {name!r} is not numeric") from None
                levels.append(None)
                continue
            if pd.api.types.is_datetime64_any_dtype(column):
                raise ValueError(
                    f"column {name!r} holds dates; turn them into numbers, such as days "
                    "since the first one, or into text"
                )
            known = None if categories is None else [categories[j] or ()]
            coded = DiscreteDataset.from_pandas(column.to_frame(name), known)
            values[:, j] = coded.values[:, 0]
            levels.append(coded.categories[0])
        return cls(values, names, levels)

    def to_pandas(self) -> pd.DataFrame:
        """Return the data as a DataFrame, the categories by their labels."""
        import pandas as pd

        columns: dict[str, Any] = {}
        for j, (name, levels) in enumerate(zip(self.names, self.categories, strict=True)):
            column = self.values[:, j]
            columns[name] = (
                column
                if levels is None
                else np.asarray(levels, dtype=object)[column.astype(np.int64)]
            )
        return pd.DataFrame(columns)

    def __repr__(self) -> str:
        discrete = [n for n, c in zip(self.names, self.categories, strict=True) if c is not None]
        return f"MixedDataset(n_rows={self.n_rows}, n_vars={self.n_vars}, discrete={discrete!r})"


def as_mixed(
    X: MixedDataset | DiscreteDataset | ContinuousDataset | pd.DataFrame | npt.ArrayLike,
    categories: Sequence[Sequence[str] | None] | None = None,
) -> MixedDataset:
    """Return `X` as a :class:`MixedDataset`, by the type of each column.

    Parameters
    ----------
    X : MixedDataset, DiscreteDataset, ContinuousDataset, pandas.DataFrame or array-like
        Of shape (n_rows, n_vars). Numbers are amounts, and everything else is
        categories; see :meth:`MixedDataset.from_pandas`. Array columns are
        named ``x0, x1, ...``.
    categories : sequence of (sequence of str) or None, optional
        The levels to encode each column with, and None for the amounts, to
        match another dataset.

    Returns
    -------
    MixedDataset

    Examples
    --------
    >>> import pandas as pd
    >>> from causalbase.data import as_mixed
    >>> table = pd.DataFrame({"age": [31, 47, 52], "sex": ["F", "M", "F"]})
    >>> data = as_mixed(table)
    >>> data.categories  # None for an amount
    (None, ('F', 'M'))
    """
    if categories is None:
        if isinstance(X, MixedDataset):
            return X
        if isinstance(X, ContinuousDataset):
            return MixedDataset(X.values, X.names, [None] * X.n_vars)
        if isinstance(X, DiscreteDataset):
            return MixedDataset(X.values, X.names, X.categories)
    elif isinstance(X, MixedDataset):
        if X.categories == tuple(None if c is None else tuple(c) for c in categories):
            return X
        X = X.to_pandas()
    elif isinstance(X, DiscreteDataset):
        X = X.to_pandas()
    elif isinstance(X, ContinuousDataset):
        X = MixedDataset(X.values, X.names, [None] * X.n_vars).to_pandas()
    frame = _as_frame(X)
    if not is_frame(X):
        frame = frame.infer_objects()
    return MixedDataset.from_pandas(frame, categories=categories)
