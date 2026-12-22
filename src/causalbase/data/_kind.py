"""Warnings for data that look of the other kind than they are read as."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase._base import is_frame
from causalbase.data.continuous import ContinuousDataset, as_continuous
from causalbase.data.dataset import DiscreteDataset, as_discrete
from causalbase.data.mixed import MixedDataset, as_mixed

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["MISSING_HINT", "gaps_of", "read_categories", "read_mixed", "read_numbers"]

MISSING_HINT = "pass missing='em' to learn from the values that are there"
"""What to say to someone whose table has gaps."""

MOST_LEVELS = 20
"""Distinct real numbers a column may hold and still pass for categories."""

FEW_VALUES = 10
"""Distinct whole numbers up to which a column passes for codes."""


def gaps_of(X: Any) -> npt.NDArray[np.bool_] | None:
    """Return which values of a table are missing, or None if none is."""
    if isinstance(X, (DiscreteDataset, ContinuousDataset, MixedDataset)):
        return None
    if is_frame(X):
        gaps = X.isna().to_numpy()
    else:
        array = np.asarray(X)
        if array.ndim != 2 or array.dtype.kind not in "fO":
            return None
        if array.dtype.kind == "f":
            gaps = np.isnan(array)
        else:
            import pandas as pd

            gaps = pd.isna(array)
    return gaps if gaps.any() else None


def read_mixed(X: Any) -> MixedDataset:
    """Do :func:`as_mixed`."""
    return as_mixed(X)


def read_categories(X: Any) -> DiscreteDataset:
    """Do :func:`as_discrete`, and warn of columns of real numbers unless `X` is a dataset."""
    data = as_discrete(X)
    if isinstance(X, (DiscreteDataset, ContinuousDataset)):
        return data
    suspects = []
    for j in np.flatnonzero(data.cardinalities > MOST_LEVELS).tolist():
        column = X.iloc[:, j] if is_frame(X) else np.asarray(X)[:, j]
        if getattr(column.dtype, "kind", "O") == "f":
            values = np.asarray(column, dtype=np.float64)
            if not np.array_equal(values, np.round(values)):
                suspects.append(data.names[j])
    if suspects:
        shown = ", ".join(repr(name) for name in suspects[:5])
        more = f" and {len(suspects) - 5} more" if len(suspects) > 5 else ""
        warnings.warn(
            f"{shown}{more} hold real numbers, and every distinct one is read as a category; "
            "for continuous data use criterion='gaussian_bic' or 'bge', or test='fisherz', "
            "for both kinds together 'mixed_bic' or 'mixed', and otherwise discretize them first",
            UserWarning,
            stacklevel=4,
        )
    return data


def read_numbers(X: Any) -> ContinuousDataset:
    """Do :func:`as_continuous`, and warn if all is codes, unless `X` is a dataset."""
    data = as_continuous(X)
    if isinstance(X, (DiscreteDataset, ContinuousDataset)) or data.n_rows <= FEW_VALUES:
        return data
    for j in range(data.n_vars):
        column = data.values[:, j]
        head = column[:1000]  # enough to tell most columns of real numbers
        if not np.array_equal(head, np.round(head)) or np.unique(head).size > FEW_VALUES:
            return data
        if not np.array_equal(column, np.round(column)) or np.unique(column).size > FEW_VALUES:
            return data
    if data.n_vars:
        warnings.warn(
            "every column holds a few whole numbers only, and they are read as amounts; "
            "for categorical data use criterion='bdeu', or test='chisq'",
            UserWarning,
            stacklevel=4,
        )
    return data
