"""Reading which variables each row of the data intervened on."""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase._base import is_frame

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = ["groups_of", "read_interventions"]


def read_interventions(
    interventions: Any, n_rows: int, names: Sequence[str]
) -> npt.NDArray[np.bool_] | None:
    """Return at ``[row, v]`` whether the row intervened on `v`, or None if no row did on any.

    Parameters
    ----------
    interventions : array-like, pandas.DataFrame, sequence or None
        A matrix of booleans, or of zeros and ones, with a row per row of the
        data and a column per variable; a DataFrame needs only the columns of
        the variables intervened on. Or one entry per row: a variable, by name
        or by column, several of them, or None for a row without any.
    n_rows : int
        The rows of the data.
    names : sequence of str
        Its variables.
    """
    if interventions is None:
        return None
    n = len(names)
    out = np.zeros((n_rows, n), dtype=np.bool_)
    columns = np.arange(n)
    entries: Any = interventions
    if is_frame(interventions):
        columns = np.array([_index(c, names) for c in interventions.columns], dtype=np.int64)
        entries = interventions.to_numpy()
    elif hasattr(interventions, "to_numpy"):
        entries = interventions.to_numpy()
    if len(entries) != n_rows:
        raise ValueError(f"interventions has {len(entries)} rows and the data {n_rows}")
    if isinstance(entries, np.ndarray) and entries.ndim == 2:
        if entries.shape[1] != len(columns):
            raise ValueError(
                f"interventions has {entries.shape[1]} columns and the data {n} variables"
            )
        if not np.isin(entries, (0, 1)).all():
            raise ValueError("a matrix of interventions holds only True and False, or 0 and 1")
        out[:, columns] = entries.astype(np.bool_)
        return out if out.any() else None
    known: dict[Any, list[int]] = {}
    for row, entry in enumerate(entries):
        single = isinstance(entry, (str, Integral, np.bool_)) or entry is None or entry != entry
        key = entry if single else tuple(entry)
        found = known.get(key)
        if found is None:
            some = (() if key is None or key != key else (key,)) if single else key
            found = [_index(v, names) for v in some]
            if key == key:  # a NaN is not equal to itself, and would be stored every time
                known[key] = found
        out[row, found] = True
    return out if out.any() else None


def _index(variable: Any, names: Sequence[str]) -> int:
    if isinstance(variable, str):
        if variable in names:
            return list(names).index(variable)
    elif (
        isinstance(variable, Integral)
        and not isinstance(variable, bool)
        and 0 <= int(variable) < len(names)
    ):
        return int(variable)
    raise ValueError(
        f"interventions names {variable!r}, which is not a variable of the data: {list(names)}"
    )


def groups_of(rows: npt.NDArray[np.bool_]) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """Return the distinct rows of a matrix, and which of them each row is."""
    _, first, which = np.unique(
        np.packbits(rows, axis=1), axis=0, return_index=True, return_inverse=True
    )
    return rows[first], which.reshape(-1)
