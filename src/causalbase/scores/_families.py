"""Local scores as the compiled searches read them: hash tables filled on demand.

A search kernel looks its families up in two tables: `singles`, the score of
one family, and `rows`, the scores of its extensions by one more parent. A
kernel that needs a family they lack describes it in a :class:`Need` and
returns; :meth:`FamilyTables.serve` scores it, and the kernel is called again.
Any score works this way, whatever language it is written in, and only its
families cost a call to Python. Sets of parents are bits in words of 64.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from numba import njit

from causalbase._numba import copy_to, helper
from causalbase.scores._family import FamilyScore
from causalbase.scores._interventional import AlwaysSet, InterventionalScore
from causalbase.scores.bge import BGeScore
from causalbase.scores.gaussian import GaussianBICScore

__all__ = [
    "FamilyTables",
    "Gaussian",
    "Need",
    "Scorer",
    "Table",
    "add_family",
    "find_family",
    "gaussian_of",
    "known_family",
    "make_table",
    "mask_of",
    "members",
    "nodes_of",
    "scorer_of",
    "tables_of",
    "widened",
]

ONE = np.uint64(1)


class Table(NamedTuple):
    """An open-addressing hash table from a family to a row of values."""

    keys: np.ndarray  # (capacity, words + 1), uint64: the node, then its parents
    slots: np.ndarray  # (power of two,), int64: a row plus one, 0 if free
    count: np.ndarray  # (1,), int64
    values: np.ndarray  # (capacity, width), NaN where not known


class Need(NamedTuple):
    """The families a kernel stopped for: ``node | mask``, and its extensions by `xs`."""

    node: np.ndarray  # (1,), int64
    single: np.ndarray  # (1,), bool: whether the family itself is wanted
    count: np.ndarray  # (1,), int64: how many of `xs`
    mask: np.ndarray  # (words,), uint64
    xs: np.ndarray  # (n,), int64


class Scorer(NamedTuple):
    """Where local scores come from.

    With matrices `M` the score is Gaussian, and a family of `y` with ``k``
    parents scores ``a[k] + b[k] log(max(s, floor[y])) + c log |M_PP|``
    (:mod:`causalbase.scores._gaussian_kernels`), with the matrix and the
    coefficients at ``which[y]``: there are several when the rows that count
    depend on the node, under interventions. Otherwise `singles` holds the
    score of a family, and `rows` those of its extensions by one more parent, by
    that parent, NaN where not yet known.

    What does not apply is None. A kernel that serves both takes `M` and `rows`
    as arguments of their own too: numba drops the branch of ``if arg is not None``
    for an argument that is None, so each search compiles only the kernels its
    score needs. Every kernel shares this class: numba takes a slow path, on
    every call, to tell two named tuples with one name and the same fields apart.
    """

    M: np.ndarray | None  # (parts, n, n)
    a: np.ndarray  # (parts, n)
    b: np.ndarray  # (parts, n)
    c: float
    floor: np.ndarray  # (n,)
    which: np.ndarray  # (n,), int64
    singles: Table | None
    rows: Table | None


@helper
def members(mask: np.ndarray, out: np.ndarray) -> int:
    """Write the nodes of `mask` to `out` in increasing order; return how many."""
    k = 0
    for w in range(mask.shape[0]):
        rest = mask[w]
        v = 64 * w
        while rest != 0:
            if rest & np.uint64(0xFF) == 0:
                rest >>= np.uint64(8)
                v += 8
                continue
            if rest & ONE != 0:
                out[k] = v
                k += 1
            rest >>= ONE
            v += 1
    return k


@helper
def _slot(keys: np.ndarray, slots: np.ndarray, node: int, mask: np.ndarray) -> int:
    """Return the slot of a family: the one that holds it, or the free one it would take."""
    h = np.uint64(node) * np.uint64(0x9E3779B97F4A7C15)
    for w in mask:
        h = (h ^ w) * np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(29)
    last = slots.shape[0] - 1
    at = np.int64(h & np.uint64(last))
    while slots[at] != 0:
        key = keys[slots[at] - 1]
        same = key[0] == np.uint64(node)
        for i in range(mask.shape[0]):
            same = same and key[i + 1] == mask[i]
        if same:
            break
        at = (at + 1) & last
    return at


@helper
def find_family(keys: np.ndarray, slots: np.ndarray, node: int, mask: np.ndarray) -> int:
    """Return the row of a family, or -1."""
    return slots[_slot(keys, slots, node, mask)] - 1


@njit(cache=True, nogil=True)
def add_family(table: Table, node: int, mask: np.ndarray) -> int:
    """Return the row of a family, added with NaN values if it is new; there must be room."""
    at = _slot(table.keys, table.slots, node, mask)
    if table.slots[at] == 0:
        row = table.count[0]
        table.count[0] = row + 1
        table.slots[at] = row + 1
        table.keys[row, 0] = np.uint64(node)
        copy_to(table.keys[row, 1:], mask)
        table.values[row] = np.nan
    return table.slots[at] - 1


@njit(cache=True, nogil=True)
def known_family(singles: Table, rows: Table, node: int, mask: np.ndarray) -> float:
    """Return the score of a family, or NaN if neither table has it.

    A family that `rows` has as an extension of another goes to `singles` too.
    """
    row = find_family(singles.keys, singles.slots, node, mask)
    if row >= 0:
        return singles.values[row, 0]
    keys, slots, values = rows.keys, rows.slots, rows.values
    for w in range(mask.shape[0]):
        rest = mask[w]
        v = 64 * w
        while rest != 0:
            if rest & ONE != 0:
                bit = ONE << np.uint64(v & 63)
                mask[w] ^= bit
                row = find_family(keys, slots, node, mask)
                mask[w] ^= bit
                if row >= 0 and not math.isnan(values[row, v]):
                    value = values[row, v]
                    if singles.count[0] < singles.keys.shape[0]:
                        singles.values[add_family(singles, node, mask), 0] = value
                    return value
            rest >>= ONE
            v += 1
    return math.nan


@njit(cache=True, nogil=True)
def _rehash(table: Table, wider: Table) -> None:
    for i in range(table.count[0]):
        add_family(wider, np.int64(table.keys[i, 0]), table.keys[i, 1:])
        copy_to(wider.values[i], table.values[i])


def make_table(capacity: int, words: int, width: int) -> Table:
    """Return an empty table with room for `capacity` families of `width` values."""
    return Table(
        np.zeros((capacity, words + 1), dtype=np.uint64),
        np.zeros(1 << (2 * capacity).bit_length(), dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        np.empty((capacity, width)),
    )


def widened(table: Table) -> Table:
    """Return `table` with room for half as many families again, each in the row it had."""
    capacity, width = table.values.shape
    wider = make_table(capacity + capacity // 2 + 1, table.keys.shape[1] - 1, width)
    _rehash(table, wider)
    return wider


def nodes_of(mask: np.ndarray) -> np.ndarray:
    """Return the nodes of a set of bits, in increasing order."""
    bits = np.unpackbits(mask.astype("<u8", copy=False).view(np.uint8), bitorder="little")
    return np.flatnonzero(bits).astype(np.int64)


def mask_of(nodes: Any, words: int) -> np.ndarray:
    """Return `nodes` as a set of bits in `words` words."""
    mask = np.zeros(words, dtype=np.uint64)
    for v in nodes:
        mask[v >> 6] |= np.uint64(1 << (v & 63))
    return mask


class FamilyTables:
    """The families of one score, scored once.

    Parameters
    ----------
    score : Score
        Anything with ``n_vars`` and ``local_score``; ``local_scores_with`` or
        ``local_scores_add`` is used for the extensions if it has one.
    rows : int, default=256
        Families there is room for at first.

    Attributes
    ----------
    singles, rows : Table
        The tables, replaced when they grow.
    need : Need
        Where a kernel writes what it lacks.
    limit : float
        Bytes the tables may hold. They are emptied before they pass it, but
        once at most between two calls to :meth:`advance`: a step of a search
        whose families do not fit goes over the limit instead of never ending.
    n_cleared : int
        Families dropped to keep within `limit`.
    """

    def __init__(self, score: Any, rows: int = 256) -> None:
        self.score = score
        self.n = n = int(score.n_vars)
        self.words = words = (n + 63) // 64
        self._start = rows
        self.singles = make_table(4 * rows, words, 1)
        self.rows = make_table(rows, words, n)
        self.need = Need(
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=np.bool_),
            np.zeros(1, dtype=np.int64),
            np.zeros(words, dtype=np.uint64),
            np.zeros(n, dtype=np.int64),
        )
        self.limit = math.inf
        self.n_cleared = 0
        self._cleared = False
        # The scores of a FamilyScore are read past its own cache, which would keep them twice.
        self._direct = (
            isinstance(score, FamilyScore)
            and type(score).local_score is FamilyScore.local_score
            and type(score).local_scores_with is FamilyScore.local_scores_with
        )
        self._batch = getattr(score, "local_scores_with", None) or getattr(
            score, "local_scores_add", None
        )

    @property
    def nbytes(self) -> int:
        """int: Bytes the tables hold."""
        return sum(a.nbytes for table in (self.singles, self.rows) for a in table)

    def _make_room(self) -> None:
        """Widen by half a table that is full, or empty both if that would pass the limit."""
        for name in ("singles", "rows"):
            table: Table = getattr(self, name)
            if int(table.count[0]) < table.keys.shape[0]:
                continue
            wide = self.nbytes + sum(a.nbytes for a in table) // 2 > self.limit
            if wide and not self._cleared:
                self._cleared = True
                self.n_cleared += int(self.singles.count[0]) + int(self.rows.count[0])
                self.singles = make_table(4 * self._start, self.words, 1)
                self.rows = make_table(self._start, self.words, self.n)
                return
            setattr(self, name, widened(table))

    def advance(self) -> None:
        """Note that the search has made a step, and needs no family from before."""
        self._cleared = False

    def _family(self, node: int, parents: np.ndarray) -> float:
        score = self.score
        if self._direct:
            value = float(score.compute_family(node, parents))
            return value + int(parents.size) * float(score._log_odds)
        return float(score.local_score(node, frozenset(parents.tolist())))

    def _extensions(self, node: int, parents: np.ndarray, xs: np.ndarray) -> np.ndarray:
        score = self.score
        if self._direct:
            return np.asarray(score._extensions_uncached(node, parents, xs), dtype=np.float64)
        base = frozenset(parents.tolist())
        if self._batch is None:
            return np.array([score.local_score(node, base | {x}) for x in xs.tolist()])
        return np.asarray(self._batch(node, base, xs), dtype=np.float64)

    def serve(self) -> None:
        """Score the families that `need` describes. NaN scores count as minus infinity."""
        need = self.need
        node, count = int(need.node[0]), int(need.count[0])
        parents = nodes_of(need.mask)
        self._make_room()
        if need.single[0]:
            value = self._family(node, parents)
            row = add_family(self.singles, node, need.mask)
            self.singles.values[row, 0] = -math.inf if value != value else value
        if count:
            xs = need.xs[:count].copy()
            values = self._extensions(node, parents, xs)
            row = add_family(self.rows, node, need.mask)
            self.rows.values[row, xs] = np.where(np.isnan(values), -math.inf, values)


def tables_of(score: Any) -> FamilyTables:
    """Return the tables of `score`: those it keeps, for a :class:`FamilyScore`, or new ones.

    Searches that share a score then share its families.
    """
    if not isinstance(score, FamilyScore):
        return FamilyTables(score)
    if score._tables is None:
        score._tables = FamilyTables(score)
    tables: FamilyTables = score._tables
    return tables


class Gaussian(NamedTuple):
    """The formula of a Gaussian score, as :class:`Scorer` describes it."""

    M: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: float
    floor: np.ndarray
    which: np.ndarray


def gaussian_of(score: Any) -> Gaussian | None:
    """Return the formula of `score`, or None if it is not a Gaussian score."""
    n = int(score.n_vars)
    parts, which = [score], np.zeros(n, dtype=np.int64)
    if type(score) is InterventionalScore:
        found: Gaussian | None = score._formula
        if found is not None:
            return found
        parts, which = score.parts, score.which
    # A subclass may score its families otherwise, so only these two have a formula.
    known = [type(part) in (GaussianBICScore, BGeScore) for part in parts]
    if not any(known) or any(
        not fits and type(part) is not AlwaysSet for part, fits in zip(parts, known, strict=True)
    ):
        return None
    if len(parts) == 1:
        matrix, a, b, c = parts[0]._exact_parts()
        M, a, b = matrix[np.newaxis], a[np.newaxis], b[np.newaxis]
    else:
        M = np.empty((len(parts), n, n))
        a, b = np.empty((len(parts), n)), np.zeros((len(parts), n))
        for i, part in enumerate(parts):
            if known[i]:
                matrix, a[i], b[i], c = part._exact_parts()
                M[i] = matrix
                part._matrix = M[i]  # so that it is kept once
            else:
                M[i] = np.eye(n)
                a[i] = np.arange(n) * (part._log_odds - part.cost)
    floor = np.array(
        [parts[i]._floor(v) if known[i] else 0.0 for v, i in enumerate(which)], dtype=np.float64
    )
    formula = Gaussian(
        np.ascontiguousarray(M), np.ascontiguousarray(a), np.ascontiguousarray(b), float(c), floor,
        which,
    )  # fmt: skip
    if score is not parts[0]:
        score._formula = formula
    return formula


def scorer_of(score: Any, tables: FamilyTables) -> Scorer:
    """Return where the kernels read `score`: its formula if Gaussian, `tables` otherwise."""
    formula = gaussian_of(score)
    if formula is not None:
        return Scorer(*formula, None, None)
    none, which = np.zeros((0, 0)), np.zeros(0, dtype=np.int64)
    return Scorer(None, none, none, 0.0, np.zeros(0), which, tables.singles, tables.rows)
