"""Compiled counting kernels behind the discrete scores.

The likelihood of a family is a sum over its cells, one term per non-zero count
``n_jk`` and one per non-zero ``n_j``. A family gets the same float whichever way
its rows were counted and whatever order its parents come in, so a family scored
as ``parents + [x]`` in a batch equals the same family scored alone, bit for bit:
every term is split in two parts, one a multiple of 2**-20 and the other of
2**-58, and the sums of either are exact, whatever their order.

The rows of every (configuration, child value) cell are a bitset of which only
the words that are not zero are kept. There are never more words than rows, and
far fewer when the cells are large. The cells of `parents` are found once, by
intersecting those of one parent after another, and an extension by `x` is
counted by intersecting them with the rows of each value of `x`. When `x` or a
parent takes so many values that this is more work than reading the rows, the
rows are counted one by one, into a table of every cell when there are few, into
one read back only where a row touched it when there are more, and
configuration by configuration when that does not fit the buffer either.

A term depends only on the count and on the prior, ``ess / q`` or
``ess / (q * r)``, so it is computed once and kept from call to call, for the
priors used last.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from llvmlite import ir
from numba import njit, prange, types
from numba.extending import intrinsic

from causalbase._numba import helper

__all__ = [
    "Work",
    "family_extensions",
    "family_extensions_parallel",
    "family_score",
    "likelihood",
    "make_work",
    "value_bits",
]

WORDS_PER_ROW = 2
"""Count an extension with bitsets when it takes at most this many words per row."""

COARSE, FINE = 2.0**20, 2.0**58
"""What the two parts of a term are multiples of, inverted."""

ONE = np.uint64(1)


class Work(NamedTuple):
    """Work arrays, kept between calls: the first five shared, the rest one row per chunk."""

    # The cells of a family, twice: those of some parents and those of one more.
    start: np.ndarray  # (2, n + 2), int64: where the words of each cell begin
    place: np.ndarray  # (2, n), uint64: the place of each word in the whole bitset
    bits: np.ndarray  # (2, n), uint64
    source: np.ndarray  # (2, n + 1), int64: the cell each cell is a part of
    size: np.ndarray  # (2, n + 1), int64: the rows of each cell
    table: np.ndarray  # (chunk, size), int32: where rows are counted, zeroed
    values: np.ndarray  # (chunk, 2, widest), int64: per value of `x`; the first zeroed
    counts: np.ndarray  # (chunk, 2, n + 2), int64: the counts n_jk and n_j of a family
    prior: np.ndarray  # (chunk, kept): the priors whose terms are kept, NaN if none
    turn: np.ndarray  # (chunk,), int64: how many have been replaced
    terms: np.ndarray  # (chunk, kept, counts, 2): the parts of the term of each count, or NaN


class Rows(NamedTuple):
    """The cell of a family that each row is in, to count the rows one by one."""

    n_groups: int  # the configurations of the parents seen
    n_cells: int  # those of parents and child seen, or 0 if `cell` numbers them all
    cell: np.ndarray  # (n,), int32: its number, or ``group * r + child`` if they are few
    group: np.ndarray  # (n,), int64
    # Unless the table holds the cells of every extension, the rows by configuration.
    perm: np.ndarray
    start: np.ndarray


class Shared(NamedTuple):
    """What the extensions of one family share."""

    at: int  # which of the two halves of the work arrays has the cells
    n_cells: int
    words: int  # those of the cells
    q: float  # the configurations of the parents, seen or not
    rows: Rows  # empty if every extension is counted with bitsets


def make_work(
    n_rows: int, cards: np.ndarray, chunks: int = 1, table_size: int | None = None
) -> Work:
    """Return the work arrays for `chunks` chunks.

    `table_size` is the size of the table rows are counted in. By default it
    holds the cells of any family of variables of some twenty values, unless
    that would take more than 16 MB.
    """
    n = n_rows
    if table_size is None:
        table_size = max(16 * n, min(48 * n, 2**22), 64)
    top = int(cards.max()) if len(cards) else 1
    wide = min(n + 2, 2**15)
    kept = min(max(4 * (2**17 // wide), 4), 64)
    kept = 1 << (kept.bit_length() - 1)
    return Work(
        np.zeros((2, n + 2), np.int64),
        np.zeros((2, n + 1), np.uint64),
        np.zeros((2, n + 1), np.uint64),
        np.zeros((2, n + 1), np.int64),
        np.zeros((2, n + 1), np.int64),
        np.zeros((chunks, table_size), np.int32),
        np.zeros((chunks, 2, top), np.int64),
        np.zeros((chunks, 2, n + 2), np.int64),
        np.full((chunks, kept), np.nan),
        np.zeros(chunks, np.int64),
        np.full((chunks, kept, wide, 2), np.nan),
    )


@intrinsic
def _popcount(typingctx, x):  # type: ignore[no-untyped-def]  # pragma: no cover - compiled
    def codegen(context, builder, signature, args):  # type: ignore[no-untyped-def]
        fn = builder.module.declare_intrinsic("llvm.ctpop", [ir.IntType(64)])
        return builder.call(fn, [args[0]])

    # Signed, since numba adds an int64 and a uint64 as floats.
    return types.int64(types.uint64), codegen


# The cells ----------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def value_bits(values: np.ndarray, cards: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bitset of the rows taking each value of each variable, and each variable's first row.

    Row ``offsets[v] + a`` of the result marks the rows where variable `v` takes value `a`.
    """
    n, n_vars = values.shape
    words = (n + 63) // 64
    offsets = np.zeros(n_vars + 1, np.int64)
    for v in range(n_vars):
        offsets[v + 1] = offsets[v] + cards[v]
    bits = np.zeros((offsets[n_vars], words), np.uint64)
    for v in range(n_vars):
        for i in range(n):
            bits[offsets[v] + values[i, v], i >> 6] |= ONE << np.uint64(i & 63)
    return bits, offsets


@helper
def _split(
    n_cells: int, start: np.ndarray, place: np.ndarray, bits: np.ndarray, rows: np.ndarray,
    out_start: np.ndarray, out_place: np.ndarray, out_bits: np.ndarray, out_source: np.ndarray,
    out_size: np.ndarray,
) -> int:  # fmt: skip
    """Split every cell by the values of a variable, whose bitsets are `rows`.

    Writes the cells that are not empty, in order; returns how many.
    """
    found = 0
    at = np.uint64(0)
    for cell in range(n_cells):
        for a in range(rows.shape[0]):
            row = rows[a]
            size = 0
            for w in range(start[cell], start[cell + 1]):
                w = np.uint64(w)  # not negative, which spares a check
                both = bits[w] & row[place[w]]
                out_place[at] = place[w]
                out_bits[at] = both
                at += np.uint64(both != 0)
                size += _popcount(both)  # type: ignore[call-arg]
            if size > 0:
                out_source[found] = cell
                out_size[found] = size
                found += 1
                out_start[found] = at
    return found


@njit(cache=True, nogil=True)
def _cells_by_bits(
    n: int, node: int, parents: np.ndarray, x_bits: np.ndarray, x_offsets: np.ndarray, work: Work
) -> tuple[int, int, int]:
    """Find the cells of a family.

    Returns where in `work` they are, how many there are, and of how many
    configurations, which are their ``source``.
    """
    start, place, bits, source, size = work.start, work.place, work.bits, work.source, work.size
    words = x_bits.shape[1]
    for w in range(words):
        place[0, w] = w
        bits[0, w] = ~np.uint64(0)
    if n & 63:
        bits[0, words - 1] = (ONE << np.uint64(n & 63)) - ONE
    start[0, 1] = words
    size[0, 0] = n
    now, n_cells = 0, np.int64(1)
    for v in parents:
        n_cells = _split(
            n_cells, start[now], place[now], bits[now], x_bits[x_offsets[v] : x_offsets[v + 1]],
            start[1 - now], place[1 - now], bits[1 - now], source[1 - now], size[1 - now],
        )  # fmt: skip
        now = 1 - now
    n_groups = n_cells
    n_cells = _split(
        n_cells, start[now], place[now], bits[now], x_bits[x_offsets[node] : x_offsets[node + 1]],
        start[1 - now], place[1 - now], bits[1 - now], source[1 - now], size[1 - now],
    )  # fmt: skip
    return 1 - now, n_cells, n_groups


@njit(cache=True, nogil=True)
def _groups(values: np.ndarray, cards: np.ndarray, parents: np.ndarray) -> tuple[np.ndarray, int]:
    """Return each row's configuration of `parents` as a dense label, and how many there are.

    Labels are numbered by first occurrence, one variable at a time, so no code
    ever exceeds ``n_rows * card``, however many configurations there are.
    """
    n = values.shape[0]
    g = np.zeros(n, np.int64)
    n_groups = 1
    for p in parents:
        cp = cards[p]
        column = values[:, p]
        ids = np.full(n_groups * cp, -1, np.int64)
        k = 0
        for i in range(n):
            key = g[i] * cp + column[i]
            v = ids[key]
            if v < 0:
                v = k
                ids[key] = v
                k += 1
            g[i] = v
        n_groups = k
    return g, n_groups


@njit(cache=True, nogil=True)
def _by_group(g: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Sort the rows by label (counting sort); return the permutation and each group's start."""
    start = np.zeros(n_groups + 1, np.int64)
    for i in range(g.shape[0]):
        start[g[i] + 1] += 1
    for k in range(n_groups):
        start[k + 1] += start[k]
    pos = start[:-1].copy()
    perm = np.empty(g.shape[0], np.int64)
    for i in range(g.shape[0]):
        perm[pos[g[i]]] = i
        pos[g[i]] += 1
    return perm, start


# The counts ---------------------------------------------------------------------------


@helper
def _count_bits(
    n_cells: int, start: np.ndarray, place: np.ndarray, bits: np.ndarray, source: np.ndarray,
    size: np.ndarray, rows: np.ndarray, per_value: np.ndarray, n_jk: np.ndarray, n_j: np.ndarray,
) -> tuple[int, int]:  # fmt: skip
    """Write the counts of the cells split by a variable whose bitsets are `rows`.

    The last value takes whatever rows of the cell the others left.
    """
    cx = rows.shape[0]
    some = configs = 0
    for cell in range(n_cells):
        rest = size[cell]
        for a in range(cx - 1):
            row = rows[a]
            c = 0
            for w in range(start[cell], start[cell + 1]):
                w = np.uint64(w)  # not negative, which spares a check
                c += _popcount(bits[w] & row[place[w]])  # type: ignore[call-arg]
            rest -= c
            per_value[a] += c
            n_jk[some] = c
            some += c > 0
        per_value[cx - 1] += rest
        n_jk[some] = rest
        some += rest > 0
        if cell + 1 == n_cells or source[cell + 1] != source[cell]:
            for a in range(cx):
                n_j[configs] = per_value[a]
                configs += per_value[a] > 0
                per_value[a] = 0
    return some, configs


@helper
def _rows_of(
    values: np.ndarray, cards: np.ndarray, node: int, parents: np.ndarray, widest: int, room: int
) -> Rows:
    """Return the cells of the rows, for extensions by variables of at most `widest` values.

    `room` is the size of the table they will be counted in.
    """
    n = values.shape[0]
    r = cards[node]
    child = values[:, node]
    group, n_groups = _groups(values, cards, parents)
    cell = np.empty(n, np.int32)
    perm = start = np.empty(0, np.int64)
    n_cells = np.int64(0)
    if n_groups * r * widest <= min(2 * n, room):
        for i in range(n):
            cell[i] = group[i] * r + child[i]
        return Rows(n_groups, n_cells, cell, group, perm, start)
    ids = np.full(n_groups * r, -1, np.int32)
    for i in range(n):
        key = group[i] * r + child[i]
        if ids[key] < 0:
            ids[key] = n_cells
            n_cells += 1
        cell[i] = ids[key]
    if (n_cells + n_groups) * widest > room:
        perm, start = _by_group(group, n_groups)
    return Rows(n_groups, n_cells, cell, group, perm, start)


@njit(cache=True, nogil=True)
def _count_rows(
    rows: Rows, child: np.ndarray, r: int, x_values: np.ndarray, cx: int, table: np.ndarray,
    per_value: np.ndarray, touched: np.ndarray, n_jk: np.ndarray, n_j: np.ndarray,
) -> tuple[int, int]:  # fmt: skip
    """Do as :func:`_count_bits` one row at a time.

    `table` and `per_value` must come in zeroed, and leave zeroed.
    """
    cell, group = rows.cell, rows.group
    some = configs = np.int64(0)
    wide = np.uint64(cx)  # unsigned, as every index below, which spares a check
    if rows.n_cells == 0:
        for i in range(cell.shape[0]):
            table[np.uint64(cell[i]) * wide + np.uint64(x_values[i])] += 1
        at = np.uint64(0)
        for _ in range(rows.n_groups):
            for _ in range(r):
                for a in range(cx):
                    c = table[at]
                    table[at] = 0
                    at += ONE
                    per_value[a] += c
                    n_jk[some] = c
                    some += c > 0
            for a in range(cx):
                n_j[configs] = per_value[a]
                configs += per_value[a] > 0
                per_value[a] = 0
        return some, configs
    if rows.perm.shape[0] == 0:
        # The cells, then the configurations. Those met are listed where their counts will go.
        base = np.uint64(rows.n_cells) * wide
        for i in range(cell.shape[0]):
            a_ = np.uint64(x_values[i])
            here = np.uint64(cell[i]) * wide + a_
            c = table[here]
            table[here] = c + 1
            n_jk[some] = here
            some += c == 0
            here = base + np.uint64(group[i]) * wide + a_
            c = table[here]
            table[here] = c + 1
            n_j[configs] = here
            configs += c == 0
        for counts, met in ((n_jk, some), (n_j, configs)):
            for i in range(met):
                here = np.uint64(counts[i])
                counts[i] = table[here]
                table[here] = 0
        return some, configs
    # The ``cx * r`` cells of one group at a time.
    small = np.zeros(cx * r, np.int64)
    cells_met = np.empty(cx * r, np.int64)
    for g in range(rows.n_groups):
        met = 0
        n_x = 0
        for t in range(rows.start[g], rows.start[g + 1]):
            i = rows.perm[t]
            a = np.int64(x_values[i])
            key = a * r + child[i]
            if small[key] == 0:
                cells_met[met] = key
                met += 1
            small[key] += 1
            if per_value[a] == 0:
                touched[n_x] = a
                n_x += 1
            per_value[a] += 1
        for t in range(met):
            n_jk[some] = small[cells_met[t]]
            some += 1
            small[cells_met[t]] = 0
        for t in range(n_x):
            n_j[configs] = per_value[touched[t]]
            configs += 1
            per_value[touched[t]] = 0
    return some, configs


# The likelihood -----------------------------------------------------------------------


@helper
def _terms(prior: np.ndarray, turn: np.ndarray, terms: np.ndarray, a: float) -> int:
    """Return the row of `terms` with those of the prior `a`, emptied if it is new.

    A prior has four rows it may take, chosen by its bits.
    """
    mantissa, exponent = math.frexp(a)
    h = np.int64(mantissa * 2.0**52)
    h ^= (h >> 21) ^ (h >> 42) ^ (exponent * 40503)
    first = 4 * (h & (prior.shape[0] // 4 - 1))
    for row in range(first, first + 4):
        if prior[row] == a:
            return row
    row = first + (turn[0] & 3)
    turn[0] += 1
    prior[row] = a
    for c in range(terms.shape[1]):
        terms[row, c, 0] = np.nan
    return row


@helper
def _sum(terms: np.ndarray, counts: np.ndarray, a: float) -> tuple[float, float]:
    """Return the two parts of the sum of the terms of `counts`.

    A term is ``log Gamma(a + c) - log Gamma(a)``, or ``c log c`` if `a` is 0,
    the maximised likelihood. Those of counts beyond `terms` are not kept.
    """
    coarse = fine = 0.0
    last = terms.shape[0] - 1
    for c in counts:
        at = min(c, last)
        if at == last or math.isnan(terms[at, 0]):
            term = c * math.log(c) if a == 0.0 else math.lgamma(a + c) - math.lgamma(a)
            terms[at, 0] = math.floor(term * COARSE) / COARSE
            terms[at, 1] = math.floor((term - terms[at, 0]) * FINE) / FINE
        coarse += terms[at, 0]
        fine += terms[at, 1]
    return coarse, fine


@helper
def likelihood(
    n_jk: np.ndarray, n_j: np.ndarray, q: float, r: int, ess: float, prior: np.ndarray,
    turn: np.ndarray, terms: np.ndarray,
) -> float:  # fmt: skip
    """Return the BDeu likelihood of the counts of a family, or the maximised one if `ess` is 0.

    A negative `ess` asks for BDs (Scutari 2016) with equivalent sample size
    ``-ess``: the prior is spread over the configurations seen in the data
    instead of all ``q``.
    """
    a = ess / q if ess >= 0.0 else -ess / max(n_j.shape[0], 1)
    row = _terms(prior, turn, terms, a / r)
    coarse, fine = _sum(terms[row], n_jk, a / r)
    row = _terms(prior, turn, terms, a)
    less, finer = _sum(terms[row], n_j, a)
    return (coarse - less) + (fine - finer)


# The scores ---------------------------------------------------------------------------


@helper
def _reading_rows(n: int, words: int, cards: np.ndarray, node: int, parents: np.ndarray) -> bool:
    """Return whether finding the cells of a family by its rows takes less than by bitsets."""
    by_bits = 0.0
    cells = 1.0
    for v in parents:
        by_bits += min(float(n), cells * words) * cards[v]
        cells *= cards[v]
    by_bits += min(float(n), cells * words) * cards[node]
    return by_bits > n * (2.0 * parents.shape[0] + 6.0)


@njit(cache=True, nogil=True)
def family_score(
    values: np.ndarray, cards: np.ndarray, node: int, parents: np.ndarray, ess: float,
    x_bits: np.ndarray, x_offsets: np.ndarray, work: Work,
) -> float:  # fmt: skip
    """Return the log likelihood of `node` given `parents`: BDeu, or the MLE when `ess` is 0.

    Parameters
    ----------
    values : np.ndarray
        Integer-coded data, shape ``(n_rows, n_vars)``, column-major so that
        each column is contiguous.
    cards : np.ndarray
        Cardinality of each variable, ``int64``.
    node : int
        The child.
    parents : np.ndarray
        The parents, ``int64``, in any order.
    ess : float
        Equivalent sample size; 0 gives the maximised likelihood.
    x_bits, x_offsets : np.ndarray
        What :func:`value_bits` returns; an empty `x_bits` to count rows always.
    work : Work
        What :func:`make_work` returns.
    """
    n = values.shape[0]
    r = cards[node]
    q = 1.0
    for v in parents:
        q *= cards[v]
    n_jk, n_j = work.counts[0, 0], work.counts[0, 1]
    if x_bits.shape[0] > 0 and not _reading_rows(n, x_bits.shape[1], cards, node, parents):
        at, some, configs = _cells_by_bits(n, node, parents, x_bits, x_offsets, work)
        n_jk = work.size[at]
        n_j[:configs] = 0
        for cell in range(some):
            n_j[work.source[at, cell]] += n_jk[cell]
    else:
        rows = _rows_of(values, cards, node, parents, 1, work.table.shape[1])
        some, configs = _count_rows(
            rows, values[:, node], r, np.zeros(n, values.dtype), 1, work.table[0],
            work.values[0, 0], work.values[0, 1], n_jk, n_j,
        )  # fmt: skip
    return likelihood(
        n_jk[:some], n_j[:configs], q, r, ess, work.prior[0], work.turn[:1], work.terms[0]
    )


@njit(cache=True, nogil=True)
def _shared(
    values: np.ndarray, cards: np.ndarray, node: int, parents: np.ndarray, extra: np.ndarray,
    x_bits: np.ndarray, x_offsets: np.ndarray, work: Work,
) -> Shared:  # fmt: skip
    """Find what the extensions of a family by each of `extra` share."""
    n = values.shape[0]
    q = 1.0
    for v in parents:
        q *= cards[v]
    widest = np.int64(1)
    for x in extra:
        widest = max(widest, cards[x])
    limit = n * WORDS_PER_ROW
    words = limit + 1
    at = 0
    n_cells = np.int64(0)
    if x_bits.shape[0] > 0 and not _reading_rows(n, x_bits.shape[1], cards, node, parents):
        at, n_cells, _ = _cells_by_bits(n, node, parents, x_bits, x_offsets, work)
        words = work.start[at, n_cells]
    # A variable of one value has no bitset to count, but its rows still have to be read.
    if words * max(widest - 1, 1) > limit:
        rows = _rows_of(values, cards, node, parents, widest, work.table.shape[1])
    else:
        none = np.empty(0, np.int64)
        rows = Rows(np.int64(0), np.int64(0), np.empty(0, np.int32), none, none, none)
    return Shared(at, n_cells, words, q, rows)


@njit(cache=True, nogil=True)
def _extend(
    values: np.ndarray, cards: np.ndarray, node: int, extra: np.ndarray, ess: float,
    x_bits: np.ndarray, x_offsets: np.ndarray, work: Work, shared: Shared, chunk: int,
    out: np.ndarray,
) -> None:  # fmt: skip
    """Score the extensions by each of `extra` into `out`, with the arrays of one chunk."""
    r = cards[node]
    child = values[:, node]
    at, n_cells, limit = shared.at, shared.n_cells, values.shape[0] * WORDS_PER_ROW
    start, place, bits = work.start[at], work.place[at], work.bits[at]
    source, size = work.source[at], work.size[at]
    n_jk, n_j = work.counts[chunk, 0], work.counts[chunk, 1]
    per_value, touched = work.values[chunk, 0], work.values[chunk, 1]
    prior, turn, terms = work.prior[chunk], work.turn[chunk : chunk + 1], work.terms[chunk]
    for k in range(extra.shape[0]):
        x = extra[k]
        cx = cards[x]
        if shared.words * max(cx - 1, 1) <= limit:
            some, configs = _count_bits(
                n_cells, start, place, bits, source, size, x_bits[x_offsets[x] : x_offsets[x + 1]],
                per_value, n_jk, n_j,
            )  # fmt: skip
        else:
            some, configs = _count_rows(
                shared.rows, child, r, values[:, x], cx, work.table[chunk], per_value, touched,
                n_jk, n_j,
            )  # fmt: skip
        out[k] = likelihood(n_jk[:some], n_j[:configs], shared.q * cx, r, ess, prior, turn, terms)


@njit(cache=True, nogil=True)
def family_extensions(
    values: np.ndarray, cards: np.ndarray, node: int, parents: np.ndarray, extra: np.ndarray,
    ess: float, x_bits: np.ndarray, x_offsets: np.ndarray, work: Work,
) -> np.ndarray:  # fmt: skip
    """Return :func:`family_score` of `node` given ``parents + [x]``, for each `x` in `extra`.

    Every value equals the one :func:`family_score` gives.
    """
    shared = _shared(values, cards, node, parents, extra, x_bits, x_offsets, work)
    out = np.empty(extra.shape[0])
    _extend(values, cards, node, extra, ess, x_bits, x_offsets, work, shared, 0, out)
    return out


@njit(cache=True, nogil=True, parallel=True)
def family_extensions_parallel(
    values: np.ndarray, cards: np.ndarray, node: int, parents: np.ndarray, extra: np.ndarray,
    ess: float, x_bits: np.ndarray, x_offsets: np.ndarray, work: Work,
) -> np.ndarray:  # fmt: skip
    """Do as :func:`family_extensions` in parallel, in as many chunks as `work` was made for.

    Apart, since starting the threads takes longer than most families do.
    """
    # Taken apart: numba fails to compile a parallel loop that takes this tuple whole.
    at, n_cells, words, q, rows = _shared(
        values, cards, node, parents, extra, x_bits, x_offsets, work
    )
    n_groups, n_seen, cell, group, perm, start = rows
    m = extra.shape[0]
    chunks = max(1, min(work.turn.shape[0], m))
    out = np.empty(m)
    for t in prange(chunks):
        by_row = Rows(n_groups, n_seen, cell, group, perm, start)
        shared = Shared(at, n_cells, words, q, by_row)
        low, high = t * m // chunks, (t + 1) * m // chunks
        _extend(
            values, cards, node, extra[low:high], ess, x_bits, x_offsets, work, shared, t,
            out[low:high],
        )  # fmt: skip
    return out
