"""Compiled kernels of the insertion local search (:mod:`causalbase.order.insertion`).

The parents of a node come from greedy climbs among its predecessors, and a
climb is a walk over states: a node and a set of parents. The moves that improve
a state do not depend on the order, only which of them are allowed does, so they
are found and sorted once per state. A step of a climb then takes the first
allowed move of a list, whatever the score, and answering for a node costs less
than finding out whether its answer could have changed.

A kernel that lacks a family returns ``MISS`` (:mod:`causalbase.scores._families`)
and one that lacks room for a state returns ``FULL``; both go on where they
stopped when they are called again.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from causalbase._numba import copy_to, helper, scan
from causalbase.knowledge import BEFORE, MAY, MUST
from causalbase.scores._families import (
    Need,
    Scorer,
    Table,
    add_family,
    find_family,
    known_family,
    members,
)

__all__ = ["DONE", "FULL", "MISS", "Scratch", "States", "Sweep", "make_scratch", "one_pass"]

DONE, MISS, FULL = np.int64(0), np.int64(-1), np.int64(-2)

EPS = 1e-9
"""The gain an insertion needs."""

PIVOT = 1e-10
"""Share of the variance of a variable below which it depends on the parents already in."""

ONE = np.uint64(1)

STAGE, POS, BEST_POS, ORIGIN = 0, 1, 2, 3
DIFF, BEST, HERE = 0, 1, 2
START, AHEAD, BEHIND = 0, 1, 2
"""The stages of a sweep: it has not begun, or it goes towards the front or the back."""


class States(NamedTuple):
    """The states visited so far. The moves of state ``s`` are ``first[s]`` to ``first[s + 1]``.

    A move is the parent it adds, or ``~x`` if it removes ``x``. They go from
    the best to the worst that improves the state, and end with the first that
    removes a parent, which is always allowed. Knowledge puts the parents it
    requires first, improve or not, and leaves out those it forbids.
    """

    table: Table  # the state of a family, and its score
    root: np.ndarray  # (n,), int64: the state of a node without parents, -1 if not visited
    first: np.ndarray  # (capacity + 1,), int64
    move: np.ndarray  # (room,), int64
    to: np.ndarray  # (room,), int64: the state it leads to, -1 if not visited
    codes: np.ndarray  # (n, n), uint8: Constraints.codes, or empty without knowledge


class Scratch(NamedTuple):
    """Work arrays. With a Gaussian score, those of the state ``held[0]``."""

    held: np.ndarray  # (2,), int64: a state, -1 if none, and its number of parents
    order: np.ndarray  # (n,), int64: its parents, as they were added
    T: np.ndarray  # (n, n): rows of the Cholesky factor of M, those parents first
    inverse: np.ndarray  # (n, n): the inverse of its triangle over the parents
    w: np.ndarray  # (n,): that inverse by M_Py
    pivot: np.ndarray  # (n,): the variance of each variable given the parents
    cross: np.ndarray  # (n,): its covariance with the node given the parents
    left: np.ndarray  # (2,): the variance of the node given them, and log |M_PP|
    fall: np.ndarray  # (n,): what the variance of the node loses with each variable
    least: np.ndarray  # (n,): the variance below which a variable depends on the parents
    G: np.ndarray  # (n,): the diagonal of M_PP^-1
    beta: np.ndarray  # (n,): M_PP^-1 M_Py
    value: np.ndarray  # (n,): the score after each move
    parents: np.ndarray  # (n,), int64
    mask: np.ndarray  # (words,), uint64
    skip: np.ndarray  # (n,), bool


class Sweep(NamedTuple):
    """An order, and how far a node has moved along it."""

    at: np.ndarray  # (4,), int64: STAGE, POS, BEST_POS, ORIGIN
    value: np.ndarray  # (3,): DIFF, BEST, HERE
    allowed: np.ndarray  # (n,), bool: the predecessors of the node where it is
    settled: np.ndarray  # (n,), bool: the nodes that found no better position in this order
    state: np.ndarray  # (n,), int64: where the best climb of each node ends, -1 if not known


def make_scratch(n: int, words: int, M: np.ndarray | None) -> Scratch:
    """Return the work arrays for `n` variables; `M` is None unless the score is Gaussian."""
    side = 0 if M is None else n
    return Scratch(
        np.full(2, -1, dtype=np.int64),
        np.zeros(n, dtype=np.int64),
        np.zeros((side, side)),
        np.zeros((side, side)),
        np.zeros(side),
        np.zeros(side),
        np.zeros(side),
        np.zeros(2),
        np.zeros(side),
        np.zeros(side),
        np.zeros(side),
        np.zeros(side),
        np.zeros(n),
        np.zeros(n, dtype=np.int64),
        np.zeros(words, dtype=np.uint64),
        np.zeros(n, dtype=np.bool_),
    )


@helper
def _flip(mask: np.ndarray, v: int) -> None:
    mask[v >> 6] ^= ONE << np.uint64(v & 63)


@helper
def _gaussian(a: float, b: float, c: float, floor: float, residual: float, log_det: float) -> float:
    value = a + b * math.log(max(residual, floor))
    if c != 0.0:
        value += c * log_det
    return value


@helper
def _hold(M: np.ndarray, y: int, ws: Scratch) -> None:
    """Hold `y` without parents."""
    for x in range(M.shape[0]):
        ws.pivot[x] = M[x, x]
        ws.cross[x] = M[y, x]
        ws.least[x] = PIVOT * M[x, x]
    ws.left[0], ws.left[1] = M[y, y], 0.0
    ws.held[1] = 0


@helper
def _push(M: np.ndarray, p: int, ws: Scratch) -> None:
    """Hold the same node with the parent `p` too.

    A parent that depends on the others changes nothing: its row stays zero.
    """
    T, inverse, pivot, cross, w, order = ws.T, ws.inverse, ws.pivot, ws.cross, ws.w, ws.order
    n, k = M.shape[0], ws.held[1]
    row, source = T[k], M[p]
    order[k], ws.held[1] = p, k + 1
    if pivot[p] <= ws.least[p]:
        row[:] = 0.0
        inverse[k, k] = w[k] = 0.0
        return
    for x in range(n):
        row[x] = source[x]
    for j in range(k):
        above = T[j]
        factor = above[p]
        if factor != 0.0:
            for x in range(n):
                row[x] -= factor * above[x]
    scale = 1.0 / math.sqrt(pivot[p])
    ws.left[1] += math.log(pivot[p])
    c = cross[p] * scale
    for x in range(n):
        row[x] *= scale
        pivot[x] -= row[x] * row[x]
        cross[x] -= row[x] * c
    w[k] = c
    ws.left[0] -= c * c
    below = inverse[k]
    below[:k] = 0.0
    for r in range(k):
        factor = T[r, p] * scale
        above = inverse[r]
        for j in range(r + 1):
            below[j] -= factor * above[j]
    below[k] = scale


@scan
def _falls(cross: np.ndarray, pivot: np.ndarray, out: np.ndarray) -> None:
    for x in range(out.shape[0]):
        out[x] = cross[x] * cross[x] / pivot[x]


@helper
def _values_gaussian(sc: Scorer, y: int, ws: Scratch) -> float:
    """Return the score of `y` with the parents held, and write those one move away.

    Minus infinity stands for a score that is no better.
    """
    part = sc.which[y]
    by_size, slope = sc.a[part], sc.b[part]
    c, floor, least = sc.c, sc.floor[y], ws.least
    pivot, value, fall, order, inverse, w = ws.pivot, ws.value, ws.fall, ws.order, ws.inverse, ws.w
    n, k = value.shape[0], ws.held[1]
    residual, log_det = ws.left[0], ws.left[1]
    here = _gaussian(by_size[k], slope[k], c, floor, residual, log_det)
    _falls(ws.cross, pivot, fall)
    a, b = by_size[min(k + 1, n - 1)], slope[min(k + 1, n - 1)]
    # Without the determinant, one more parent helps from some fall of the residual on.
    enough = -math.inf
    if c == 0.0 and b < 0.0:
        enough = residual - math.exp((here - a) / b) - 1e-9 * residual
    for x in range(n):
        value[x] = -math.inf
        lost, det = 0.0, log_det
        if pivot[x] > least[x]:
            lost = fall[x]
            if c != 0.0:
                det += math.log(pivot[x])
        if lost >= enough and x != y:
            value[x] = _gaussian(a, b, c, floor, residual - lost, det)
    whole = True
    for i in range(k):
        value[order[i]] = -math.inf
        whole = whole and inverse[i, i] > 0.0
    if whole and k > 1:
        # With G = M_PP^-1 and beta = G M_Py, losing parent i raises the residual by
        # beta_i^2 / G_ii and log |M_PP| by log G_ii.
        a, b = by_size[k - 1], slope[k - 1]
        G, beta = ws.G, ws.beta
        for i in range(k):
            G[i] = beta[i] = 0.0
        for r in range(k):
            row, along = inverse[r], w[r]
            for i in range(r + 1):
                G[i] += row[i] * row[i]
                beta[i] += row[i] * along
        for i in range(k):
            gained = beta[i] * beta[i] / G[i]
            det = log_det + math.log(G[i]) if c != 0.0 else 0.0
            value[order[i]] = _gaussian(a, b, c, floor, residual + gained, det)
    return here


@helper
def _values_table(singles: Table, rows: Table, need: Need, y: int, k: int, ws: Scratch) -> float:
    """Do as :func:`_values_gaussian` with the scores of the tables, NaN if one is missing.

    Every extension of the state is asked for at once.
    """
    mask, parents, value = ws.mask, ws.parents, ws.value
    here = known_family(singles, rows, y, mask)
    need.node[0], need.single[0], need.count[0] = y, True, 0
    copy_to(need.mask, mask)
    if math.isnan(here):
        return math.nan
    if k > 1:
        for i in range(k):
            _flip(mask, parents[i])
            value[parents[i]] = known_family(singles, rows, y, mask)
            copy_to(need.mask, mask)
            _flip(mask, parents[i])
            if math.isnan(value[parents[i]]):
                return math.nan
    row = find_family(rows.keys, rows.slots, y, mask)
    count = i = 0
    for x in range(value.shape[0]):
        if i < k and parents[i] == x:
            i += 1
        elif x != y:
            value[x] = rows.values[row, x] if row >= 0 else math.nan
            if math.isnan(value[x]):
                need.xs[count] = x
                count += 1
    if count > 0:
        need.single[0], need.count[0] = False, count
        copy_to(need.mask, mask)
        return math.nan
    return here


@helper
def _sort(move: np.ndarray, value: np.ndarray) -> None:
    """Sort nodes from the highest value to the lowest, and equal ones by number."""
    n = move.shape[0]
    gap = 1
    while gap < n // 3:
        gap = 3 * gap + 1
    while gap > 0:
        for i in range(gap, n):
            x = move[i]
            j = i
            while j >= gap:
                u = move[j - gap]
                if value[u] > value[x] or (value[u] == value[x] and u < x):
                    break
                move[j] = u
                j -= gap
            move[j] = x
        gap //= 3


@njit(cache=True, nogil=True)
def _state(
    sc: Scorer, M: np.ndarray | None, rows: Table | None, st: States, need: Need, ws: Scratch,
    y: int, before: int, x: int,
) -> int:  # fmt: skip
    """Return the state of `y` with the parents in ``ws.mask``, visited now if it was not.

    It adds `x` to the state `before`, unless `x` is negative.
    """
    table, mask = st.table, ws.mask
    s = find_family(table.keys, table.slots, y, mask)
    if s >= 0:
        return s
    n = ws.value.shape[0]
    s = table.count[0]
    begin = st.first[s]
    if s == table.keys.shape[0] or begin + n > st.move.shape[0]:
        return FULL
    k = members(mask, ws.parents)
    here = math.nan
    if M is not None:
        matrix = M[sc.which[y]]
        if x >= 0 and ws.held[0] == before:
            _push(matrix, x, ws)
        else:
            _hold(matrix, y, ws)
            for i in range(k):
                _push(matrix, ws.parents[i], ws)
        ws.held[0] = s
        here = _values_gaussian(sc, y, ws)
    if rows is not None:
        here = _values_table(sc.singles, rows, need, y, k, ws)
        if math.isnan(here):
            return MISS
    value, parents = ws.value, ws.parents
    # Without its only parent a node is back at a state that was worse.
    limit = here
    leaves = np.int64(-1)
    codes = st.codes
    ruled = codes.shape[0] > 0
    if k > 1:
        for i in range(k):
            u = parents[i]
            if value[u] > limit and not (ruled and codes[u, y] & MUST):
                limit, leaves = value[u], u
    end = begin
    i = 0
    if ruled:
        for u in range(n):
            if codes[u, y] & MUST and not (mask[u >> 6] >> np.uint64(u & 63)) & ONE:
                st.move[end] = u
                end += 1
    known = end
    for u in range(n):
        if i < k and parents[i] == u:
            i += 1
        elif ruled and (codes[u, y] & MUST or not codes[u, y] & MAY):
            continue
        elif u != y and (value[u] > limit or (value[u] == limit and u < leaves)):
            st.move[end] = u
            end += 1
    _sort(st.move[known:end], value)
    if leaves >= 0:
        st.move[end] = ~leaves
        end += 1
    for e in range(begin, end):
        st.to[e] = -1
    table.values[add_family(table, y, mask), 0] = here
    st.first[s + 1] = end
    return s


@helper
def _answer(
    sc: Scorer, st: States, y: int, allowed: np.ndarray, climbs: int, max_steps: int, need: Need,
    ws: Scratch,
) -> int:  # fmt: skip
    """Return the state where the best climb of `y` among its predecessors `allowed` ends.

    Each climb after the first leaves out the first parent of those before it, of
    those it is free to.
    """
    skip, codes = ws.skip, st.codes
    ruled = codes.shape[0] > 0
    first, move, to, score = st.first, st.move, st.to, st.table.values
    if st.root[y] < 0:
        ws.mask[:] = 0
        s = _state(sc, sc.M, sc.rows, st, need, ws, y, -1, -1)
        if s < 0:
            return s
        st.root[y] = s
    best = np.int64(-1)
    n_skipped = 0
    for _ in range(climbs):
        s = st.root[y]
        steps = 0
        skipped = np.int64(-1)
        while steps < max_steps:
            e, end = first[s], first[s + 1]
            while e < end and move[e] >= 0 and (not allowed[move[e]] or skip[move[e]]):
                e += 1
            if e == end:
                break
            x = move[e]
            if to[e] < 0:
                copy_to(ws.mask, st.table.keys[s, 1:])
                _flip(ws.mask, max(x, ~x))
                reached = _state(sc, sc.M, sc.rows, st, need, ws, y, s, x)
                if reached < 0:
                    best, n_skipped = reached, -1
                    break
                to[e] = reached
            s = to[e]
            if skipped < 0 and not (ruled and codes[x, y] & MUST):
                skipped = x
            steps += 1
        if n_skipped < 0:
            break
        if best < 0 or score[s, 0] > score[best, 0]:
            best = s
        if skipped < 0:
            break
        skip[skipped] = True
        n_skipped = 1
    if n_skipped != 0:
        skip[:] = False
    return best


@helper
def _fit(
    sc: Scorer, st: States, order: np.ndarray, climbs: int, max_steps: int, need: Need,
    ws: Scratch, sweep: Sweep,
) -> int:  # fmt: skip
    """Answer for the nodes of `order` whose state is not known."""
    allowed = sweep.allowed
    allowed[:] = False
    for y in order:
        if sweep.state[y] < 0:
            s = _answer(sc, st, y, allowed, climbs, max_steps, need, ws)
            if s < 0:
                return s
            sweep.state[y] = s
        allowed[y] = True
    return DONE


@helper
def _reinsert(
    sc: Scorer, st: States, order: np.ndarray, v: int, climbs: int, max_steps: int, need: Need,
    ws: Scratch, sweep: Sweep,
) -> int:  # fmt: skip
    """Move `v` to the position of `order` that scores best; ``sweep.value[BEST]`` is the gain.

    Until it returns DONE nothing has moved, and `sweep` says where the next call
    goes on.
    """
    n = order.shape[0]
    at, value, allowed, state = sweep.at, sweep.value, sweep.allowed, sweep.state
    score, codes = st.table.values, st.codes
    if at[STAGE] == START:
        start = 0
        while order[start] != v:
            start += 1
        at[STAGE], at[POS], at[BEST_POS], at[ORIGIN] = AHEAD, start, start, start
        value[DIFF], value[BEST], value[HERE] = 0.0, 0.0, score[state[v], 0]
        for pos in range(n):
            allowed[order[pos]] = pos < start
    start = at[ORIGIN]
    while at[STAGE] != START:
        # Towards the front v loses each node it passes, which gains v; then the reverse.
        back = at[STAGE] == BEHIND
        end, step = (n - 1, 1) if back else (0, -1)
        while at[POS] != end:
            pos = at[POS] + step
            z = order[pos]
            if codes.shape[0] > 0 and (codes[v, z] if back else codes[z, v]) & BEFORE:
                break
            allowed[z] = back
            mine = _answer(sc, st, v, allowed, climbs, max_steps, need, ws)
            if mine < 0:
                return mine
            allowed[z], allowed[v] = False, not back
            other = _answer(sc, st, z, allowed, climbs, max_steps, need, ws)
            allowed[z], allowed[v] = back, False
            if other < 0:
                return other
            here = score[mine, 0]
            value[DIFF] += (here - value[HERE]) + (score[other, 0] - score[state[z], 0])
            value[HERE] = here
            if value[DIFF] > value[BEST] + EPS:
                value[BEST], at[BEST_POS] = value[DIFF], pos
            at[POS] = pos
        for pos in range(start):
            allowed[order[pos]] = True
        value[DIFF], value[HERE] = 0.0, score[state[v], 0]
        at[POS] = start
        at[STAGE] = START if back else BEHIND
    end = at[BEST_POS]
    if end != start:
        step = 1 if end > start else -1
        for pos in range(start, end, step):
            order[pos] = order[pos + step]
            state[order[pos]] = -1
        order[end] = v
        state[v] = -1
    return DONE


@njit(cache=True, nogil=True)
def one_pass(
    sc: Scorer, st: States, order: np.ndarray, visit: np.ndarray, at: np.ndarray, stop: int,
    climbs: int, max_steps: int, need: Need, ws: Scratch, sweep: Sweep,
) -> int:  # fmt: skip
    """Reinsert the variables of `visit` from ``at[0]`` to `stop`, one after the other.

    ``at[0]`` moves on and ``at[1]`` counts the variables that moved.
    """
    settled = sweep.settled
    while True:
        if sweep.at[STAGE] == START:
            status = _fit(sc, st, order, climbs, max_steps, need, ws, sweep)
            if status != DONE:
                return status
        if at[0] >= stop:
            return DONE
        v = visit[at[0]]
        if not settled[v]:
            status = _reinsert(sc, st, order, v, climbs, max_steps, need, ws, sweep)
            if status != DONE:
                return status
            if sweep.at[BEST_POS] != sweep.at[ORIGIN]:
                at[1] += 1
                settled[:] = False
            else:
                settled[v] = True
        at[0] += 1
