"""Orienting a PAG: the rules of Zhang (2008) that apply without selection bias.

A graph is the matrix `M` of its marks: ``M[u, v]`` is the mark at `v` of the
edge between `u` and `v`, and 0 without an edge. ``nbr[v, : deg[v]]`` are the
nodes adjacent to `v`. An edge with a tail always has an arrowhead at its
other end, for nothing is conditioned on.
"""

from __future__ import annotations

import numpy as np
from numba import njit

__all__ = ["ARROW", "CIRCLE", "TAIL", "latent_projection", "neighbours", "orient", "possible_sets"]

CIRCLE, ARROW, TAIL = 1, 2, 3


@njit(cache=True, nogil=True)
def neighbours(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the lists of adjacent nodes, in increasing order, and their lengths."""
    n = M.shape[0]
    deg = np.zeros(n, np.int64)
    for u in range(n):
        for v in range(n):
            if M[u, v] != 0:
                deg[u] += 1
    nbr = np.zeros((n, deg.max() if n else 0), np.int64)
    for u in range(n):
        k = 0
        for v in range(n):
            if M[u, v] != 0:
                nbr[u, k] = v
                k += 1
    return nbr, deg


@njit(cache=True, nogil=True)
def _reaches(
    M: np.ndarray, nbr: np.ndarray, deg: np.ndarray, source: int, target: int, stack: np.ndarray
) -> bool:
    """Return whether a directed path leads from `source` to `target`."""
    seen = np.zeros(M.shape[0], np.bool_)
    seen[source] = True
    stack[0] = source
    top = 1
    while top:
        top -= 1
        u = stack[top]
        for k in range(deg[u]):
            v = nbr[u, k]
            if M[v, u] == TAIL and not seen[v]:
                if v == target:
                    return True
                seen[v] = True
                stack[top] = v
                top += 1
    return False


@njit(cache=True, nogil=True)
def _cause(
    M: np.ndarray, nbr: np.ndarray, deg: np.ndarray, u: int, v: int, stack: np.ndarray
) -> bool:
    """Make the edge ``u -> v``, unless it closes a directed cycle; return whether it did."""
    if _reaches(M, nbr, deg, v, u, stack):
        return False
    M[v, u] = TAIL
    M[u, v] = ARROW
    return True


@njit(cache=True, nogil=True)
def _colliders(
    M: np.ndarray, nbr: np.ndarray, deg: np.ndarray, where: np.ndarray, lists: np.ndarray,
    start: np.ndarray, truth: np.ndarray,
) -> None:  # fmt: skip
    """R0: ``a *-o b o-* c`` with `a` and `c` apart is a collider if `b` never separates them."""
    for b in range(M.shape[0]):
        for i in range(deg[b]):
            a = nbr[b, i]
            for j in range(i + 1, deg[b]):
                c = nbr[b, j]
                if M[a, c] == 0 and _collides(where, lists, start, truth, a, a, b, c):
                    M[a, b] = ARROW
                    M[c, b] = ARROW


@njit(cache=True, nogil=True)
def _collides(
    where: np.ndarray, lists: np.ndarray, start: np.ndarray, truth: np.ndarray,
    d: int, a: int, b: int, c: int,
) -> bool:  # fmt: skip
    """Return whether `b` is a collider between `a` and `c`, which settles `d` and `c` apart.

    By the marks of `truth` if there are any, and otherwise by whether `b` is in
    a set that separates `d` from `c`. A pair without one tells nothing, and
    counts as no collider.
    """
    if truth.shape[0]:
        return bool(truth[a, b] == ARROW and truth[c, b] == ARROW)
    k = where[d, c]
    if k < 0:
        return False
    return bool(np.all(lists[start[k] : start[k + 1]] != b))


@njit(cache=True, nogil=True)
def _discriminates(
    M: np.ndarray, nbr: np.ndarray, deg: np.ndarray, a: int, b: int, c: int, stack: np.ndarray
) -> int:
    """Return the start of a discriminating path for `b` that ends ``a, b, c``, or -1.

    Each node of the path but its start and `b` is a collider and a parent of
    `c`; the start is not adjacent to `c`. It is searched back from `a`,
    breadth first, so that the path is a shortest one.
    """
    if not (M[b, a] == ARROW and M[c, a] == TAIL):
        return -1
    seen = np.zeros(M.shape[0], np.bool_)
    seen[a] = seen[b] = seen[c] = True
    stack[0] = a
    first, last = 0, 1
    while first < last:
        u = stack[first]
        first += 1
        for k in range(deg[u]):
            v = nbr[u, k]
            if seen[v] or M[v, u] != ARROW:
                continue
            if M[v, c] == 0:
                return int(v)
            if M[u, v] == ARROW and M[c, v] == TAIL:
                seen[v] = True
                stack[last] = v
                last += 1
    return -1


@njit(cache=True, nogil=True)
def _onwards(M: np.ndarray, u: int, v: int) -> bool:
    """Return whether the edge between `u` and `v` can be ``u -> v``."""
    return bool(M[u, v] != 0 and M[v, u] != ARROW and M[u, v] != TAIL)


@njit(cache=True, nogil=True)
def _uncovered(
    M: np.ndarray, nbr: np.ndarray, deg: np.ndarray, a: int, b: int, c: int, to_parent: bool,
    seen: np.ndarray, stamp: int, queue: np.ndarray,
) -> bool:  # fmt: skip
    """Return whether an uncovered path that may be directed goes ``a, b, ..., c``.

    With `to_parent` it has to end at a parent of `c` instead, and may be the
    edge to `b` alone. Uncovered means that no two nodes at distance two are
    adjacent, so the search is over edges, each taken once.
    """
    n = M.shape[0]
    if to_parent and M[c, b] == TAIL:
        return True
    seen[a, b] = stamp
    queue[0] = a * n + b
    first, last = 0, 1
    while first < last:
        u, v = queue[first] // n, queue[first] % n
        first += 1
        for k in range(deg[v]):
            w = nbr[v, k]
            if w == a or seen[v, w] == stamp or M[u, w] != 0 or u == w or not _onwards(M, v, w):
                continue
            if w == c:
                if to_parent:
                    continue
                return True
            if to_parent and M[c, w] == TAIL:
                return True
            seen[v, w] = stamp
            queue[last] = v * n + w
            last += 1
    return False


@njit(cache=True, nogil=True)
def orient(
    M: np.ndarray, where: np.ndarray, lists: np.ndarray, start: np.ndarray, truth: np.ndarray,
    rules: bool,
) -> None:  # fmt: skip
    """Orient `M` in place: the colliders, and with `rules` then every rule until none applies.

    R1 to R4 and R8 to R10 of Zhang (2008), numbered as there; R5 to R7 need
    selection bias. ``lists[start[k] : start[k + 1]]`` with ``k = where[d, c]``
    are the nodes that separate `d` from `c`; see :func:`_collides`.
    """
    n = M.shape[0]
    if n == 0:
        return
    nbr, deg = neighbours(M)
    _colliders(M, nbr, deg, where, lists, start, truth)
    stack = np.empty(n + 1, np.int64)
    queue = np.empty(int(deg.sum()) + 1, np.int64)
    seen = np.zeros((n, n), np.int64)
    good = np.empty(n, np.int64)
    stamp = 0
    changed = rules
    while changed:
        changed = False
        for c in range(n):
            for i in range(deg[c]):
                b = nbr[c, i]
                # What puts an arrowhead at `c`, on `b *-o c`.
                if M[b, c] == CIRCLE and _second_or_third(M, nbr, deg, b, c):
                    M[b, c] = ARROW
                    changed = True
                if M[c, b] != CIRCLE:
                    continue
                # What settles the end at `b` of `b o-* c`.
                if _first(M, nbr, deg, b, c):
                    changed |= _cause(M, nbr, deg, b, c, stack)
                    continue
                for j in range(deg[b]):
                    a = nbr[b, j]
                    if a == c:
                        continue
                    d = _discriminates(M, nbr, deg, a, b, c, stack)
                    if d < 0 or (truth.shape[0] == 0 and where[d, c] < 0):
                        continue
                    if not _collides(where, lists, start, truth, d, a, b, c):
                        changed |= _cause(M, nbr, deg, b, c, stack)
                    elif M[a, b] != TAIL:
                        M[a, b] = M[c, b] = M[b, c] = ARROW
                        changed = True
                    if M[c, b] != CIRCLE:
                        break
        if changed:
            continue
        for a in range(n):
            for i in range(deg[a]):
                c = nbr[a, i]
                if M[c, a] != CIRCLE or M[a, c] != ARROW:
                    continue
                found = False
                size = 0
                for j in range(deg[a]):
                    b = nbr[a, j]
                    if b == c or not _onwards(M, a, b):
                        continue
                    if M[b, a] == TAIL and M[c, b] == TAIL:  # R8
                        found = True
                        break
                    stamp += 1
                    if M[b, c] == 0 and _uncovered(
                        M, nbr, deg, a, b, c, False, seen, stamp, queue
                    ):  # R9
                        found = True
                        break
                    stamp += 1
                    if _uncovered(M, nbr, deg, a, b, c, True, seen, stamp, queue):
                        for k in range(size):  # R10
                            found |= M[good[k], b] == 0
                        if found:
                            break
                        good[size] = b
                        size += 1
                if found:
                    changed |= _cause(M, nbr, deg, a, c, stack)


@njit(cache=True, nogil=True)
def _first(M: np.ndarray, nbr: np.ndarray, deg: np.ndarray, b: int, c: int) -> bool:
    """R1: ``a *-> b o-* c`` with `a` and `c` apart gives ``b -> c``."""
    for j in range(deg[b]):
        a = nbr[b, j]
        if a != c and M[a, b] == ARROW and M[a, c] == 0:
            return True
    return False


@njit(cache=True, nogil=True)
def _second_or_third(M: np.ndarray, nbr: np.ndarray, deg: np.ndarray, a: int, c: int) -> bool:
    """R2: ``a -> b *-> c`` or ``a *-> b -> c`` gives ``a *-> c``.

    R3: ``b *-> c <-* d`` with `b` and `d` apart, and ``b *-o a o-* d``, gives
    ``a *-> c``.
    """
    for i in range(deg[a]):
        b = nbr[a, i]
        if b == c or M[b, c] != ARROW:
            continue
        if M[a, b] == ARROW and (M[b, a] == TAIL or M[c, b] == TAIL):
            return True
        if M[b, a] != CIRCLE:
            continue
        for j in range(i + 1, deg[a]):
            d = nbr[a, j]
            if d != c and M[d, c] == ARROW and M[d, a] == CIRCLE and M[b, d] == 0:
                return True
    return False


@njit(cache=True, nogil=True)
def possible_sets(M: np.ndarray) -> np.ndarray:
    """Return whether each `v` is in the Possible-D-SEP set of each `x` (Spirtes et al., 2000).

    That is, whether a path joins them on which every node but its ends is a
    collider or has its two neighbours of the path adjacent. The search is over
    edges, so the path may go through a node twice; a set too large costs tests,
    and nothing else.
    """
    n = M.shape[0]
    out = np.zeros((n, n), np.bool_)
    if n == 0:
        return out
    nbr, deg = neighbours(M)
    seen = np.full((n, n), -1, np.int64)
    queue = np.empty(int(deg.sum()) + 1, np.int64)
    for x in range(n):
        last = 0
        for i in range(deg[x]):
            v = nbr[x, i]
            out[x, v] = True
            seen[x, v] = x
            queue[last] = x * n + v
            last += 1
        first = 0
        while first < last:
            u, v = queue[first] // n, queue[first] % n
            first += 1
            for i in range(deg[v]):
                w = nbr[v, i]
                if w in (x, u) or seen[v, w] == x:
                    continue
                if M[u, w] != 0 or (M[u, v] == ARROW and M[w, v] == ARROW):
                    seen[v, w] = x
                    out[x, w] = True
                    queue[last] = v * n + w
                    last += 1
    return out


@njit(cache=True, nogil=True)
def latent_projection(arcs: np.ndarray, latent: np.ndarray) -> np.ndarray:
    """Return the marks of the maximal ancestral graph of a DAG over what is not `latent`.

    Two nodes are adjacent if an inducing path joins them: one whose nodes,
    but the ends, are latent unless they are colliders, and whose colliders are
    ancestors of an end (Richardson and Spirtes, 2002). ``arcs[u, v]`` is
    ``u -> v``. The rows of the latent nodes are left at 0.
    """
    n = arcs.shape[0]
    either = np.zeros((n, n), np.int8)
    for u in range(n):
        for v in range(n):
            if arcs[u, v]:
                either[u, v] = either[v, u] = 1
    nbr, deg = neighbours(either)
    above = np.zeros((n, n), np.bool_)  # above[u, v]: u is an ancestor of v, or v itself
    stack = np.empty(2 * n + 1, np.int64)
    for u in range(n):
        above[u, u] = True
        stack[0] = u
        top = 1
        while top:
            top -= 1
            v = stack[top]
            for i in range(deg[v]):
                w = nbr[v, i]
                if arcs[v, w] and not above[u, w]:
                    above[u, w] = True
                    stack[top] = w
                    top += 1
    M = np.zeros((n, n), np.int8)
    seen = np.full((n, 2), -1, np.int64)
    count = 0
    for x in range(n):
        if latent[x]:
            continue
        for y in range(x):
            if latent[y]:
                continue
            count += 1
            top = 0
            joined = False
            for i in range(deg[x]):
                v = nbr[x, i]
                into = int(arcs[x, v])
                seen[v, into] = count
                stack[top] = 2 * v + into
                top += 1
            while top and not joined:
                top -= 1
                v, into = stack[top] // 2, stack[top] % 2
                if v == y:
                    joined = True
                    break
                collides = into and (above[v, x] or above[v, y])
                for i in range(deg[v]):
                    w = nbr[v, i]
                    # Towards a parent, after an arrow in, `v` is a collider.
                    if not (collides if into and arcs[w, v] else latent[v]) or w == x:
                        continue
                    side = int(arcs[v, w])
                    if seen[w, side] != count:
                        seen[w, side] = count
                        stack[top] = 2 * w + side
                        top += 1
            if joined:
                M[x, y] = TAIL if above[y, x] else ARROW
                M[y, x] = TAIL if above[x, y] else ARROW
    return M
