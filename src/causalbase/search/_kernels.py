"""The compiled climb of GES and XGES: the operators, the graph they edit and the loop.

* Insert `(x, y, T)` adds ``x -> y`` between non-adjacent nodes and orients
  ``t - y`` as ``t -> y`` for each `t` in `T`, a subset of the undirected
  neighbours of `y` not adjacent to `x`. It is valid iff ``NaYX(x, y) | T`` is a
  clique and blocks every semi-directed path from `y` to `x`.
* Delete `(x, y, H)` removes the edge between `x` and `y` and orients
  ``y - h`` as ``y -> h`` and ``x - h`` as ``x -> h`` for each `h` in `H`, a
  subset of ``NaYX(x, y)``. It is valid iff ``NaYX(x, y) - H`` is a clique.
* Reverse `(x, y, T)`, of XGES (Nazaret and Blei, 2024), turns ``y -> x`` into
  ``x -> y`` and orients `T` into `y` as an Insert does. Its conditions are an
  Insert's, with two changes: the edge ``y -> x`` itself is not a path, and the
  undirected neighbours of `x` also block, since `x` keeps only its other
  parents and so becomes a parent of each of them. It gains the Insert's
  improvement at `y` and what `x` gains by losing `y`.

When some arcs are ruled out beforehand, an operator must also leave an equivalence
class with a DAG that has none of them, and arrives by one: the PDAG it makes, before
it is completed, must have a consistent extension with the arcs left
(:func:`causalbase.graph._kernels.extends_within`).

``NaYX(x, y)`` is the set of undirected neighbours of `y` adjacent to `x`.
Every `T` (or kept part of ``NaYX``) is enumerated as an extension of a clique,
so subsets that cannot be valid are never visited. Among subsets with the same
improvement the smallest is kept, and the first in lexicographic order.

The Gaussian scores are computed here. Any other score is read from the tables
of :mod:`causalbase.scores._families`; a kernel that needs a family they lack
returns ``MISS``, and is called again once they have it. A kernel is always safe
to call again: it has changed nothing, or recorded what it did. Sets of nodes
are bits in words of 64.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from causalbase._numba import copy_to, equal, helper
from causalbase.graph._kernels import complete_marks, extends_within, link, unlink
from causalbase.scores._families import Need, Scorer, Table, find_family, known_family, members
from causalbase.scores._gaussian_kernels import PIVOT

__all__ = [
    "BUDGET",
    "DELETE",
    "DONE",
    "INSERT",
    "MISS",
    "REVERSE",
    "ROOM",
    "STUCK",
    "Found",
    "Graph",
    "Rules",
    "Scratch",
    "State",
    "climb",
    "find",
    "force",
    "reach",
]

DELETE, REVERSE, INSERT = 0, 1, 2
"""The kinds of operator. ``1 << kind`` is the bit that allows it in :class:`Rules`."""

DONE, MISS, ROOM, STUCK, BUDGET = 0, 1, 2, 3, 4
"""What a kernel returns: it finished; a family is missing; a node has no room for one
more neighbour; the graph has no consistent extension; it made the steps it was given."""

REL_TOL = 1e-10
"""Improvements smaller than this, relative to the scores involved, are rounding.

Each improvement is the difference of two scores of similar size, so equal
families can differ by a few ulps. Treating that residue as an improvement
would add edges that exist only in the rounding.
"""

ONE = np.uint64(1)


class Graph(NamedTuple):
    """A PDAG as in :mod:`causalbase.graph._kernels`."""

    adj: np.ndarray  # (n, n), uint8
    nbr: np.ndarray  # (n, room), int32
    deg: np.ndarray  # (n,), int32


class Rules(NamedTuple):
    """What the operators may do."""

    allowed: np.ndarray  # (n, n), uint8: at [x, y], the kinds of operator (x, y)
    max_subset: int
    max_parents: int
    directed: bool  # whether the graph must have an extension with the arcs of `may` only
    may: np.ndarray  # (n, n), uint8, or empty: at [u, v], whether u -> v may be, as a bit
    cut: np.ndarray  # (n, n), uint8, or empty: the pairs that interventions cut


class Found(NamedTuple):
    """The best operator into one child per `x`: its improvement, -inf if none, and subset."""

    delta: np.ndarray  # (n,)
    subset: np.ndarray  # (n, words), uint64
    blocked: np.ndarray  # (1,), bool: whether one more might improve but for a path


class State(NamedTuple):
    """The climb's cache of the best operator of each kind into each child."""

    delta: np.ndarray  # (3, n), -inf if none
    x: np.ndarray  # (3, n), int64
    subset: np.ndarray  # (3, n, words), uint64
    pending: np.ndarray  # (3, n), bool: to score again
    blocked: np.ndarray  # (3, n), bool: whether cutting a path may give a better operator
    full: np.ndarray  # (1,), bool: nothing blocked was left unscored since the last step
    gain: np.ndarray  # (1,): the improvements applied
    steps: np.ndarray  # (1,), int64


class Scratch(NamedTuple):
    """Work arrays."""

    T: np.ndarray  # (n, n)
    pivot: np.ndarray  # (n,)
    cross: np.ndarray  # (n,)
    parents: np.ndarray  # (n,), int64
    stack: np.ndarray  # (n,), int64
    seen: np.ndarray  # (n,), bool
    mask: np.ndarray  # (words,), uint64
    block: np.ndarray  # (words,), uint64
    # With a Gaussian score, those of a node with its parents and without each of them,
    # which last until its parents change.
    inverse: np.ndarray  # (n, n)
    of: np.ndarray  # (n, words), uint64: the parents
    whole: np.ndarray  # (n,): the score with them, NaN if not known
    without: np.ndarray  # (n, n): the score without each
    marks: np.ndarray  # (n, n), uint8, zeros, or empty if every arc may be


# Sets of nodes ------------------------------------------------------------------------


@helper
def _add(mask: np.ndarray, v: int) -> None:
    mask[v >> 6] |= ONE << np.uint64(v & 63)


@helper
def _discard(mask: np.ndarray, v: int) -> None:
    mask[v >> 6] &= ~(ONE << np.uint64(v & 63))


@helper
def _in(mask: np.ndarray, v: int) -> bool:
    return (mask[v >> 6] >> np.uint64(v & 63)) & ONE != 0


# The graph ----------------------------------------------------------------------------


@helper
def _joined(adj: np.ndarray, u: int, v: int) -> bool:
    return adj[u, v] != 0 or adj[v, u] != 0


@helper
def _undirected(g: Graph, y: int) -> np.ndarray:
    """Return the undirected neighbours of `y` in increasing order."""
    out = np.empty(g.deg[y], dtype=np.int64)
    k = 0
    for i in range(g.deg[y]):
        v = np.int64(g.nbr[y, i])
        if g.adj[y, v] and g.adj[v, y]:
            j = k
            while j > 0 and out[j - 1] > v:
                out[j] = out[j - 1]
                j -= 1
            out[j] = v
            k += 1
    return out[:k]


@helper
def _parents(g: Graph, y: int, mask: np.ndarray) -> int:
    """Set `mask` to the parents of `y`; return how many there are."""
    mask[:] = 0
    k = 0
    for i in range(g.deg[y]):
        v = np.int64(g.nbr[y, i])
        if not g.adj[y, v]:
            _add(mask, v)
            k += 1
    return k


@njit(cache=True, nogil=True)
def reach(g: Graph, source: int, avoid: np.ndarray, seen: np.ndarray, stack: np.ndarray) -> None:
    """Set `seen` to the nodes a semi-directed path from `source` reaches.

    Such a path follows undirected edges, and directed edges in their own
    direction. A node of `avoid` can be reached but not passed through, so a
    node is unblocked from `source` exactly when it is seen and not in `avoid`.
    """
    seen[:] = False
    seen[source] = True
    stack[0] = source
    top = 1
    while top > 0:
        top -= 1
        v = stack[top]
        for i in range(g.deg[v]):
            w = np.int64(g.nbr[v, i])
            if g.adj[v, w] and not seen[w]:
                seen[w] = True
                if not _in(avoid, w):
                    stack[top] = w
                    top += 1


@helper
def _cliques(
    g: Graph, base: np.ndarray, items: np.ndarray, max_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the subsets `T` of `items`, up to `max_size`, such that ``base | T`` is a clique.

    `base` must be a clique and `items` increasing. The subsets are returned as
    a tree in the order of ``itertools.combinations``, by increasing size: subset
    `i` adds node ``tree[i, 1]`` to subset ``tree[i, 0]``, and those of size `s`
    are ``level[s]`` to ``level[s + 1]``. Subset 0 is empty. A subset that fails is
    never extended.
    """
    adj = g.adj
    m = items.shape[0]
    kept = np.empty(m, dtype=np.int64)
    m = 0
    for v in items:
        fits = True
        for u in base:
            if adj[u, v] == 0 and adj[v, u] == 0:
                fits = False
                break
        if fits:
            kept[m] = v
            m += 1
    largest = min(m, max_size)
    level = np.zeros(largest + 2, dtype=np.int64)
    # Per subset: the one it extends, the node it adds and that node's place in `kept`.
    tree = np.empty((m + 1, 3), dtype=np.int64)
    tree[0, 0], tree[0, 1], tree[0, 2] = 0, -1, -1
    level[1] = count = 1
    size = 0
    while size < largest and level[size + 1] > level[size]:
        for i in range(level[size], level[size + 1]):
            for j in range(tree[i, 2] + 1, m):
                v = kept[j]
                fits = True
                k = i
                while k > 0:
                    u = tree[k, 1]
                    if adj[u, v] == 0 and adj[v, u] == 0:
                        fits = False
                        break
                    k = tree[k, 0]
                if fits:
                    if count == tree.shape[0]:
                        wider = np.empty((2 * count, 3), dtype=np.int64)
                        for c in range(count):
                            for part in range(3):
                                wider[c, part] = tree[c, part]
                        tree = wider
                    tree[count, 0], tree[count, 1], tree[count, 2] = i, v, j
                    count += 1
        size += 1
        level[size + 1] = count
    return tree[:count], level[: size + 2]


# Scores -------------------------------------------------------------------------------


@helper
def _gaussian(
    a: np.ndarray, b: np.ndarray, c: float, floor: np.ndarray, k: int, y: int, residual: float,
    log_det: float,
) -> float:  # fmt: skip
    value = a[k] + b[k] * math.log(max(residual, floor[y]))
    if c != 0.0:
        value += c * log_det
    return value


@helper
def _parts(
    M: np.ndarray, L: np.ndarray, parents: np.ndarray, k: int, y: int
) -> tuple[float, float]:
    """Return the residual of `y` given the first `k` of `parents`, and ``log |M_PP|``.

    `L` is overwritten by the Cholesky factor by rows, the last one that of `y`.
    A parent that depends on those before it explains nothing more: its row
    stays zero. As in :mod:`causalbase.scores._gaussian_kernels`, but it
    allocates nothing.
    """
    log_det = 0.0
    for i in range(k + 1):
        p = parents[i] if i < k else y
        s = M[p, p]
        for j in range(i):
            t = 0.0
            if L[j, j] > 0.0:
                t = M[p, parents[j]]
                for r in range(j):
                    t -= L[i, r] * L[j, r]
                t /= L[j, j]
                s -= t * t
            L[i, j] = t
        if i == k:
            return s, log_det
        if s > PIVOT * M[p, p]:
            L[i, i] = math.sqrt(s)
            log_det += math.log(s)
        else:
            for j in range(i + 1):
                L[i, j] = 0.0
    return M[y, y], log_det


@helper
def _gaussian_single(
    M: np.ndarray, a: np.ndarray, b: np.ndarray, c: float, floor: np.ndarray, L: np.ndarray,
    parents: np.ndarray, y: int, mask: np.ndarray,
) -> float:  # fmt: skip
    k = members(mask, parents)
    residual, log_det = _parts(M, L, parents, k, y)
    return _gaussian(a, b, c, floor, k, y, residual, log_det)


@njit(cache=True, nogil=True, inline="always")
def _single(
    sc: Scorer, M: np.ndarray | None, rows: Table | None, ws: Scratch, need: Need, y: int,
    mask: np.ndarray,
) -> float:  # fmt: skip
    """Return the score of `y` given `mask`, or NaN, asking for it, if it is not known.

    Inlined, since passing the tuples would cost as much as the score.
    """
    value = math.nan
    if M is not None:
        i = sc.which[y]
        value = _gaussian_single(M[i], sc.a[i], sc.b[i], sc.c, sc.floor, ws.T, ws.parents, y, mask)
    if rows is not None:
        value = known_family(sc.singles, rows, y, mask)
        if math.isnan(value):
            need.node[0], need.single[0], need.count[0] = y, True, 0
            copy_to(need.mask, mask)
    return value


@helper
def _sweep(
    M: np.ndarray, T: np.ndarray, pivot: np.ndarray, cross: np.ndarray, parents: np.ndarray,
    y: int, mask: np.ndarray,
) -> tuple[int, float, float]:  # fmt: skip
    """Set `pivot` and `cross` to the variance of every node and its covariance with `y`.

    Both are given `mask`. Returns the number of parents, the residual of `y`
    and ``log |M_PP|``.
    """
    n = M.shape[0]
    k = members(mask, parents)
    for x in range(n):
        pivot[x] = M[x, x]
        cross[x] = M[y, x]
    residual, log_det = M[y, y], 0.0
    for i in range(k):
        p = parents[i]
        row = T[i]
        if pivot[p] <= PIVOT * M[p, p]:
            row[:] = 0.0
            continue
        source = M[p]
        for x in range(n):
            row[x] = source[x]
        for j in range(i):
            above = T[j]
            factor = above[p]
            for x in range(n):
                row[x] -= factor * above[x]
        log_det += math.log(pivot[p])
        scale = 1.0 / math.sqrt(pivot[p])
        c = cross[p] * scale
        for x in range(n):
            row[x] *= scale
            pivot[x] -= row[x] * row[x]
            cross[x] -= row[x] * c
        residual -= c * c
    return k, residual, log_det


@helper
def _losses(
    M: np.ndarray, a: np.ndarray, b: np.ndarray, c: float, floor: np.ndarray, T: np.ndarray,
    pivot: np.ndarray, cross: np.ndarray, parents: np.ndarray, inverse: np.ndarray, y: int,
    mask: np.ndarray, without: np.ndarray,
) -> float:  # fmt: skip
    """Return the score of `y` given `mask`, and set `without` to that without each of its nodes.

    With ``G = M_PP^-1`` and ``beta = G M_Py``, losing parent `i` raises the
    residual by ``beta_i^2 / G_ii`` and ``log |M_PP|`` by ``log G_ii``.
    """
    k, residual, log_det = _sweep(M, T, pivot, cross, parents, y, mask)
    whole = _gaussian(a, b, c, floor, k, y, residual, log_det)
    for i in range(k):
        if T[i, parents[i]] <= 0.0:  # it depends on the others: there is no inverse
            for x in parents[:k].copy():
                _discard(mask, x)
                without[x] = _gaussian_single(M, a, b, c, floor, T, parents, y, mask)
                _add(mask, x)
            return whole
    G, beta = pivot, cross  # the sweep is over
    for i in range(k):
        G[i] = beta[i] = 0.0
    for r in range(k):
        p = parents[r]
        row = inverse[r]
        scale = 1.0 / T[r, p]
        for i in range(r):
            row[i] = 0.0
        for j in range(r):
            factor = T[j, p] * scale
            above = inverse[j]
            for i in range(j + 1):
                row[i] -= factor * above[i]
        row[r] = scale
        along = T[r, y]
        for i in range(r + 1):
            G[i] += row[i] * row[i]
            beta[i] += row[i] * along
    for i in range(k):
        without[parents[i]] = _gaussian(
            a, b, c, floor, k - 1, y, residual + beta[i] * beta[i] / G[i], log_det + math.log(G[i])
        )
    return whole


@helper
def _knows(of: np.ndarray, whole: np.ndarray, y: int, mask: np.ndarray) -> bool:
    """Return whether ``ws.whole`` and ``ws.without`` are those of `y` with the parents `mask`."""
    return not math.isnan(whole[y]) and equal(of[y], mask)


@helper
def _learn(sc: Scorer, matrices: np.ndarray, ws: Scratch, y: int, mask: np.ndarray) -> None:
    """Set ``ws.whole`` and ``ws.without`` to those of `y` with the parents `mask`."""
    copy_to(ws.of[y], mask)
    i = sc.which[y]
    ws.whole[y] = _losses(
        matrices[i], sc.a[i], sc.b[i], sc.c, sc.floor, ws.T, ws.pivot, ws.cross, ws.parents,
        ws.inverse, y, mask, ws.without[y],
    )  # fmt: skip


@helper
def _additions(
    sc: Scorer, matrices: np.ndarray, ws: Scratch, y: int, mask: np.ndarray, xs: np.ndarray
) -> np.ndarray:
    """Return the Gaussian scores of `y` given `mask` and each of `xs`, none of which it holds."""
    part = sc.which[y]
    M, a, b, c, floor = matrices[part], sc.a[part], sc.b[part], sc.c, sc.floor
    pivot, cross = ws.pivot, ws.cross
    k, residual, log_det = _sweep(M, ws.T, pivot, cross, ws.parents, y, mask)
    out = np.empty(xs.shape[0])
    for i in range(xs.shape[0]):
        x = xs[i]
        left, det = residual, log_det
        if pivot[x] > PIVOT * M[x, x]:
            left -= cross[x] * cross[x] / pivot[x]
            if c != 0.0:
                det += math.log(pivot[x])
        out[i] = _gaussian(a, b, c, floor, k + 1, y, left, det)
    return out


@helper
def _improves(delta: float, scale: float, best: float) -> bool:
    return delta > best and delta > REL_TOL * max(scale, 1.0)


# The operators ------------------------------------------------------------------------


@helper
def _record(found: Found, x: int, delta: float, subset: np.ndarray) -> None:
    found.delta[x] = delta
    copy_to(found.subset[x], subset)


@helper
def _subset(tree: np.ndarray, i: int, mask: np.ndarray) -> int:
    """Add the nodes of subset `i` of :func:`_cliques` to `mask`; return how many."""
    size = 0
    while i > 0:
        _add(mask, tree[i, 1])
        i = tree[i, 0]
        size += 1
    return size


@helper
def _is_clique(g: Graph, nodes: np.ndarray) -> bool:
    for i in range(nodes.shape[0]):
        for j in range(i):
            if not _joined(g.adj, nodes[i], nodes[j]):
                return False
    return True


@helper
def _hide(g: Graph, u: int, v: int) -> int:
    """Take `v` out of the neighbours of `u`; return the place that :func:`_show` needs."""
    i = 0
    while g.nbr[u, i] != v:
        i += 1
    last = g.deg[u] - 1
    g.nbr[u, i], g.nbr[u, last] = g.nbr[u, last], g.nbr[u, i]
    g.deg[u] = last
    return i


@helper
def _show(g: Graph, u: int, i: int) -> None:
    last = g.deg[u]
    g.nbr[u, i], g.nbr[u, last] = g.nbr[u, last], g.nbr[u, i]
    g.deg[u] = last + 1


@njit(cache=True, nogil=True)
def _agrees(g: Graph, may: np.ndarray, marks: np.ndarray, kind: int, x: int, y: int,
            subset: np.ndarray) -> bool:  # fmt: skip
    """Return whether a DAG with the arcs of `may` only can come out of an operator.

    The graph is edited and put back as it was. An Insert needs room for one more
    neighbour.
    """
    adj, n = g.adj, g.adj.shape[0]
    before, back = adj[x, y], adj[y, x]
    turned = np.empty(g.deg[y], dtype=np.int64)
    both = np.empty(g.deg[y], dtype=np.bool_)
    at_x = at_y = 0
    k = 0
    for v in range(n):
        if _in(subset, v):
            turned[k] = v
            both[k] = kind == DELETE and adj[x, v] != 0 and adj[v, x] != 0
            if kind == DELETE:
                adj[v, y] = 0
                if both[k]:
                    adj[v, x] = 0
            else:
                adj[y, v] = 0
            k += 1
    adj[y, x] = 0
    adj[x, y] = 0 if kind == DELETE else 1
    if kind == DELETE:
        at_x, at_y = _hide(g, x, y), _hide(g, y, x)
    elif kind == INSERT:
        link(g.nbr, g.deg, x, y)
    ok = extends_within(adj, g.nbr, g.deg, may, marks)
    if kind == DELETE:
        _show(g, x, at_x)
        _show(g, y, at_y)
    elif kind == INSERT:  # it is the last of both
        g.deg[x] -= 1
        g.deg[y] -= 1
    adj[x, y], adj[y, x] = before, back
    for i in range(k):
        v = turned[i]
        if kind == DELETE:
            adj[v, y] = 1
            if both[i]:
                adj[v, x] = 1
        else:
            adj[y, v] = 1
    return ok


@helper
def _gaussian_gains(
    M: np.ndarray, a: np.ndarray, b: np.ndarray, c: float, floor: np.ndarray, T: np.ndarray,
    pivot: np.ndarray, cross: np.ndarray, parents: np.ndarray, y: int, mask: np.ndarray,
    xs: np.ndarray, best: np.ndarray, gains: np.ndarray,
) -> bool:  # fmt: skip
    """Set `gains` to what each of `xs` adds to `mask` as a parent of `y`, -inf if not over `best`.

    Returns whether any is over it.
    """
    some = False
    k, residual, log_det = _sweep(M, T, pivot, cross, parents, y, mask)
    without = _gaussian(a, b, c, floor, k, y, residual, log_det)
    limit = math.inf
    if c == 0.0 and b[k + 1] < 0.0:
        # No residual above this improves, which spares most logarithms.
        limit = math.exp((without - a[k + 1]) / b[k + 1]) * (1.0 + 1e-9)
    for i in range(xs.shape[0]):
        x = xs[i]
        gains[i] = -math.inf
        left, det = residual, log_det
        if pivot[x] > PIVOT * M[x, x]:
            left -= cross[x] * cross[x] / pivot[x]
            if c != 0.0:
                det += math.log(pivot[x])
        if left > limit:
            continue
        value = _gaussian(a, b, c, floor, k + 1, y, left, det)
        if _improves(value - without, max(abs(value), abs(without)), best[x]):
            gains[i] = value - without
            some = True
    return some


@helper
def _table_gains(
    g: Graph, singles: Table, rows: Table, y: int, mask: np.ndarray, block: np.ndarray,
    xs: np.ndarray, best: np.ndarray, gains: np.ndarray, need: Need, seen: np.ndarray,
    stack: np.ndarray, blocked: np.ndarray,
) -> int:  # fmt: skip
    """Do as :func:`_gaussian_gains` with the scores of two tables.

    Families are dear, so only those of valid Inserts are asked for. The gain
    of one that is not known, and so not valid, is -inf. Returns 1 if any gain
    is over `best`, 0 if none and -1 if a family is missing.
    """
    without = known_family(singles, rows, y, mask)
    row = find_family(rows.keys, rows.slots, y, mask)
    missing = math.isnan(without)
    for x in xs:
        if missing:
            break
        missing = row < 0 or math.isnan(rows.values[row, x])
    if missing:
        reach(g, y, block, seen, stack)
        count = 0
        valid = False
        for x in xs:
            if not seen[x]:
                valid = True
                if row < 0 or math.isnan(rows.values[row, x]):
                    need.xs[count] = x
                    count += 1
        if not valid:
            blocked[0] = True
            return 0
        if count > 0 or math.isnan(without):
            need.node[0], need.single[0], need.count[0] = y, math.isnan(without), count
            copy_to(need.mask, mask)
            return -1
    some = 0
    for i in range(xs.shape[0]):
        x = xs[i]
        gains[i] = -math.inf
        value = rows.values[row, x]
        if math.isnan(value):
            blocked[0] = True
        elif _improves(value - without, max(abs(value), abs(without)), best[x]):
            gains[i] = value - without
            some = 1
    return some


@helper
def _inserts(
    g: Graph, sc: Scorer, M: np.ndarray | None, rows: Table | None, rules: Rules, y: int,
    found: Found, need: Need, ws: Scratch,
) -> int:  # fmt: skip
    """Find, for each `x`, the best valid and improving Insert `(x, y, T)`.

    If the rules are ``directed``, only for the `x` whose Insert is the best.
    """
    n = g.adj.shape[0]
    xs = np.empty(n, dtype=np.int64)
    m = 0
    for x in range(n):
        if x != y and not _joined(g.adj, x, y) and rules.allowed[x, y] >> INSERT & 1:
            xs[m] = x
            m += 1
    xs = xs[:m]
    if m == 0:
        return DONE
    top_x = np.int64(-1)
    if rules.directed:
        for v in range(n):
            if g.deg[v] == g.nbr.shape[1]:
                return ROOM
    undirected = _undirected(g, y)
    words = ws.mask.shape[0]
    parents = np.empty(words, dtype=np.uint64)
    n_parents = _parents(g, y, parents)

    # Every x with the same NaYX shares its subsets, so they are taken together.
    # The nodes adjacent to no undirected neighbour of y, most of them, are group 0.
    # Row x + 1 of `near` is the NaYX of x, and `owner` the row of each distinct one.
    group = np.zeros(n, dtype=np.int64)
    owner = np.zeros(m + 1, dtype=np.int64)
    n_sets = 1
    near = np.zeros((n + 1 if undirected.shape[0] > 0 else 1, words), dtype=np.uint64)
    if undirected.shape[0] > 0:
        touched = np.zeros(n, dtype=np.bool_)
        for v in undirected:
            for i in range(g.deg[v]):
                x = np.int64(g.nbr[v, i])
                _add(near[x + 1], v)
                touched[x] = True
        for x in xs:
            if touched[x]:
                which = 1
                while which < n_sets and not equal(near[owner[which]], near[x + 1]):
                    which += 1
                if which == n_sets:
                    owner[which] = x + 1
                    n_sets += 1
                group[x] = which
    if M is not None:
        part = sc.which[y]
        matrix, a, b = M[part], sc.a[part], sc.b[part]
    gains = np.empty(m)
    sharing = np.empty(m, dtype=np.int64)
    base = np.empty(n, dtype=np.int64)
    t = np.empty(words, dtype=np.uint64)
    for which in range(n_sets):
        shared = near[owner[which]]
        count = 0
        for x in xs:
            if group[x] == which:
                sharing[count] = x
                count += 1
        n_base = members(shared, base)
        # NaYX | T must be a clique, so no T helps when NaYX is not one.
        if count == 0 or not _is_clique(g, base[:n_base]):
            continue
        items = np.empty(undirected.shape[0], dtype=np.int64)
        k = 0
        for v in undirected:
            if not _in(shared, v) and (not rules.directed or rules.may[v, y] & 1):
                items[k] = v
                k += 1
        tree, _ = _cliques(g, base[:n_base], items[:k], rules.max_subset)
        for i in range(tree.shape[0]):
            t[:] = 0
            size = _subset(tree, i, t)
            if n_parents + n_base + size >= rules.max_parents:
                break  # subsets come by increasing size
            for w in range(words):
                ws.block[w] = shared[w] | t[w]
                ws.mask[w] = parents[w] | ws.block[w]
            candidates = sharing[:count]
            if M is not None and not _gaussian_gains(
                matrix, a, b, sc.c, sc.floor, ws.T, ws.pivot, ws.cross, ws.parents, y,
                ws.mask, candidates, found.delta, gains,
            ):  # fmt: skip
                continue
            if rows is not None:
                some = _table_gains(
                    g, sc.singles, rows, y, ws.mask, ws.block, candidates, found.delta, gains,
                    need, ws.seen, ws.stack, found.blocked,
                )  # fmt: skip
                if some < 0:
                    return MISS
                if some == 0:
                    continue
            # The path search last, since most Inserts lose score.
            reach(g, y, ws.block, ws.seen, ws.stack)
            for j in range(count):
                if gains[j] > -math.inf:
                    x = sharing[j]
                    if ws.seen[x]:
                        found.blocked[0] = True
                    elif not rules.directed:
                        _record(found, x, gains[j], t)
                    elif (
                        top_x < 0
                        or gains[j] > found.delta[top_x]
                        or (gains[j] == found.delta[top_x] and x < top_x)
                    ):  # the check is dear: only for the best so far
                        if _agrees(g, rules.may, ws.marks, INSERT, x, y, t):
                            _record(found, x, gains[j], t)
                            top_x = x
                        else:
                            found.blocked[0] = True
    return DONE


@helper
def _deletes(
    g: Graph, sc: Scorer, M: np.ndarray | None, rows: Table | None, rules: Rules, y: int,
    found: Found, need: Need, ws: Scratch, improving: bool,
) -> int:  # fmt: skip
    """Find, for each `x` adjacent to `y`, the best valid Delete `(x, y, H)`.

    Only Deletes that improve the score count, unless `improving` is false.
    """
    words = ws.mask.shape[0]
    undirected = _undirected(g, y)
    parents = np.empty(words, dtype=np.uint64)
    _parents(g, y, parents)
    na = np.empty(undirected.shape[0], dtype=np.int64)
    nobody = np.empty(0, dtype=np.int64)
    h = np.empty(words, dtype=np.uint64)
    if M is not None and not _knows(ws.of, ws.whole, y, parents):
        _learn(sc, M, ws, y, parents)
    for e in range(g.deg[y]):
        x = np.int64(g.nbr[y, e])
        if not g.adj[x, y] or not rules.allowed[x, y] >> DELETE & 1:
            continue
        k = np.int64(0)
        for v in undirected:
            if v != x and _joined(g.adj, x, v):
                na[k] = v
                k += 1
        if k == 0 and M is not None and not g.adj[y, x]:
            value, without = ws.whole[y], ws.without[y, x]
            delta = without - value
            if not improving or _improves(delta, max(abs(value), abs(without)), -math.inf):
                h[:] = 0
                _record(found, x, delta, h)
            continue
        # A Delete is valid iff the part of NaYX it keeps is a clique, so the
        # cliques of NaYX are exactly the candidates; the largest, first.
        tree, level = _cliques(g, nobody, na[:k], k)
        for size in range(level.shape[0] - 2, -1, -1):
            for i in range(level[size], level[size + 1]):
                copy_to(ws.mask, parents)
                _subset(tree, i, ws.mask)
                _discard(ws.mask, x)
                without = _single(sc, M, rows, ws, need, y, ws.mask)
                if math.isnan(without):
                    return MISS
                _add(ws.mask, x)
                value = _single(sc, M, rows, ws, need, y, ws.mask)
                if math.isnan(value):
                    return MISS
                delta = without - value
                if improving:
                    better = _improves(delta, max(abs(value), abs(without)), found.delta[x])
                else:
                    better = delta > found.delta[x]
                if better:
                    h[:] = 0
                    for j in range(k):
                        if not _in(ws.mask, na[j]):
                            _add(h, na[j])
                    if rules.directed and not _agrees(
                        g, rules.may, ws.marks, DELETE, x, y, h
                    ):  # fmt: skip
                        found.blocked[0] = True
                    else:
                        _record(found, x, delta, h)
    return DONE


@helper
def _reverses(
    g: Graph, sc: Scorer, M: np.ndarray | None, rows: Table | None, rules: Rules, y: int,
    found: Found, need: Need, ws: Scratch,
) -> int:  # fmt: skip
    """Find, for each child `x` of `y`, the best valid and improving Reverse `(x, y, T)`."""
    words = ws.mask.shape[0]
    undirected = _undirected(g, y)
    parents = np.empty(words, dtype=np.uint64)
    n_parents = _parents(g, y, parents)
    na = np.empty(undirected.shape[0], dtype=np.int64)
    items = np.empty(undirected.shape[0], dtype=np.int64)
    t = np.empty(words, dtype=np.uint64)

    children = np.empty(g.deg[y], dtype=np.int64)
    m = 0
    for e in range(g.deg[y]):
        x = np.int64(g.nbr[y, e])
        if not g.adj[x, y] and rules.allowed[x, y] >> REVERSE & 1:
            children[m] = x
            m += 1
    children = children[:m]
    if m == 0 or n_parents >= rules.max_parents:
        return DONE
    added = np.empty(0)
    if M is not None:
        if not _knows(ws.of, ws.whole, y, parents):
            _learn(sc, M, ws, y, parents)
        added = _additions(sc, M, ws, y, parents, children)
    for e in range(children.shape[0]):
        x = children[e]
        k = m = np.int64(0)
        for v in undirected:
            if _joined(g.adj, x, v):
                na[k] = v
                k += 1
            else:
                if not rules.directed or rules.may[v, y] & 1:
                    items[m] = v
                    m += 1
        if n_parents + k >= rules.max_parents or not _is_clique(g, na[:k]):
            continue
        _parents(g, x, ws.mask)
        keep = lose = 0.0
        if M is not None:
            if not _knows(ws.of, ws.whole, x, ws.mask):
                _learn(sc, M, ws, x, ws.mask)
            keep, lose = ws.whole[x], ws.without[x, y]
            if k + m == 0:  # a single Reverse, and most lose score
                without, value = ws.whole[y], added[e]
                scale = max(abs(value), abs(without), abs(keep), abs(lose))
                if not _improves(value - without + (lose - keep), scale, -math.inf):
                    continue
        if rows is not None:
            keep = _single(sc, M, rows, ws, need, x, ws.mask)
            if math.isnan(keep):
                return MISS
            _discard(ws.mask, y)
            lose = _single(sc, M, rows, ws, need, x, ws.mask)
            if math.isnan(lose):
                return MISS
        tree, _ = _cliques(g, na[:k], items[:m], rules.max_subset)
        for i in range(tree.shape[0]):
            t[:] = 0
            size = _subset(tree, i, t)
            if n_parents + k + size >= rules.max_parents:
                break
            copy_to(ws.block, t)
            for j in range(k):
                _add(ws.block, na[j])
            for w in range(words):
                ws.mask[w] = parents[w] | ws.block[w]
            if M is not None and k + size == 0:
                without, value = ws.whole[y], added[e]
            else:
                without = _single(sc, M, rows, ws, need, y, ws.mask)
                if math.isnan(without):
                    return MISS
                _add(ws.mask, x)
                value = _single(sc, M, rows, ws, need, y, ws.mask)
                if math.isnan(value):
                    return MISS
            delta = value - without + (lose - keep)
            scale = max(abs(value), abs(without), abs(keep), abs(lose))
            if not _improves(delta, scale, found.delta[x]):
                continue
            # The path search last, since most Reverses lose score.
            for j in range(g.deg[x]):
                v = np.int64(g.nbr[x, j])
                if g.adj[x, v] and g.adj[v, x]:
                    _add(ws.block, v)
            g.adj[y, x] = 0  # the edge y -> x is not a path
            reach(g, y, ws.block, ws.seen, ws.stack)
            g.adj[y, x] = 1
            if ws.seen[x] or (
                rules.directed and not _agrees(g, rules.may, ws.marks, REVERSE, x, y, t)
            ):
                found.blocked[0] = True
            else:
                _record(found, x, delta, t)
    return DONE


@njit(cache=True, nogil=True)
def find(
    g: Graph, sc: Scorer, rules: Rules, kind: int, y: int, improving: bool, found: Found,
    need: Need, ws: Scratch,
) -> int:  # fmt: skip
    """Set `found` to the best operator of `kind` into `y` from each node. DONE, MISS or ROOM."""
    found.delta[:] = -math.inf
    found.blocked[0] = False
    if kind == DELETE:
        return _deletes(g, sc, sc.M, sc.rows, rules, y, found, need, ws, improving)
    if kind == REVERSE:
        return _reverses(g, sc, sc.M, sc.rows, rules, y, found, need, ws)
    return _inserts(g, sc, sc.M, sc.rows, rules, y, found, need, ws)


# The climb ----------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def force(
    g: Graph, state: State, kinds: np.ndarray, kind: int, x: int, y: int, subset: np.ndarray,
    exhaustive: bool, directed: bool, cut: np.ndarray,
) -> int:  # fmt: skip
    """Apply an operator, complete the graph and mark the operators the step may alter.

    An operator into a child depends on the child's neighbourhood and on which
    of its neighbours each `x` is adjacent to, so the children to score again
    are those whose own neighbourhood changed, or one of whose undirected
    neighbours changed. A Reverse also depends on the parents of its `x`, so
    the parents of what changed count for it too. Whether a semi-directed path
    is blocked depends on more of the graph, though: an Insert or a Reverse
    into `y` can become valid when a step cuts a path from `y`, and every such
    path reaches a node the step changed. The nodes that reach a change are
    marked for the two if a path blocked an operator into them that improves,
    unless the climb is `exhaustive`, and sees to it before it ends. If the rules
    are `directed`, what blocks an operator can be anywhere, and all are marked.
    """
    n, room = g.nbr.shape
    adj = g.adj
    if kind == INSERT and max(g.deg[x], g.deg[y]) == room:
        return ROOM
    edited = np.zeros(n, dtype=np.bool_)
    edited[x] = edited[y] = True
    if kind == DELETE:
        adj[x, y] = adj[y, x] = 0
        unlink(g.nbr, g.deg, x, y)
    else:
        adj[y, x] = 0
        adj[x, y] = 1
        if kind == INSERT:
            link(g.nbr, g.deg, x, y)
    for v in range(n):
        if _in(subset, v):
            edited[v] = True
            if kind == DELETE:
                adj[v, y] = 0
                if adj[x, v] and adj[v, x]:
                    adj[v, x] = 0
            else:
                adj[y, v] = 0
    pairs, extends = complete_marks(adj, g.nbr, g.deg, cut)
    if not extends:
        return STUCK
    for i in range(pairs.shape[0]):
        edited[pairs[i, 0]] = edited[pairs[i, 1]] = True

    near = np.empty(n, dtype=np.bool_)
    above = np.empty(n, dtype=np.bool_)  # with the parents of what changed
    upstream = np.empty(n, dtype=np.bool_)
    copy_to(near, edited)
    copy_to(above, edited)
    copy_to(upstream, edited)
    for v in range(n):
        if edited[v]:
            for i in range(g.deg[v]):
                u = np.int64(g.nbr[v, i])
                if adj[u, v]:
                    above[u] = True
                    if adj[v, u]:
                        near[u] = True
    if not exhaustive and directed:
        upstream[:] = True
    elif not exhaustive:
        stack = np.empty(n, dtype=np.int64)
        top = 0
        for v in range(n):
            if edited[v]:
                stack[top] = v
                top += 1
        while top > 0:
            top -= 1
            v = stack[top]
            for i in range(g.deg[v]):
                u = np.int64(g.nbr[v, i])
                if adj[u, v] and not upstream[u]:
                    upstream[u] = True
                    stack[top] = u
                    top += 1
    for kind_ in kinds:
        for v in range(n):
            if (
                near[v]
                or (kind_ == REVERSE and above[v])
                or ((directed or kind_ != DELETE) and upstream[v] and state.blocked[kind_, v])
            ):
                state.pending[kind_, v] = True
    state.full[0] = False
    return DONE


@njit(cache=True, nogil=True)
def climb(
    g: Graph, sc: Scorer, rules: Rules, state: State, kinds: np.ndarray, turns: bool | None,
    exhaustive: bool, budget: int, found: Found, need: Need, ws: Scratch,
) -> int:  # fmt: skip
    """Apply the best operator of the first of `kinds` that has one, until none improves.

    Ties go to the smallest `x`, then the smallest `y`. A cached operator is
    checked again before it is applied. When the cache runs dry an `exhaustive`
    climb scores again the children with operators blocked by a path, and
    otherwise it ends; either way it ends at a local optimum of its operators.
    The first is cheaper over a long climb, the second over a short one.
    `turns` is None if no Reverse is among `kinds`, which spares compiling them.
    """
    gains = state.delta
    nodes = state.x
    subsets = state.subset
    pending = state.pending
    blocked = state.blocked
    found_gains = found.delta
    found_subsets = found.subset
    n = g.adj.shape[0]
    while True:
        chosen = np.int64(-1)
        subset = ws.mask
        for kind in kinds:  # one that has an operator spares scoring those after it
            first = 0
            while True:
                while first < n and not pending[kind, first]:
                    first += 1
                x, y = np.int64(-1), np.int64(first)
                delta = -math.inf
                if first == n:  # all are scored: check the best one again
                    for v in range(n):
                        if gains[kind, v] > delta or (
                            gains[kind, v] == delta and delta > -math.inf and nodes[kind, v] < x
                        ):
                            y, x, delta = np.int64(v), nodes[kind, v], gains[kind, v]
                    if x < 0:
                        break
                    subset = np.empty(subsets.shape[2], dtype=np.uint64)
                    copy_to(subset, subsets[kind, y])
                # As `find` does, written here so that it is not compiled twice.
                found_gains[:] = -math.inf
                found.blocked[0] = False
                if kind == DELETE:
                    status = _deletes(g, sc, sc.M, sc.rows, rules, y, found, need, ws, True)
                elif kind == INSERT:
                    status = _inserts(g, sc, sc.M, sc.rows, rules, y, found, need, ws)
                elif turns is not None:
                    status = _reverses(g, sc, sc.M, sc.rows, rules, y, found, need, ws)
                if status != DONE:
                    return status
                best = 0
                for v in range(1, n):
                    if found_gains[v] > found_gains[best]:
                        best = v
                gains[kind, y] = found_gains[best]
                nodes[kind, y] = best
                copy_to(subsets[kind, y], found_subsets[best])
                blocked[kind, y] = found.blocked[0]
                pending[kind, y] = False
                if x >= 0 and found_gains[x] == delta and equal(found_subsets[x], subset):
                    chosen = kind
                    break
            if chosen >= 0:
                break
        if chosen < 0:
            if not exhaustive or state.full[0]:
                return DONE
            for kind in kinds:
                copy_to(pending[kind], blocked[kind])
            state.full[0] = True
            continue
        if budget == 0:
            return BUDGET
        status = force(g, state, kinds, chosen, x, y, subset, exhaustive, rules.directed, rules.cut)
        if status != DONE:
            return status
        state.gain[0] += delta
        state.steps[0] += 1
        budget -= 1
