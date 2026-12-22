"""Compiled graph routines over adjacency matrices.

A matrix ``A`` encodes a PDAG: ``A[u, v] = 1`` and ``A[v, u] = 0`` is the edge
``u -> v``, and both set is the undirected edge ``u - v``.

The routines that take `nbr` and `deg` also read the skeleton as padded
neighbour lists: ``nbr[v, :deg[v]]`` are the nodes adjacent to `v`, in no
particular order. They cost time in the number of edges, not in ``n ** 2``.

Under interventions, two equivalent DAGs also agree on the edges that some
target cuts, those with one end in it (Hauser and Bühlmann, 2012). The matrix
`cut` marks those pairs, and is empty without interventions. Labelling needs
nothing else: a node that points at every variable of a target, and is known
to, compels what it compels in Chickering's algorithm, all the edges into a
node that has a parent across a cut.
"""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from causalbase._numba import helper

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "NO_CUT",
    "complete_marks",
    "consistent_extension",
    "cpdag_of_dag",
    "cut_by",
    "cut_of",
    "extends_within",
    "link",
    "unlink",
]

NO_CUT = np.zeros((0, 0), dtype=np.uint8)
"""The `cut` of data without interventions."""


def cut_by(n: int, targets: Iterable[int | Iterable[int]] | None) -> np.ndarray:
    """Return which pairs of the `n` nodes some target has only one of, or :data:`NO_CUT`."""
    rows = []
    for target in targets or ():
        row = np.zeros(n, dtype=np.bool_)
        for v in (target,) if isinstance(target, Integral) else target:  # type: ignore[union-attr]
            if not isinstance(v, Integral) or not 0 <= int(v) < n:
                raise ValueError(f"a target holds {v!r}, which is not a node of the graph")
            row[v] = True
        rows.append(row)
    return cut_of(np.array(rows)) if rows else NO_CUT


def cut_of(inside: np.ndarray) -> np.ndarray:
    """Return what :func:`cut_by` does, given whether each target (a row) holds each node."""
    member = inside.astype(np.float64)
    apart = member.T @ (1 - member) > 0
    cut: np.ndarray = (apart | apart.T).astype(np.uint8)
    return cut if cut.any() else NO_CUT


@njit(cache=True)
def _neighbour_lists(adj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return CSR lists of each node's neighbours in `adj`, by any mark, in index order.

    Reads `adj` row by row and looks at ``adj[y, x]`` only for the few marks set,
    so the cost is one contiguous pass over the matrix plus the edges.
    """
    n = adj.shape[0]
    indptr = np.zeros(n + 1, dtype=np.int64)
    for x in range(n):
        row = adj[x]
        for y in range(n):
            if row[y] and (x < y or not adj[y, x]):  # each adjacent pair once
                indptr[x + 1] += 1
                indptr[y + 1] += 1
    for x in range(n):
        indptr[x + 1] += indptr[x]
    nbr = np.empty(indptr[n], dtype=np.int64)
    loose = np.empty(indptr[n], dtype=np.int64)
    fill = np.empty(n, dtype=np.int64)
    for x in range(n):
        fill[x] = indptr[x]
    for x in range(n):
        row = adj[x]
        for y in range(n):
            if row[y] and (x < y or not adj[y, x]):
                loose[fill[x]] = y
                fill[x] += 1
                loose[fill[y]] = x
                fill[y] += 1
    # Handing each node to its neighbours, in index order, sorts every list.
    for x in range(n):
        fill[x] = indptr[x]
    for x in range(n):
        for a in range(indptr[x], indptr[x + 1]):
            y = loose[a]
            nbr[fill[y]] = x
            fill[y] += 1
    return indptr, nbr


@njit(cache=True)
def consistent_extension(adj: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return a DAG extending the PDAG `adj` (Dor & Tarsi, 1992), and whether one exists.

    Repeatedly removes a sink `x`: a node with no outgoing directed edge whose
    undirected neighbours are each adjacent to every other neighbour of `x`,
    orienting its undirected edges into it. The sink removed is always the
    lowest-numbered one. `adj` is not modified.
    """
    n = adj.shape[0]
    dag = np.zeros((n, n), dtype=np.uint8)
    removed = np.zeros(n, dtype=np.bool_)
    indptr, nbr = _neighbour_lists(adj)
    # Outgoing directed edges of each node, kept up to date as sinks go.
    out = np.zeros(n, dtype=np.int64)
    for x in range(n):
        for a in range(indptr[x], indptr[x + 1]):
            y = nbr[a]
            if adj[x, y] and not adj[y, x]:
                out[x] += 1
    for _ in range(n):
        sink = -1
        for x in range(n):
            if removed[x] or out[x] > 0:
                continue
            ok = True
            for a in range(indptr[x], indptr[x + 1]):
                y = nbr[a]
                if removed[y] or not adj[x, y]:  # Gone, or a parent: no condition.
                    continue
                for b in range(indptr[x], indptr[x + 1]):
                    z = nbr[b]
                    if z != y and not removed[z] and not (adj[y, z] or adj[z, y]):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                sink = x
                break
        if sink < 0:
            return dag, False
        for a in range(indptr[sink], indptr[sink + 1]):
            y = nbr[a]
            if removed[y]:
                continue
            if adj[y, sink]:
                dag[y, sink] = 1
                if not adj[sink, y]:
                    out[y] -= 1
        removed[sink] = True
    return dag, True


@njit(cache=True)
def cpdag_of_dag(dag: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """Return the CPDAG of `dag`, by Chickering's (1995) edge labelling."""
    cuts = cut.shape[0] > 0
    n = dag.shape[0]
    # Parents of each node in index order, and children for the topological sort.
    pptr = np.zeros(n + 1, dtype=np.int64)
    cptr = np.zeros(n + 1, dtype=np.int64)
    for u in range(n):
        for v in range(n):
            if dag[u, v]:
                pptr[v + 1] += 1
                cptr[u + 1] += 1
    for v in range(n):
        pptr[v + 1] += pptr[v]
        cptr[v + 1] += cptr[v]
    pa = np.empty(pptr[n], dtype=np.int64)
    ch = np.empty(cptr[n], dtype=np.int64)
    pfill = np.empty(n, dtype=np.int64)
    cfill = np.empty(n, dtype=np.int64)
    for v in range(n):
        pfill[v] = pptr[v]
        cfill[v] = cptr[v]
    for u in range(n):
        for v in range(n):
            if dag[u, v]:
                pa[pfill[v]] = u
                pfill[v] += 1
                ch[cfill[u]] = v
                cfill[u] += 1

    indegree = np.empty(n, dtype=np.int64)
    for v in range(n):
        indegree[v] = pptr[v + 1] - pptr[v]
    order = np.empty(n, dtype=np.int64)
    head = 0
    tail = 0
    for v in range(n):
        if indegree[v] == 0:
            order[tail] = v
            tail += 1
    while head < tail:
        u = order[head]
        head += 1
        for c in range(cptr[u], cptr[u + 1]):
            v = ch[c]
            indegree[v] -= 1
            if indegree[v] == 0:
                order[tail] = v
                tail += 1
    # The parents of each node, latest in the order first: the order edges are labelled in.
    ranked = np.empty(pptr[n], dtype=np.int64)
    for v in range(n):
        pfill[v] = pptr[v]
    for i in range(tail - 1, -1, -1):
        u = order[i]
        for c in range(cptr[u], cptr[u + 1]):
            ranked[pfill[ch[c]]] = u
            pfill[ch[c]] += 1

    # 0 unlabelled, 1 compelled, 2 reversible
    label = np.zeros((n, n), dtype=np.int8)
    for i in range(tail):
        y = order[i]
        lo, hi = pptr[y], pptr[y + 1]
        for e in range(lo, hi):
            x = ranked[e]
            if label[x, y] != 0:
                continue
            if cuts and cut[x, y]:
                for z_i in range(lo, hi):
                    label[pa[z_i], y] = 1
                continue
            settled = False
            for w_i in range(pptr[x], pptr[x + 1]):
                w = pa[w_i]
                if label[w, x] != 1:
                    continue
                if not dag[w, y]:
                    for z_i in range(lo, hi):
                        label[pa[z_i], y] = 1
                    settled = True
                    break
                label[w, y] = 1
            if settled:
                continue
            forced = False
            for z_i in range(lo, hi):
                z = pa[z_i]
                if z != x and not dag[z, x]:
                    forced = True
                    break
            value = 1 if forced else 2
            label[x, y] = value
            for z_i in range(lo, hi):
                z = pa[z_i]
                if label[z, y] == 0:
                    label[z, y] = value
    out = np.zeros((n, n), dtype=np.uint8)
    for v in range(n):
        for p in range(pptr[v], pptr[v + 1]):
            u = pa[p]
            out[u, v] = 1
            if label[u, v] == 2:
                out[v, u] = 1
    return out


@njit(cache=True)
def link(nbr: np.ndarray, deg: np.ndarray, u: int, v: int) -> None:
    """Add the adjacency of `u` and `v` to the neighbour lists, which must have room."""
    nbr[u, deg[u]] = v
    deg[u] += 1
    nbr[v, deg[v]] = u
    deg[v] += 1


@njit(cache=True)
def unlink(nbr: np.ndarray, deg: np.ndarray, u: int, v: int) -> None:
    """Remove the adjacency of `u` and `v` from the neighbour lists."""
    for a, b in ((u, v), (v, u)):
        last = deg[a] - 1
        for i in range(last + 1):
            if nbr[a, i] == b:
                nbr[a, i] = nbr[a, last]
                deg[a] = last
                break


@helper
def _remove_sinks(
    adj: np.ndarray, nbr: np.ndarray, deg: np.ndarray, rank: np.ndarray, by_rank: np.ndarray
) -> bool:
    """Return whether the PDAG `adj` has a consistent extension (Dor & Tarsi, 1992).

    `rank` gets the position of each node in the order the sinks are removed, and
    `by_rank` the node at each position. An edge of the extension points from the
    endpoint removed later.
    """
    n = adj.shape[0]
    # Outgoing directed edges of each node, kept up to date as sinks go.
    out = np.zeros(n, dtype=np.int64)
    for x in range(n):
        for a in range(deg[x]):
            y = nbr[x, a]
            if adj[x, y] and not adj[y, x]:
                out[x] += 1
    # A node is tested when it leaves the stack, and enters it again whenever a
    # neighbour is removed: nothing else changes whether it is a sink.
    removed = np.zeros(n, dtype=np.bool_)
    queued = np.ones(n, dtype=np.bool_)
    stack = np.empty(n, dtype=np.int64)
    for x in range(n):
        stack[x] = n - 1 - x
    top = n
    n_removed = 0
    while top > 0:
        top -= 1
        x = int(stack[top])
        queued[x] = False
        if out[x] > 0:
            continue
        ok = True
        for a in range(deg[x]):
            y = nbr[x, a]
            if removed[y] or not adj[x, y]:  # Gone, or a parent: no condition.
                continue
            for b in range(deg[x]):
                z = nbr[x, b]
                if z != y and not removed[z] and not (adj[y, z] or adj[z, y]):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        removed[x] = True
        rank[x] = n_removed
        by_rank[n_removed] = x
        n_removed += 1
        for a in range(deg[x]):
            y = nbr[x, a]
            if removed[y]:
                continue
            if not adj[x, y]:
                out[y] -= 1
            if not queued[y]:
                queued[y] = True
                stack[top] = y
                top += 1
    return n_removed == n


@njit(cache=True, nogil=True)
def extends_within(
    adj: np.ndarray, nbr: np.ndarray, deg: np.ndarray, may: np.ndarray, marks: np.ndarray
) -> bool:
    """Return whether the PDAG `adj` has a consistent extension with the arcs of `may` only.

    The lowest bit of ``may[u, v]`` allows ``u -> v``. `marks` is a work matrix of
    zeros, which it is again on return.
    """
    n = adj.shape[0]
    ok = True
    for x in range(n):
        for a in range(deg[x]):
            y = nbr[x, a]
            marks[x, y] = adj[x, y] & may[x, y]
    for v in range(n):
        for a in range(deg[v]):
            u = nbr[v, a]
            if marks[v, u]:
                continue
            if not marks[u, v]:
                ok = False
            elif adj[v, u]:
                # An edge without direction that can only be u -> v: another arc into
                # v from a node apart from u would make a collider `adj` lacks.
                for b in range(deg[v]):
                    w = nbr[v, b]
                    if w != u and not marks[v, w] and not (adj[u, w] or adj[w, u]):
                        ok = False
                        break
            if not ok:
                break
        if not ok:
            break
    if ok:
        rank = np.empty(n, dtype=np.int64)
        by_rank = np.empty(n, dtype=np.int64)
        ok = _remove_sinks(marks, nbr, deg, rank, by_rank)
    for x in range(n):
        for a in range(deg[x]):
            marks[x, nbr[x, a]] = 0
    return ok


@njit(cache=True)
def complete_marks(
    adj: np.ndarray, nbr: np.ndarray, deg: np.ndarray, cut: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Turn the PDAG `adj` into the CPDAG of the class it extends to, in place.

    Returns the pairs ``(u, v)``, ``u < v``, whose marks changed, in no order,
    and whether `adj` has a consistent extension; without one `adj` is left as
    it was. Only marks change, so `nbr` and `deg` stay valid.

    A consistent extension is found by removing sinks (Dor & Tarsi, 1992) and
    its edges are labelled compelled or reversible (Chickering, 1995). An edge
    of the extension points from the endpoint removed later, so the extension
    is never stored: the removal order alone gives its parents and a
    topological order. The CPDAG does not depend on which extension is used.
    """
    n = adj.shape[0]
    cap = nbr.shape[1]
    cuts = cut.shape[0] > 0

    rank = np.empty(n, dtype=np.int64)  # position in the removal order
    by_rank = np.empty(n, dtype=np.int64)
    if not _remove_sinks(adj, nbr, deg, rank, by_rank):
        return np.empty((0, 2), dtype=np.int64), False

    # label[y, a] is the label of the edge nbr[y, a] -> y of the extension:
    # 0 unlabelled, 1 compelled, 2 reversible.
    label = np.zeros((n, cap), dtype=np.int8)
    slots = np.empty(cap, dtype=np.int64)
    for i in range(n - 1, -1, -1):  # a topological order of the extension
        y = by_rank[i]
        # Parents of y, latest in the order first: the order edges are labelled in.
        k = 0
        for a in range(deg[y]):
            key = rank[nbr[y, a]]
            if key < i:
                continue
            j = k
            while j > 0 and rank[nbr[y, slots[j - 1]]] > key:
                slots[j] = slots[j - 1]
                j -= 1
            slots[j] = a
            k += 1
        for e in range(k):
            a = slots[e]
            if label[y, a] != 0:
                continue
            x = nbr[y, a]
            if cuts and cut[x, y]:
                for j in range(k):
                    label[y, slots[j]] = 1
                continue
            settled = False
            for b in range(deg[x]):
                w = nbr[x, b]
                if label[x, b] != 1 or rank[w] < rank[x]:
                    continue
                # w -> x is compelled; w is a parent of y exactly when adjacent to it.
                c = -1
                for j in range(deg[y]):
                    if nbr[y, j] == w:
                        c = j
                        break
                if c < 0:
                    for j in range(k):
                        label[y, slots[j]] = 1
                    settled = True
                    break
                label[y, c] = 1
            if settled:
                continue
            forced = False
            for j in range(k):
                z = nbr[y, slots[j]]
                if z != x and not ((adj[z, x] or adj[x, z]) and rank[z] > rank[x]):
                    forced = True
                    break
            value = 1 if forced else 2
            for j in range(k):
                if label[y, slots[j]] == 0:
                    label[y, slots[j]] = value

    count = 0
    for y in range(n):
        for a in range(deg[y]):
            x = nbr[y, a]
            if rank[x] > rank[y] and (not adj[x, y] or (adj[y, x] != 0) != (label[y, a] == 2)):
                count += 1
    pairs = np.empty((count, 2), dtype=np.int64)
    count = 0
    for y in range(n):
        for a in range(deg[y]):
            x = nbr[y, a]
            if rank[x] > rank[y] and (not adj[x, y] or (adj[y, x] != 0) != (label[y, a] == 2)):
                adj[x, y] = 1
                adj[y, x] = 1 if label[y, a] == 2 else 0
                pairs[count, 0], pairs[count, 1] = min(x, y), max(x, y)
                count += 1
    return pairs, True
