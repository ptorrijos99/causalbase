"""Paths in graphs with marks: possible causes, separation and visible arcs.

A graph is the matrix of its marks, as in :class:`~causalbase.graph.PAG`:
``M[u, v]`` is the mark at `v` of the edge between `u` and `v`. Sets of nodes
are boolean arrays.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from causalbase.graph._pag_kernels import ARROW, TAIL

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

    from causalbase.graph import DAG, PDAG

    Mask = npt.NDArray[np.bool_]
    Marks = npt.NDArray[np.int8]

__all__ = ["connected", "marks_of", "mask", "possible_arcs", "reached", "visible", "walk"]


def mask(n: int, nodes: Iterable[int]) -> Mask:
    """Return the set of `nodes` as a boolean array."""
    out = np.zeros(n, dtype=bool)
    out[list(nodes)] = True
    return out


def marks_of(dag: DAG) -> Marks:
    """Return the marks of a DAG."""
    arcs = dag.adjacency()
    out: Marks = np.where(arcs, np.int8(ARROW), np.where(arcs.T, np.int8(TAIL), np.int8(0)))
    return out


def possible_arcs(M: Marks) -> Mask:
    """Return the pairs ``(u, v)`` joined by an edge along which `u` may cause `v`."""
    out: Mask = (M != 0) & (M.T != ARROW) & (M != TAIL)
    return out


def reached(arcs: Mask, start: Mask, blocked: Mask | None = None) -> Mask:
    """Return `start` and what it leads to by `arcs`, without entering `blocked`."""
    out = start.copy()
    new = start
    while new.any():
        new = arcs[new].any(axis=0) & ~out
        if blocked is not None:
            new &= ~blocked
        out |= new
    return out


def connected(M: Marks, start: int, given: Mask, colliders: Mask) -> Mask:
    """Return the nodes that `given` leaves connected to `start`, those of `given` included.

    A walk goes on through a node outside `given` unless it is a collider, and
    through a collider if it is in `colliders`. A node of `given` is returned if
    some walk gets to it.
    """
    head, tail = M == ARROW, M == TAIL
    by_head, by_tail = head[start].copy(), tail[start].copy()
    new_head, new_tail = by_head, by_tail
    while new_head.any() or new_tail.any():
        # What each new node can be left by: the edges with a head, or a tail, at it.
        left_by_head = (new_head & colliders) | (new_tail & ~given)
        left_by_tail = (new_head | new_tail) & ~given
        next_head, next_tail = np.zeros_like(by_head), np.zeros_like(by_tail)
        for rows, ends in ((left_by_head, head), (left_by_tail, tail)):
            v = np.flatnonzero(rows)
            leaves = ends[:, v].T
            next_head |= (leaves & head[v]).any(axis=0)
            next_tail |= (leaves & tail[v]).any(axis=0)
        new_head, new_tail = next_head & ~by_head, next_tail & ~by_tail
        new_head[start] = new_tail[start] = False
        by_head, by_tail = by_head | new_head, by_tail | new_tail
    out: Mask = by_head | by_tail
    return out


def visible(M: Marks, x: int, v: int) -> bool:
    """Return whether no latent variable can cause both ends of the arc ``x -> v``.

    So it is if some node not adjacent to `v` has an edge into `x`, or a path
    into `x` whose nodes are all colliders and parents of `v` (Zhang, 2008).
    """
    parents = (M[:, v] == ARROW) & (M[v] == TAIL)
    seen, stack = mask(len(M), (x, v)), [x]
    while stack:
        q = stack.pop()
        into = (M[:, q] == ARROW) & ~seen
        if (into & (M[v] == 0)).any():
            return True
        for s in np.flatnonzero(into & parents & (M[q] == ARROW)).tolist():
            seen[s] = True
            stack.append(s)
    return False


def walk(
    pdag: PDAG, starts: Iterable[int], blocked: frozenset[int], back: bool = False
) -> dict[tuple[int | None, int], int]:
    """Return the edges by which `starts` may cause other nodes, and how far each is.

    An edge is a pair, and ``(None, s)`` stands for the start at `s`. Consecutive
    edges are of three nodes of which the first and last are not adjacent: every
    possibly directed path has one such between its ends (Perkovic, Kalisch and
    Maathuis, 2017), while others may contradict a direction elsewhere.
    With `back`, along the edges by which others may cause `starts`.
    """
    far: dict[tuple[int | None, int], int] = {(None, s): 0 for s in starts if s not in blocked}
    queue = list(far)
    for edge in queue:
        u, v = edge
        beyond = pdag._parents_set(v) if back else pdag._children_set(v)
        near: set[int] = set() if u is None else pdag._adjacent_set(u)
        for w in sorted(beyond | pdag._undirected_set(v)):
            if w != u and w not in near and w not in blocked and (v, w) not in far:
                far[v, w] = far[edge] + 1
                queue.append((v, w))
    return far
