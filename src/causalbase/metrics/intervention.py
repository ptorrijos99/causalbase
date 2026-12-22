"""The structural intervention distance between two DAGs.

:func:`sid` (Peters and Bühlmann, 2015) scores an estimate by its interventional
claims rather than by its edges: it counts the ordered pairs ``(x, y)`` whose
interventional distribution comes out wrong when the analyst adjusts for the
parents of ``x`` in the estimate while the data follow the true graph. One
reversed edge can change many such claims and leave the SHD at one.

The adjustment criterion it rests on is that of Shpitser, VanderWeele and Robins
(2010). It is not tested pair by pair: one walk over the graph from each `x`
finds every `y` it fails for, as Henckel, Würtzen and Weichwald (2024) do for
their adjustment identification distances.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    import numpy.typing as npt

    from causalbase.graph.dag import DAG

__all__ = ["sid"]

UP, DOWN, CAUSAL = 0, 1, 2
"""How a walk entered a node: from a child, from a parent, or from a parent and only
along directed edges since it left `x`."""


def _lists(adjacency: npt.NDArray[np.bool_]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the marks of each row, one row after another, and where each row starts."""
    rows, columns = np.nonzero(adjacency)
    return columns.astype(np.int64), np.searchsorted(rows, np.arange(len(adjacency) + 1))


@njit(cache=True, nogil=True)
def _close(member: np.ndarray, to: np.ndarray, start: np.ndarray, stack: np.ndarray) -> None:
    """Add to `member` whatever its nodes lead to by the lists `to`."""
    top = 0
    for v in range(member.shape[0]):
        if member[v]:
            stack[top] = v
            top += 1
    while top > 0:
        top -= 1
        v = stack[top]
        for i in range(start[v], start[v + 1]):
            if not member[to[i]]:
                member[to[i]] = True
                stack[top] = to[i]
                top += 1


@njit(cache=True, nogil=True)
def _count_wrong(
    parents: np.ndarray, p_start: np.ndarray, children: np.ndarray, c_start: np.ndarray,
    est: np.ndarray, est_start: np.ndarray,
) -> int:  # fmt: skip
    """Count the pairs of :func:`sid`.

    Adjusting for Z, the parents of `x` in the estimate, fails for a `y` outside
    Z in two cases. One is a member of Z that descends from a node on a directed
    path from `x` to `y`: then `y` descends from a descendant of `x` that is an
    ancestor of Z, or in Z. The other is a path from `x` to `y` that is not
    directed and that Z leaves open. A walk from `x`, which does not come back to
    it, passes through a node outside Z unless both its edges point there, and
    through one where they do if it is an ancestor of Z, or in Z. Walks may
    repeat nodes and paths may not, but an open walk that shortens to a directed
    path turns at a node of the first case.
    """
    p = p_start.shape[0] - 1
    stack = np.empty(3 * p, np.int64)
    wrong = 0
    for x in range(p):
        inside = np.zeros(p, np.bool_)
        for i in range(est_start[x], est_start[x + 1]):
            inside[est[i]] = True
        above = inside.copy()  # with the ancestors of Z
        _close(above, parents, p_start, stack)
        below = np.zeros(p, np.bool_)
        for i in range(c_start[x], c_start[x + 1]):
            below[children[i]] = True
        _close(below, children, c_start, stack)
        fails = below & above
        _close(fails, children, c_start, stack)

        seen = np.zeros((p, 3), np.bool_)
        seen[x] = True
        top = 0
        for i in range(p_start[x], p_start[x + 1]):
            seen[parents[i], UP] = True
            stack[top] = 3 * parents[i] + UP
            top += 1
        for i in range(c_start[x], c_start[x + 1]):
            seen[children[i], CAUSAL] = True
            stack[top] = 3 * children[i] + CAUSAL
            top += 1
        while top > 0:
            top -= 1
            v, entered = divmod(stack[top], 3)
            if not inside[v]:
                fails[v] |= entered != CAUSAL
                onwards = max(entered, DOWN)
                for i in range(c_start[v], c_start[v + 1]):
                    if not seen[children[i], onwards]:
                        seen[children[i], onwards] = True
                        stack[top] = 3 * children[i] + onwards
                        top += 1
            if above[v] if entered != UP else not inside[v]:
                for i in range(p_start[v], p_start[v + 1]):
                    if not seen[parents[i], UP]:
                        seen[parents[i], UP] = True
                        stack[top] = 3 * parents[i] + UP
                        top += 1
        for y in range(p):
            if y != x:
                wrong += below[y] if inside[y] else fails[y]
    return wrong


def sid(true: DAG, est: DAG) -> int:
    """Return the structural intervention distance from `true` to `est`.

    Peters and Bühlmann (2015). Counts the ordered pairs ``(x, y)`` whose
    interventional distribution would come out wrong if the parents of `x` in
    `est` were used as the adjustment set while the data follow `true`. A pair
    counts when `y` is a parent of `x` in `est` and a descendant of `x` in
    `true`, or, otherwise, when that parent set fails the adjustment criterion
    in `true`.

    It is not a metric: it is asymmetric, and it can be zero for two different
    graphs (an estimate with extra edges that do not mislead any adjustment).
    It ranges from 0 to ``p * (p - 1)``; larger is worse. Its values agree with
    those of the R package ``SID`` (``structIntervDist``).

    Parameters
    ----------
    true : DAG
        The reference structure.
    est : DAG
        The estimate whose parent sets are used for adjustment, over the same
        number of nodes.

    Returns
    -------
    int
        The number of ordered pairs wrongly estimated.

    Raises
    ------
    ValueError
        If the two DAGs differ in node count.

    Examples
    --------
    >>> from causalbase.graph import DAG
    >>> from causalbase.metrics import sid
    >>> truth = DAG.from_edges(2, [(0, 1)])
    >>> sid(truth, DAG.from_edges(2, [(1, 0)]))
    2
    >>> sid(truth, DAG(2))
    1
    """
    p = true.num_nodes
    if p != est.num_nodes:
        raise ValueError(f"node counts differ: true has {p}, est has {est.num_nodes}")

    if p == 0:
        return 0
    adjacency = true.adjacency().astype(bool)
    return int(
        _count_wrong(
            *_lists(adjacency.T), *_lists(adjacency), *_lists(est.adjacency().astype(bool).T)
        )
    )
