"""The structural intervention distance between two DAGs.

:func:`sid` (Peters and Bühlmann, 2015) scores an estimate by its interventional
claims rather than by its edges: it counts the ordered pairs ``(x, y)`` whose
interventional distribution comes out wrong when the analyst adjusts for the
parents of ``x`` in the estimate while the data follow the true graph. One
reversed edge can change many such claims and leave the SHD at one.

The adjustment criterion it rests on is that of Shpitser, VanderWeele and Robins
(2010), tested as d-separation with Koller and Friedman's ``Reachable``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from causalbase.graph.dag import DAG

__all__ = ["sid"]


def _descendant_matrix(dag: DAG) -> npt.NDArray[np.bool_]:
    """Return ``reach`` with ``reach[i, j]`` true iff `j` is a strict descendant of `i`.

    One sweep in reverse topological order, adding each child's row to its
    parent's.
    """
    p = dag.num_nodes
    reach = np.zeros((p, p), dtype=bool)
    for v in reversed(dag.topological_order()):
        row = reach[v]
        for c in dag.children(v):
            row[c] = True
            row |= reach[c]
    return reach


def _reachable(
    parents: Sequence[Sequence[int]],
    children: Sequence[Sequence[int]],
    source: int,
    z_mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    """Return a mask of the nodes d-connected to `source` given the set in `z_mask`.

    Koller and Friedman's ``Reachable`` (Algorithm 3.1): the conditioning set
    and its ancestors are marked first, which are the colliders a trail may pass
    through, and the graph is then walked in states ``(node, direction)``, the
    direction recording whether the node was entered from a child or a parent.
    Members of the conditioning set are never marked.
    """
    p = len(parents)
    in_ancestry = z_mask.copy()
    stack = [v for v in range(p) if z_mask[v]]
    while stack:
        v = stack.pop()
        for u in parents[v]:
            if not in_ancestry[u]:
                in_ancestry[u] = True
                stack.append(u)

    # Direction 0: entered from a child; 1: entered from a parent. State 2 * v + d.
    visited = np.zeros(2 * p, dtype=bool)
    reached = np.zeros(p, dtype=bool)
    frontier = [(source, 0)]
    while frontier:
        v, direction = frontier.pop()
        state = 2 * v + direction
        if visited[state]:
            continue
        visited[state] = True
        blocked = bool(z_mask[v])
        if not blocked:
            reached[v] = True
        if direction == 0:
            # A non-collider: the trail goes on both ways unless v is conditioned on.
            if not blocked:
                for u in parents[v]:
                    if not visited[2 * u]:
                        frontier.append((u, 0))
                for c in children[v]:
                    if not visited[2 * c + 1]:
                        frontier.append((c, 1))
        else:
            # Down is a non-collider; turning up makes v a collider, open only
            # when v or one of its descendants is conditioned on.
            if not blocked:
                for c in children[v]:
                    if not visited[2 * c + 1]:
                        frontier.append((c, 1))
            if in_ancestry[v]:
                for u in parents[v]:
                    if not visited[2 * u]:
                        frontier.append((u, 0))
    return reached


def _adjustment_ok(
    parents: list[list[int]],
    children: list[list[int]],
    reach: npt.NDArray[np.bool_],
    x: int,
    y: int,
    z_mask: npt.NDArray[np.bool_],
) -> bool:
    """Return whether the set in `z_mask` satisfies the adjustment criterion for ``(x, y)``.

    No member may descend from a node on a directed path from `x` to `y`, and
    the set must d-separate `x` and `y` in the proper back-door graph, which
    drops the first edge of each such path. The adjacency lists are restored
    before returning.
    """
    p = reach.shape[0]
    if reach[x, y]:
        on_path = np.asarray(reach[x] & reach[:, y], dtype=bool)
        on_path[y] = True
        on_path[x] = False
    else:
        on_path = np.zeros(p, dtype=bool)

    forbidden = on_path.copy()
    for w in np.nonzero(on_path)[0]:
        forbidden |= reach[w]
    if bool((forbidden & z_mask).any()):
        return False

    cut = [c for c in children[x] if on_path[c]]
    if cut:
        children[x] = [c for c in children[x] if not on_path[c]]
        for c in cut:
            parents[c] = [u for u in parents[c] if u != x]
    try:
        return not bool(_reachable(parents, children, x, z_mask)[y])
    finally:
        if cut:
            children[x] = sorted([*children[x], *cut])
            for c in cut:
                parents[c] = sorted([*parents[c], x])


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

    reach = _descendant_matrix(true)
    parents = [sorted(true.parents(v)) for v in range(p)]
    children = [sorted(true.children(v)) for v in range(p)]

    wrong = 0
    for x in range(p):
        parents_est = est.parents(x)
        z_mask = np.zeros(p, dtype=bool)
        if parents_est:
            z_mask[list(parents_est)] = True
        for y in range(p):
            if x == y:
                continue
            if y in parents_est:
                if reach[x, y]:
                    wrong += 1
            elif not _adjustment_ok(parents, children, reach, x, y, z_mask):
                wrong += 1
    return wrong
