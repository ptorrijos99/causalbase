"""Layered drawing of a DAG, in the manner of Sugiyama, Tagawa and Toda (1981).

The nodes are put in layers so that every arc points down; an arc that skips
layers is split into a chain of dummy nodes, one per layer crossed, which keep
room for it and later give it a smooth route. The order within each layer is
improved by barycentre sweeps and swaps of neighbours from several starts,
keeping the order with the fewest crossings, and the horizontal positions are
then pulled towards the neighbours' by isotonic regression, which keeps the
boxes of a layer from overlapping.

Every length is in inches at full size: :func:`causalbase.plot.plot_graph`
scales the drawing, text included, to the axes it gets.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from causalbase.exceptions import CycleError
from causalbase.graph import DAG, PAG
from causalbase.plot._style import label_widths

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from causalbase.graph import PDAG

__all__ = ["Layout", "as_dag", "compute_layout", "layered_layout"]

NODE_HEIGHT = 0.3
"""Height of a node's box."""

LAYER_GAP = 0.9
"""Vertical distance between layers."""

_NODE_GAP = 0.25
_DUMMY_WIDTH = 0.1


@dataclass
class Layout:
    """Where everything goes: real nodes first, then the dummies of long arcs."""

    pos: npt.NDArray[np.float64]
    widths: npt.NDArray[np.float64]
    routes: dict[tuple[int, int], list[int]]
    """For each arc ``(u, v)`` of the layered DAG, the nodes its route visits."""


def as_dag(graph: DAG | PDAG | PAG) -> DAG:
    """Return `graph` if it is a DAG, else a DAG of the class it describes.

    A DAG with latent variables need not have the edges of its PAG; the result
    then follows its arrows as far as they close no cycle.
    """
    if isinstance(graph, DAG):
        return graph
    if isinstance(graph, PAG):
        rank = {"-->": 0, "o->": 1, "o-o": 2, "<->": 3}
        return _acyclic(
            graph.num_nodes,
            [(u, v) for u, _, v in sorted(graph.edges(), key=lambda e: rank[e[1]])],
        )
    try:
        return graph.to_dag()
    except (ValueError, CycleError):
        return _acyclic(graph.num_nodes, graph.directed_edges() + graph.undirected_edges())


def _acyclic(n: int, edges: list[tuple[int, int]]) -> DAG:
    """Return a DAG with `edges`, each turned round if it would close a cycle as it is."""
    dag = DAG(n)
    for u, v in edges:
        try:
            dag.add_edge(u, v)
        except CycleError:
            dag.add_edge(v, u)
    return dag


def _layers(dag: DAG) -> list[int]:
    """Return the layer of every node: longest path from a root, sources pulled down."""
    order = dag.topological_order()
    layer = [0] * dag.num_nodes
    for v in order:
        parents = dag.parents(v)
        if parents:
            layer[v] = max(layer[p] for p in parents) + 1
    # A root goes just above its highest child, not up at the top.
    for v in reversed(order):
        children = dag.children(v)
        if children and not dag.parents(v):
            layer[v] = min(layer[c] for c in children) - 1
    low = min(layer, default=0)
    return [x - low for x in layer]


def _crossings(upper: dict[int, int], lower: dict[int, int], arcs: list[tuple[int, int]]) -> int:
    """Return the crossings between two layers, from each node's index in its layer."""
    if len(arcs) < 2:
        return 0
    a = np.array([upper[u] for u, _ in arcs])
    b = np.array([lower[v] for _, v in arcs])
    da = a[:, None] - a[None, :]
    db = b[:, None] - b[None, :]
    return int(np.count_nonzero((da * db) < 0) // 2)


def _pair(left: list[int], right: list[int]) -> int:
    """Return the crossings of two nodes' arcs, given the sorted places of their neighbours."""
    return sum(bisect_left(right, place) for place in left)


def _ordered(rows: list[list[int]], up: list[list[int]], down: list[list[int]]) -> list[list[int]]:
    """Return the nodes of each layer in an order that crosses few arcs.

    Barycentre sweeps, each layer then improved by swaps of neighbours, from
    the given order and from random ones; the best order found is kept.
    """
    size = sum(map(len, rows))
    index = {v: i for row in rows for i, v in enumerate(row)}

    def total() -> int:
        return sum(
            _crossings(index, index, [(a, b) for a in upper for b in down[a]]) for upper in rows
        )

    def swap(row: list[int]) -> None:
        near = {v: [sorted(index[w] for w in side[v]) for side in (up, down)] for v in row}
        for _ in range(len(row)):
            moved = False
            for i in range(len(row) - 1):
                a, b = near[row[i]], near[row[i + 1]]
                now = _pair(a[0], b[0]) + _pair(a[1], b[1])
                if now and now > _pair(b[0], a[0]) + _pair(b[1], a[1]):
                    row[i], row[i + 1] = row[i + 1], row[i]
                    moved = True
            if not moved:
                break
        index.update((v, i) for i, v in enumerate(row))

    best, kept = total(), [row[:] for row in rows]
    rng = np.random.default_rng(0)
    for start in range(1 + min(20, 2000 // max(size, 1))):
        if best == 0:
            break
        if start:
            rows = [[row[i] for i in rng.permutation(len(row))] for row in rows]
            index.update((v, i) for row in rows for i, v in enumerate(row))
        stale = 0
        for sweep in range(24 if size <= 300 else 6):
            nbrs = down if sweep % 2 else up
            for row in rows[::-1] if sweep % 2 else rows:
                mean = {v: np.mean([index[w] for w in nbrs[v]]) for v in row if nbrs[v]}
                row.sort(key=lambda v: mean.get(v, index[v]))
                index.update((v, i) for i, v in enumerate(row))
                swap(row)
            now = total()
            stale += 1
            if now < best:
                best, kept, stale = now, [row[:] for row in rows], 0
            if best == 0 or stale == 6:
                break
    return kept


def _isotonic(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the nondecreasing sequence closest to `values` in least squares (PAVA)."""
    sums: list[float] = []
    counts: list[int] = []
    for value in values:
        sums.append(float(value))
        counts.append(1)
        while len(sums) > 1 and sums[-2] / counts[-2] > sums[-1] / counts[-1]:
            s, c = sums.pop(), counts.pop()
            sums[-1] += s
            counts[-1] += c
    return np.repeat([s / c for s, c in zip(sums, counts, strict=True)], counts)


def compute_layout(graph: DAG | PDAG | PAG, labels: Sequence[str]) -> Layout:
    """Lay out `graph`, its nodes in boxes as wide as `labels` need."""
    dag = as_dag(graph)
    n = dag.num_nodes
    layer = _layers(dag)
    widths = label_widths([str(label) for label in labels]).tolist()

    # Split the arcs that skip layers into chains of dummies.
    up: list[list[int]] = [[] for _ in range(n)]
    down: list[list[int]] = [[] for _ in range(n)]
    routes: dict[tuple[int, int], list[int]] = {}
    for u, v in dag.edges():
        chain = [u]
        for k in range(layer[u] + 1, layer[v]):
            d = len(layer)
            layer.append(k)
            widths.append(_DUMMY_WIDTH)
            up.append([])
            down.append([])
            chain.append(d)
        chain.append(v)
        for a, b in zip(chain, chain[1:], strict=False):
            down[a].append(b)
            up[b].append(a)
        routes[(u, v)] = chain

    n_layers = max(layer, default=0) + 1
    rows: list[list[int]] = [[] for _ in range(n_layers)]
    rank = {v: i for i, v in enumerate(dag.topological_order())}
    for v in sorted(range(len(layer)), key=lambda v: (rank.get(v, n), v)):
        rows[layer[v]].append(v)

    rows = _ordered(rows, up, down)

    # Positions: pull each node towards its neighbours, with room for every box.
    x = np.zeros(len(layer))
    offsets: list[npt.NDArray[np.float64]] = []
    for row in rows:
        w = np.array([widths[v] for v in row])
        gaps = (w[:-1] + w[1:]) / 2 + _NODE_GAP
        c = np.concatenate([[0.0], np.cumsum(gaps)])
        offsets.append(c)
        x[row] = c - c[-1] / 2 if len(c) else c
    for sweep in range(8):
        downward = sweep % 2 == 0
        order = range(1, n_layers) if downward else range(n_layers - 2, -1, -1)
        for k in order:
            row, c = rows[k], offsets[k]
            nbrs = up if downward else down
            target = np.array([np.mean([x[w] for w in nbrs[v]]) if nbrs[v] else x[v] for v in row])
            x[row] = c + _isotonic(target - c)
    if len(x):
        x -= (x.min() + x.max()) / 2

    y = np.array([(n_layers - 1 - k) * LAYER_GAP for k in layer], dtype=float)
    return Layout(np.column_stack([x, y]), np.array(widths), routes)


def layered_layout(graph: DAG | PDAG | PAG, names: Sequence[str] | None = None) -> np.ndarray:
    """Return positions that draw `graph` in layers, every arc pointing down.

    The layers follow the longest path from a root, and the order within each
    layer is chosen to cross few arcs (Sugiyama, Tagawa and Toda, 1981). An
    equivalence class is laid out as one of its DAGs.

    Parameters
    ----------
    graph : DAG, PDAG or PAG
        The graph to lay out.
    names : sequence of str, optional
        The node labels, whose lengths set how much room each node takes; the
        node indices by default.

    Returns
    -------
    ndarray of shape (num_nodes, 2)
        The position of every node, in inches at full size. Pass it to
        :func:`plot_graph` as `pos` to draw several graphs over the same nodes
        in the same places.

    Raises
    ------
    ValueError
        If `names` does not have one entry per node.

    Examples
    --------
    >>> from causalbase.graph import DAG
    >>> from causalbase.plot import layered_layout
    >>> pos = layered_layout(DAG.from_edges(3, [(0, 1), (1, 2)]))
    >>> bool(pos[0, 1] > pos[1, 1] > pos[2, 1])
    True
    """
    from causalbase.graph._export import check_names

    labels = check_names(names, graph.num_nodes)
    return compute_layout(graph, [str(label) for label in labels]).pos[: graph.num_nodes].copy()
