"""Layered drawing of a DAG, in the manner of Sugiyama, Tagawa and Toda (1981).

The nodes are put in layers so that every arc points down; an arc that skips
layers is split into a chain of dummy nodes, one per layer crossed, which keep
room for it and later give it a smooth route. The order within each layer is
improved by barycentre sweeps, keeping the order with the fewest crossings,
and the horizontal positions are then pulled towards the neighbours' by
isotonic regression, which keeps the boxes of a layer from overlapping.

Every length is in inches at full size: :func:`causalbase.plot.plot_graph`
scales the drawing, text included, to the axes it gets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from causalbase.exceptions import CycleError
from causalbase.graph import DAG

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from causalbase.graph import PDAG

__all__ = ["Layout", "as_dag", "compute_layout", "label_width", "layered_layout"]

NODE_HEIGHT = 0.3
"""Height of a node's box."""

LAYER_GAP = 0.85
"""Vertical distance between layers."""

_NODE_GAP = 0.25
_DUMMY_WIDTH = 0.1
_CHAR_WIDTH = 0.075  # about 9 pt sans serif


def label_width(label: str) -> float:
    """Return the width of the box of a node labelled `label`."""
    return max(0.45, _CHAR_WIDTH * len(label) + 0.24)


@dataclass
class Layout:
    """Where everything goes: real nodes first, then the dummies of long arcs."""

    pos: npt.NDArray[np.float64]
    widths: npt.NDArray[np.float64]
    routes: dict[tuple[int, int], list[int]]
    """For each arc ``(u, v)`` of the layered DAG, the nodes its route visits."""


def as_dag(graph: DAG | PDAG) -> DAG:
    """Return `graph` if it is a DAG, else a DAG of the class it describes."""
    if isinstance(graph, DAG):
        return graph
    try:
        return graph.to_dag()
    except (ValueError, CycleError):
        # Not extendable to a DAG: keep what does not close a cycle.
        dag = DAG(graph.num_nodes)
        for u, v in graph.directed_edges() + graph.undirected_edges():
            try:
                dag.add_edge(u, v)
            except CycleError:
                continue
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


def compute_layout(graph: DAG | PDAG, labels: Sequence[str]) -> Layout:
    """Lay out `graph`, its nodes in boxes as wide as `labels` need."""
    dag = as_dag(graph)
    n = dag.num_nodes
    layer = _layers(dag)
    widths = [label_width(str(label)) for label in labels]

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

    # Order each layer by barycentre sweeps, keeping the order with fewest crossings.
    def total(rows: list[list[int]]) -> int:
        index = {v: i for row in rows for i, v in enumerate(row)}
        out = 0
        for k in range(n_layers - 1):
            arcs = [(a, b) for a in rows[k] for b in down[a]]
            out += _crossings(index, index, arcs)
        return out

    best, best_rows = total(rows), [row[:] for row in rows]
    sweeps = 24 if len(layer) <= 300 else 6
    for sweep in range(sweeps):
        downward = sweep % 2 == 0
        span = range(1, n_layers) if downward else range(n_layers - 2, -1, -1)
        for k in span:
            ref = rows[k - 1] if downward else rows[k + 1]
            where = {v: i for i, v in enumerate(ref)}
            nbrs = up if downward else down

            def key(
                item: tuple[int, int],
                where: dict[int, int] = where,
                nbrs: list[list[int]] = nbrs,
            ) -> float:
                i, v = item
                found = [where[w] for w in nbrs[v] if w in where]
                return float(np.mean(found)) if found else float(i)

            rows[k] = [v for _, v in sorted(enumerate(rows[k]), key=key)]
        now = total(rows)
        if now < best:
            best, best_rows = now, [row[:] for row in rows]
        if best == 0:
            break
    rows = best_rows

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


def layered_layout(graph: DAG | PDAG, names: Sequence[str] | None = None) -> np.ndarray:
    """Return positions that draw `graph` in layers, every arc pointing down.

    The layers follow the longest path from a root, and the order within each
    layer is chosen to cross few arcs (Sugiyama, Tagawa and Toda, 1981). An
    equivalence class is laid out as one of its DAGs.

    Parameters
    ----------
    graph : DAG or PDAG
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
