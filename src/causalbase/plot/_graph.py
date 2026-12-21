"""Draw a learned network, alone or against the true one."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase.graph import DAG, PDAG, dag_to_cpdag
from causalbase.graph._export import check_names
from causalbase.metrics import compare_edges
from causalbase.plot._layout import LAYER_GAP, NODE_HEIGHT, compute_layout, label_width
from causalbase.plot._style import INK, NODE_EDGE, NODE_FILL, STATUS, pyplot

if TYPE_CHECKING:
    import numpy.typing as npt
    from matplotlib.axes import Axes

__all__ = ["plot_graph"]

_FONT_SIZE = 9.0
_MAX_SIZE = (14.0, 10.0)


def _resolve(graph: Any) -> tuple[DAG | PDAG, Sequence[str] | None]:
    """Return the graph to draw and the variable names, from a graph or a fitted estimator."""
    if isinstance(graph, (DAG, PDAG)):
        return graph, None
    from causalbase._base import Estimator
    from causalbase.exceptions import NotFittedError

    if isinstance(graph, Estimator):
        found = getattr(graph, "cpdag_", None)
        if found is None:
            found = getattr(graph, "dag_", None)
        if found is None:
            raise NotFittedError(f"this {type(graph).__name__} is not fitted yet; call fit first")
        names = getattr(graph, "feature_names_in_", None)
        return found, None if names is None else [str(x) for x in names]
    raise TypeError(f"plot_graph draws a DAG, a PDAG or a fitted estimator, not {type(graph)!r}")


def _boundary(
    center: npt.NDArray[np.float64], half: tuple[float, float], toward: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return where the segment from `center` to `toward` leaves the box of half-size `half`."""
    d = toward - center
    if not np.any(d):
        return center
    tx = half[0] / abs(d[0]) if d[0] else np.inf
    ty = half[1] / abs(d[1]) if d[1] else np.inf
    t = min(tx, ty)
    gap = 0.025 / float(np.hypot(*d))
    return center + d * min(t + gap, 0.5)


def _smooth(points: list[npt.NDArray[np.float64]]) -> tuple[list[Any], list[Any]]:
    """Return the vertices and codes of a smooth curve through `points` (Catmull-Rom)."""
    from matplotlib.path import Path

    verts = [points[0]]
    codes = [Path.MOVETO]
    if len(points) == 2:
        return [*verts, points[1]], [*codes, Path.LINETO]
    padded = [points[0], *points, points[-1]]
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1 : i + 3]
        verts += [p1 + (p2 - p0) / 6, p2 - (p3 - p1) / 6, p2]
        codes += [Path.CURVE4] * 3
    return verts, codes


def _arc(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> list[Any]:
    """Return a point that bends the edge from `a` to `b` aside."""
    mid = (a + b) / 2
    d = b - a
    normal = np.array([-d[1], d[0]]) / max(float(np.hypot(*d)), 1e-9)
    return [a, mid + normal * min(0.35, 0.15 * float(np.hypot(*d))), b]


def plot_graph(
    graph: DAG | PDAG | Any,
    *,
    truth: DAG | PDAG | None = None,
    names: Sequence[str] | None = None,
    pos: npt.ArrayLike | None = None,
    ax: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Draw a causal graph, and, given the true one, which of its edges are right.

    Nodes are drawn as labelled boxes in layers, every arc pointing down
    (:func:`layered_layout`); an arc that skips layers is routed between the
    nodes in its way. An undirected edge of an equivalence class has no
    arrowhead. With `truth`, the edges are coloured by
    :func:`~causalbase.metrics.compare_edges`: correct, wrong direction
    (reversed, or directed in one graph and not in the other), extra, and,
    dashed, missing; the nodes are then placed as the true graph lays them out,
    so that the drawings of several searches line up.

    Parameters
    ----------
    graph : DAG, PDAG or fitted estimator
        The graph to draw. An estimator gives its ``cpdag_`` (``dag_`` if it
        has none) and its variable names.
    truth : DAG or PDAG, optional
        The true graph. When `graph` is an equivalence class and `truth` a
        DAG, the class of `truth` is what it is compared with.
    names : sequence of str, optional
        A label per node; by default the estimator's variable names, or the
        node indices.
    pos : array-like of shape (num_nodes, 2), optional
        Node positions, such as those of :func:`layered_layout`, in inches;
        positions on a much smaller or larger scale are rescaled to leave room
        for the boxes. By default the layered layout of `truth`, or of `graph`
        without it, whose arcs that skip layers are routed around the nodes
        (with `pos`, every edge is drawn straight or slightly bent).
    ax : matplotlib Axes, optional
        Where to draw. By default a new figure, sized to the graph.
    title : str, optional
        The title of the axes.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Raises
    ------
    TypeError
        If `graph` is not a DAG, a PDAG or a fitted estimator.
    ValueError
        If the graph has no nodes, or `names`, `pos` or `truth` does not have
        one entry per node.
    ImportError
        If matplotlib is not installed (``pip install "causalbase[plot]"``).

    Examples
    --------
    >>> from causalbase import GES
    >>> from causalbase.datasets import load_asia
    >>> from causalbase.plot import plot_graph
    >>> bundle = load_asia()
    >>> ax = plot_graph(GES().fit(bundle.data), truth=bundle.truth)
    """
    plt = pyplot()
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from matplotlib.path import Path

    drawn, found_names = _resolve(graph)
    n = drawn.num_nodes
    if n == 0:
        raise ValueError("the graph has no nodes to draw")
    labels = [str(x) for x in check_names(names if names is not None else found_names, n)]
    arranged = truth if truth is not None else drawn  # laid out before it becomes a class
    if truth is not None:
        if truth.num_nodes != n:
            raise ValueError(f"truth has {truth.num_nodes} nodes, the graph {n}")
        if isinstance(drawn, PDAG) and isinstance(truth, DAG):
            truth = dag_to_cpdag(truth)

    # Where the nodes go, and the routes of the arcs that skip layers.
    if pos is None:
        layout = compute_layout(arranged, labels)
        xy = layout.pos
        routes = layout.routes
    else:
        xy = np.asarray(pos, dtype=float)
        if xy.shape != (n, 2) or not np.isfinite(xy).all():
            raise ValueError(f"pos must be a finite array of shape ({n}, 2), got {xy.shape}")
        if n > 1:
            # Positions in other units (a spring layout in [-1, 1], say) are
            # rescaled so that nodes are about a box apart; those of
            # layered_layout are in inches already and are kept.
            d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
            np.fill_diagonal(d, np.inf)
            spacing = float(np.median(d.min(1)))
            if spacing > 0 and not 0.4 <= spacing <= 5.0:
                xy = xy * (float(np.mean([label_width(s) for s in labels])) + 0.3) / spacing
        routes = {}
    widths = np.array([label_width(s) for s in labels])

    # How much the drawing must shrink to fit: text and lines shrink with it.
    # The routes of long arcs bend through the dummies, which may lie outside the nodes.
    lo = np.array([min((xy[:n, 0] - widths / 2).min(), xy[:, 0].min() - 0.15), xy[:n, 1].min()]) - [
        0.0,
        NODE_HEIGHT / 2,
    ]
    hi = np.array([max((xy[:n, 0] + widths / 2).max(), xy[:, 0].max() + 0.15), xy[:n, 1].max()]) + [
        0.0,
        NODE_HEIGHT / 2,
    ]
    margin = 0.25
    extent = hi - lo + 2 * margin
    # The legend in one row, at full size: about 2 inches per entry.
    legend_width = 8.0 if truth is not None else 0.0
    if ax is None:
        legend_room = 0.45 if truth is not None else 0.0
        title_room = 0.35 if title else 0.0
        need = extent + np.array([0.0, legend_room + title_room])
        need[0] = max(need[0], legend_width)
        scale = min(1.0, _MAX_SIZE[0] / need[0], _MAX_SIZE[1] / need[1])
        fig = plt.figure(figsize=tuple(np.maximum(need * scale, 1.0)))
        bottom = legend_room / need[1]
        ax = fig.add_axes((0.0, bottom, 1.0, 1.0 - bottom - title_room / need[1]))
    else:
        box = ax.get_position()
        fw, fh = _size(ax)
        scale = min(1.5, box.width * fw / extent[0], box.height * fh / extent[1])
    box = ax.get_position()
    room = box.width * _size(ax)[0]
    columns = 4 if legend_width * max(scale, 0.8) <= room + 0.1 else 2
    ax.set_xlim(lo[0] - margin, hi[0] + margin)
    ax.set_ylim(lo[1] - margin, hi[1] + margin)
    ax.set_aspect("equal")
    ax.set_axis_off()

    # Edges: what to draw, and in which style.
    if truth is None:
        edges = [(u, v, True, "plain") for u, v in drawn_edges(drawn, directed=True)]
        edges += [(u, v, False, "plain") for u, v in drawn_edges(drawn, directed=False)]
        counts: dict[str, int] = {}
    else:
        c = compare_edges(truth, drawn)
        directed_learned = set(drawn_edges(drawn, directed=True))
        directed_true = set(drawn_edges(truth, directed=True))
        edges = [(u, v, (u, v) in directed_learned, "correct") for u, v in c.correct]
        edges += [(u, v, (u, v) in directed_learned, "misoriented") for u, v in c.misoriented]
        edges += [(u, v, (u, v) in directed_learned, "extra") for u, v in c.extra]
        edges += [(u, v, (u, v) in directed_true, "missing") for u, v in c.missing]
        counts = {k: len(getattr(c, k)) for k in ("correct", "misoriented", "extra", "missing")}

    half = (0.0, NODE_HEIGHT / 2)
    for u, v, directed, kind in edges:
        if (u, v) in routes:
            points = [xy[w] for w in routes[(u, v)]]
        elif (v, u) in routes:
            points = [xy[w] for w in reversed(routes[(v, u)])]
        else:
            a, b = xy[u], xy[v]
            straight = abs(a[1] - b[1]) <= LAYER_GAP * 1.01 and a[1] != b[1]
            points = [a, b] if straight or pos is not None else _arc(a, b)
        start = _boundary(xy[u], (widths[u] / 2, half[1]), points[1])
        end = _boundary(xy[v], (widths[v] / 2, half[1]), points[-2])
        verts, codes = _smooth([start, *points[1:-1], end])
        style = STATUS[kind]
        ax.add_patch(
            FancyArrowPatch(
                path=Path(verts, codes),
                arrowstyle="-|>" if directed else "-",
                mutation_scale=11 * scale,
                linewidth=style["width"] * scale,
                linestyle=style["style"],
                color=style["color"],
                capstyle="round",
                zorder=2 if kind != "missing" else 1,
            )
        )

    # Nodes on top.
    for i in range(n):
        w, h = widths[i], NODE_HEIGHT
        ax.add_patch(
            FancyBboxPatch(
                (xy[i, 0] - w / 2, xy[i, 1] - h / 2),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={h * 0.45}",
                facecolor=NODE_FILL,
                edgecolor=NODE_EDGE,
                linewidth=1.0 * scale,
                zorder=3,
            )
        )
        ax.text(
            xy[i, 0],
            xy[i, 1],
            labels[i],
            ha="center",
            va="center_baseline",
            fontsize=_FONT_SIZE * scale,
            color=INK,
            zorder=4,
        )

    if truth is not None:
        names_of = {
            "correct": "Correct",
            "misoriented": "Wrong direction",
            "extra": "Extra",
            "missing": "Missing",
        }
        handles = [
            Line2D(
                [],
                [],
                color=STATUS[k]["color"],
                linestyle=STATUS[k]["style"],
                linewidth=STATUS[k]["width"],
                label=f"{names_of[k]} ({counts[k]})",
            )
            for k in names_of
        ]
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=columns,
            frameon=False,
            fontsize=_FONT_SIZE * max(scale, 0.8),
            labelcolor=INK,
            handlelength=2.2,
            columnspacing=1.6,
        )
    if title:
        ax.set_title(title, fontsize=_FONT_SIZE * 1.25 * max(scale, 0.8), color=INK)
    return ax


def _size(ax: Axes) -> tuple[float, float]:
    """Return the width and height of the figure of `ax`, in inches."""
    figure: Any = ax.figure
    root = getattr(figure, "figure", figure)  # a subfigure's own figure
    width, height = root.get_size_inches()
    return float(width), float(height)


def drawn_edges(graph: DAG | PDAG, *, directed: bool) -> list[tuple[int, int]]:
    """Return the directed (or undirected) edges of `graph`."""
    if isinstance(graph, DAG):
        return graph.edges() if directed else []
    return graph.directed_edges() if directed else graph.undirected_edges()
