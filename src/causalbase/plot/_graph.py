"""Draw a learned network, alone or against the true one."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase.graph import DAG, PAG, PDAG, dag_to_cpdag, dag_to_pag
from causalbase.graph._export import check_names
from causalbase.graph._pag_kernels import ARROW, CIRCLE, TAIL
from causalbase.knowledge import Constraints, Knowledge
from causalbase.metrics import compare_edges
from causalbase.plot._layout import NODE_HEIGHT, compute_layout
from causalbase.plot._route import route, rows_of
from causalbase.plot._style import (
    FONT_SIZE,
    INK,
    NODE_EDGE,
    NODE_FILL,
    STATUS,
    escaped,
    font,
    label_widths,
    pyplot,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from matplotlib.axes import Axes

__all__ = ["plot_graph"]

_MAX_SIZE = (14.0, 10.0)
_HEAD_LENGTH = 0.095
_HEAD_WIDTH = 0.08
_CIRCLE = 0.032


def _resolve(graph: Any) -> tuple[DAG | PDAG | PAG, Sequence[str] | None, Knowledge | None]:
    """Return the graph to draw, the names and the knowledge, from a graph or an estimator."""
    if isinstance(graph, (DAG, PDAG, PAG)):
        return graph, None, None
    from causalbase._base import Estimator
    from causalbase.exceptions import NotFittedError

    if isinstance(graph, Estimator):
        results = (getattr(graph, name, None) for name in ("pag_", "cpdag_", "dag_", "graph_"))
        found = next((result for result in results if result is not None), None)
        if found is None:
            raise NotFittedError(f"this {type(graph).__name__} is not fitted yet; call fit first")
        names = getattr(graph, "feature_names_in_", None)
        merged = getattr(graph, "_knowledge", None)
        known = getattr(graph, "knowledge", None) if merged is None else merged()
        return found, None if names is None else [str(x) for x in names], known
    raise TypeError(
        f"plot_graph draws a DAG, a PDAG, a PAG or a fitted estimator, not {type(graph)!r}"
    )


def _class_of(truth: DAG, known: Knowledge | None, names: Sequence[str] | None) -> PDAG:
    """Return the class of `truth`, only its DAGs that agree with `known` if `truth` does."""
    if known and Constraints(known, truth.num_nodes, names).satisfied_by(truth):
        return known.class_of(truth, names)
    return dag_to_cpdag(truth)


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


def _direct(
    xy: npt.NDArray[np.float64], widths: npt.NDArray[np.float64], edges: Sequence[tuple[int, int]]
) -> list[npt.NDArray[np.float64]]:
    """Return a straight curve for each edge, bent aside if a box is in its way."""
    curves = []
    for u, v in edges:
        a, d = xy[u], xy[v] - xy[u]
        length = max(float(np.hypot(*d)), 1e-9)
        along = ((xy - a) @ d) / length**2
        off = np.abs(xy - (a + along[:, None] * d))
        passed = (along > 0) & (along < 1) & (off[:, 0] < widths / 2) & (off[:, 1] < 0.2)
        passed[[u, v]] = False
        aside = min(0.7, 0.4 * length) if passed.any() else 0.0
        c = a + d / 2 + np.array([-d[1], d[0]]) / length * aside
        start = _boundary(a, (widths[u] / 2, NODE_HEIGHT / 2), c)
        end = _boundary(xy[v], (widths[v] / 2, NODE_HEIGHT / 2), c)
        curves.append(np.array([start, start + (c - start) / 1.5, end + (c - end) / 1.5, end]))
    return curves


def plot_graph(
    graph: DAG | PDAG | PAG | Any,
    *,
    truth: DAG | PDAG | PAG | None = None,
    names: Sequence[str] | None = None,
    pos: npt.ArrayLike | None = None,
    ax: Axes | None = None,
    title: str | None = None,
) -> Axes:
    """Draw a causal graph, and, given the true one, which of its edges are right.

    Nodes are drawn as labelled boxes in layers, every arc pointing down
    (:func:`layered_layout`); an edge that skips layers goes between the nodes in
    its way. An undirected edge of an equivalence class has no
    arrowhead, and one of a PAG has its mark at each end. With `truth`, the edges are coloured by
    :func:`~causalbase.metrics.compare_edges`: correct, wrong direction
    (reversed, or directed in one graph and not in the other), extra, and,
    dashed, missing; the nodes are then placed as the true graph lays them out,
    so that the drawings of several searches line up.

    Parameters
    ----------
    graph : DAG, PDAG, PAG or fitted estimator
        The graph to draw. An estimator gives its ``cpdag_`` (``pag_``, ``dag_``
        or, for a ``Bootstrap``, ``graph_`` if it has none) and its variable
        names.
    truth : DAG, PDAG or PAG, optional
        The true graph. When `graph` is an equivalence class and `truth` a
        DAG, the class of `truth` is what it is compared with; for an
        estimator given knowledge, only the DAGs of the class that agree with it.
        For a PAG with latent variables behind it, give
        :func:`~causalbase.graph.dag_to_pag` of the true DAG.
    names : sequence of str, optional
        A label per node; by default the estimator's variable names, or the
        node indices.
    pos : array-like of shape (num_nodes, 2), optional
        Node positions, such as those of :func:`layered_layout`, in inches;
        positions on a much smaller or larger scale are rescaled to leave room
        for the boxes. By default the layered layout of `truth`, or of `graph`
        without it. Edges go around the nodes if these are in rows, as in the
        layered layout, and are straight or slightly bent otherwise.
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
        If `graph` is not a DAG, a PDAG, a PAG or a fitted estimator, or only one
        of `graph` and `truth` is a PAG.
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
    from matplotlib.collections import PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
    from matplotlib.path import Path
    from matplotlib.patheffects import withStroke

    family = font()
    drawn, found_names, known = _resolve(graph)
    n = drawn.num_nodes
    if n == 0:
        raise ValueError("the graph has no nodes to draw")
    labels = [str(x) for x in check_names(names if names is not None else found_names, n)]
    arranged = truth if truth is not None else drawn  # laid out before it becomes a class
    if truth is not None:
        if truth.num_nodes != n:
            raise ValueError(f"truth has {truth.num_nodes} nodes, the graph {n}")
        if isinstance(drawn, PDAG) and isinstance(truth, DAG):
            truth = _class_of(truth, known, found_names)
        elif isinstance(drawn, PAG) and isinstance(truth, DAG):
            truth = dag_to_pag(truth)

    # Where the nodes go.
    if pos is None:
        xy = compute_layout(arranged, labels).pos[:n]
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
                xy = xy * (float(label_widths(labels).mean()) + 0.3) / spacing
    widths = label_widths(labels)

    # Edges: what to draw, and in which style.
    if truth is None:
        edges = [(u, v, ends, "plain") for (u, v), ends in _ends(drawn).items()]
        counts: dict[str, int] = {}
    else:
        c = compare_edges(truth, drawn)
        learned, real = _ends(drawn), _ends(truth)
        edges = [(u, v, learned[u, v], "correct") for u, v in c.correct]
        edges += [(u, v, learned[u, v], "misoriented") for u, v in c.misoriented]
        edges += [(u, v, learned[u, v], "extra") for u, v in c.extra]
        edges += [(u, v, real[u, v], "missing") for u, v in c.missing]
        counts = {k: len(getattr(c, k)) for k in ("correct", "misoriented", "extra", "missing")}

    pairs = [(u, v) for u, v, _, _ in edges]
    rows = rows_of(xy[:, 1])
    curves = _direct(xy, widths, pairs) if rows is None else route(xy, widths, rows, pairs)

    # How much the drawing must shrink to fit: text and lines shrink with it.
    half = np.column_stack([widths / 2, np.full(n, NODE_HEIGHT / 2)])
    reach = np.vstack([xy - half, xy + half, *curves])
    lo, hi = reach.min(axis=0), reach.max(axis=0)
    margin = 0.25
    extent = hi - lo + 2 * margin
    # The legend in one row, at full size: about 2 inches per entry.
    legend_width = 8.0 if truth is not None else 0.0
    columns = 4
    if ax is None:
        legend_room = 0.45 if truth is not None else 0.0
        title_room = 0.35 if title else 0.0
        need = extent + np.array([0.0, legend_room + title_room])
        need[0] = max(need[0], legend_width)
        scale = min(1.0, _MAX_SIZE[0] / need[0], _MAX_SIZE[1] / need[1])
        fig = plt.figure(figsize=tuple(np.maximum(need * scale, 1.0)))
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0 - title_room / need[1]))
    else:
        box = ax.get_position()
        fw, fh = _size(ax)
        wide, high = box.width * fw, box.height * fh
        columns = 4 if 0.8 * legend_width <= wide else 2
        room = (0.4 if columns == 4 else 0.55) if truth is not None else 0.0
        scale = max(min(1.2, wide / extent[0], (high - room) / extent[1]), 0.05)
        legend_room = room / scale
    text_scale = min(max(scale, 0.8), 1.0)  # of the legend and the title
    ax.set_xlim(lo[0] - margin, hi[0] + margin)
    ax.set_ylim(lo[1] - margin - legend_room, hi[1] + margin)
    ax.set_aspect("equal")
    ax.set_axis_off()

    figure: Any = ax.figure
    surface = figure.get_facecolor()
    order = sorted(range(len(edges)), key=lambda e: float(STATUS[edges[e][3]]["width"]))
    heads: list[list[Any]] = []
    head_colors: list[str] = []
    for e in order:
        _, _, ends, kind = edges[e]
        style = STATUS[kind]
        curve = curves[e].copy()
        for mark, line in zip(ends, (curve[::-1], curve), strict=True):  # views of the curve
            if mark == TAIL:
                continue
            tip = line[-1].copy()
            along = tip - line[-2]
            along = along / max(float(np.hypot(*along)), 1e-9)
            if mark == CIRCLE:
                centre = tip - _CIRCLE * along
                ax.add_patch(
                    Circle(
                        (float(centre[0]), float(centre[1])),
                        _CIRCLE,
                        facecolor=surface,
                        edgecolor=style["color"],
                        linewidth=style["width"] * scale,
                        zorder=2.5,
                    )
                )
                line[-2:] -= 2 * _CIRCLE * along
                continue
            across = _HEAD_WIDTH / 2 * np.array([-along[1], along[0]])
            base = tip - _HEAD_LENGTH * along
            heads.append([tip, base + across, base - across])
            head_colors.append(style["color"])
            line[-2:] -= 0.9 * _HEAD_LENGTH * along  # the line ends inside the head
        gap = withStroke(
            linewidth=(style["width"] + 2.0) * scale, foreground=surface, capstyle="butt"
        )
        ax.add_patch(
            PathPatch(
                Path(curve, [Path.MOVETO] + [Path.CURVE4] * (len(curve) - 1)),
                fill=False,
                linewidth=style["width"] * scale,
                linestyle=style["style"],
                edgecolor=style["color"],
                capstyle="butt",
                joinstyle="round",
                path_effects=[gap],  # where it goes over another edge
                zorder=2,
            )
        )
    ax.add_collection(
        PolyCollection(
            heads,
            facecolors=head_colors,
            edgecolors=head_colors,
            linewidths=0.6 * scale,
            joinstyle="round",
            zorder=2.5,
        ),
        autolim=False,
    )

    # Nodes on top.
    for i in range(n):
        w, h = widths[i], NODE_HEIGHT
        ax.add_patch(
            FancyBboxPatch(
                (xy[i, 0] - w / 2, xy[i, 1] - h / 2),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={h * 0.32}",
                facecolor=NODE_FILL,
                edgecolor=NODE_EDGE,
                linewidth=0.8 * scale,
                zorder=3,
            )
        )
        ax.text(
            xy[i, 0],
            xy[i, 1],
            escaped(labels[i]),
            ha="center",
            va="center_baseline",
            fontsize=FONT_SIZE * scale,
            color=INK,
            zorder=4,
            **family,
        )

    if truth is not None:
        names_of = {
            "correct": "Correct",
            "misoriented": "Wrong marks" if isinstance(drawn, PAG) else "Wrong direction",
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
            loc="lower center",
            borderaxespad=0.6,
            bbox_to_anchor=(0.5, 0.0),
            ncol=columns,
            frameon=False,
            prop={"size": FONT_SIZE * text_scale, **family},
            labelcolor=INK,
            handlelength=2.2,
            columnspacing=1.6,
        )
    if title:
        ax.set_title(
            title,
            fontsize=FONT_SIZE * 1.3 * text_scale,
            fontweight="bold",
            color=INK,
            **family,
        )
    return ax


def _size(ax: Axes) -> tuple[float, float]:
    """Return the width and height of the figure of `ax`, in inches."""
    figure: Any = ax.figure
    root = getattr(figure, "figure", figure)  # a subfigure's own figure
    width, height = root.get_size_inches()
    return float(width), float(height)


def _ends(graph: DAG | PDAG | PAG) -> dict[tuple[int, int], tuple[int, int]]:
    """Return the marks at both ends of each edge ``(u, v)``; an undirected one has two tails."""
    if isinstance(graph, PAG):
        M = graph.marks
        return {(u, v): (int(M[v, u]), int(M[u, v])) for u, _, v in graph.edges()}
    directed = graph.edges() if isinstance(graph, DAG) else graph.directed_edges()
    undirected = [] if isinstance(graph, DAG) else graph.undirected_edges()
    return dict.fromkeys(directed, (TAIL, ARROW)) | dict.fromkeys(undirected, (TAIL, TAIL))
