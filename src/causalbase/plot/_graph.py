"""Draw a learned network, alone or against the true one."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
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
    MUTED,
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

__all__ = ["plot_graph", "plot_graphs"]

_MAX_SIZE = (14.0, 10.0)
_HEAD_LENGTH = 0.095
_HEAD_WIDTH = 0.08
_CIRCLE = 0.032
_MARGIN = 0.25
_TITLE_ROOM = 0.35
_TITLE_SIZE = 1.3
"""Of the title, against the rest of the texts."""
_ERROR_ROOM = 0.22
_PAGE = 10.0
"""How wide the panels of :func:`plot_graphs` may be together, in inches."""


@dataclass
class _Drawing:
    """What there is to draw of one graph, in inches."""

    labels: list[str]
    xy: npt.NDArray[np.float64]
    widths: npt.NDArray[np.float64]
    edges: list[tuple[int, int, tuple[int, int], str]]
    curves: list[npt.NDArray[np.float64]]
    counts: dict[str, int]
    names_of: dict[str, str]

    def corners(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return the lower left and upper right corners of it all."""
        half = np.column_stack([self.widths / 2, np.full(len(self.widths), NODE_HEIGHT / 2)])
        reach = np.vstack([self.xy - half, self.xy + half, *self.curves])
        return reach.min(axis=0) - _MARGIN, reach.max(axis=0) + _MARGIN


def _resolve(
    graph: Any,
) -> tuple[DAG | PDAG | PAG, Sequence[str] | None, Knowledge | None, Any]:
    """Return the graph to draw, the names, the knowledge and the targets of the interventions."""
    if isinstance(graph, (DAG, PDAG, PAG)):
        return graph, None, None, None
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
        targets = getattr(graph, "targets_", None)
        return found, None if names is None else [str(x) for x in names], known, targets
    raise TypeError(
        f"plot_graph draws a DAG, a PDAG, a PAG or a fitted estimator, not {type(graph)!r}"
    )


def _class_of(
    truth: DAG, known: Knowledge | None, names: Sequence[str] | None, targets: Any
) -> PDAG:
    """Return the class of `truth`, only its DAGs that agree with `known` if `truth` does."""
    cpdag = dag_to_cpdag(truth, targets)
    if known and Constraints(known, truth.num_nodes, names).satisfied_by(truth):
        return known.class_of(cpdag, names)
    return cpdag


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
    family = font()
    drawing = _prepare(graph, truth, names, pos)
    lo, hi = drawing.corners()
    extent = hi - lo
    # The legend in one row, at full size: about 2 inches per entry.
    legend_width = 8.0 if truth is not None else 0.0
    columns = 4
    if ax is None:
        legend_room = 0.45 if truth is not None else 0.0
        title_room = _TITLE_ROOM if title else 0.0
        need = extent + np.array([0.0, legend_room + title_room])
        need[0] = max(need[0], legend_width, _title_width(title))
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
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1] - legend_room, hi[1])
    _paint(ax, drawing, scale)
    if truth is not None:
        ax.legend(
            handles=_handles(
                {f"{drawing.names_of[k]} ({n})": k for k, n in drawing.counts.items()}
            ),
            loc="lower center",
            borderaxespad=0.6,
            bbox_to_anchor=(0.5, 0.0),
            ncol=columns,
            **_legend_style(text_scale),
        )
    if title:
        ax.set_title(
            title,
            fontsize=FONT_SIZE * _TITLE_SIZE * text_scale,
            fontweight="bold",
            color=INK,
            **family,
        )
    return ax


def plot_graphs(
    graphs: Sequence[DAG | PDAG | PAG | Any],
    *,
    truth: DAG | PDAG | PAG | None = None,
    names: Sequence[str] | None = None,
    labels: Sequence[str] | None = None,
    columns: int | None = None,
) -> list[Axes]:
    """Draw several graphs over the same variables side by side.

    Each is drawn as :func:`plot_graph` does, with every variable in the same
    place in all of them, so that what differs is what one sees. With `truth`,
    the edges are coloured against it, and each panel counts its own.

    Parameters
    ----------
    graphs : sequence of DAG, PDAG, PAG or fitted estimators
        The graphs to compare, over the same variables in the same order.
    truth : DAG, PDAG or PAG, optional
        The true graph, as in :func:`plot_graph`. The variables are placed as
        it lays them out or, without it, as the first graph does.
    names : sequence of str, optional
        A label per node; by default the variable names of each estimator, or
        the node indices.
    labels : sequence of str, optional
        The title of each panel; by default the class name of an estimator.
    columns : int, optional
        Panels per row; by default as many as fit in a page.

    Returns
    -------
    list of matplotlib.axes.Axes
        The axes of each graph, in their order, in one new figure.

    Raises
    ------
    ValueError
        If there are no graphs, they do not have the same nodes, `labels` does
        not have one entry per graph, or `columns` is not positive.
    TypeError
        If one of them is not a graph nor a fitted estimator, or some are PAGs
        and `truth` is not one nor a DAG.
    ImportError
        If matplotlib is not installed (``pip install "causalbase[plot]"``).

    Examples
    --------
    >>> from causalbase import GES, PC
    >>> from causalbase.datasets import load_asia
    >>> from causalbase.plot import plot_graphs
    >>> bundle = load_asia()
    >>> models = [GES().fit(bundle.data), PC(test="chisq").fit(bundle.data)]
    >>> axes = plot_graphs(models, truth=bundle.truth)
    """
    plt = pyplot()
    family = font()
    graphs = list(graphs)
    if not graphs:
        raise ValueError("there are no graphs to draw")
    found = [_resolve(graph) for graph in graphs]
    if len({graph.num_nodes for graph, *_ in found}) > 1:
        raise ValueError("the graphs must be over the same nodes")
    if labels is None:
        own = isinstance(graphs[0], (DAG, PDAG, PAG))
        labels = ["" if own else type(graph).__name__ for graph in graphs]
    elif len(labels) != len(graphs):
        raise ValueError(f"labels has {len(labels)} entries for {len(graphs)} graphs")
    if columns is not None and columns < 1:
        raise ValueError(f"columns must be positive, got {columns}")

    arranged, found_names, *_ = found[0]
    shown = check_names(names if names is not None else found_names, arranged.num_nodes)
    if truth is not None and truth.num_nodes == arranged.num_nodes:
        arranged = truth
    pos = compute_layout(arranged, [str(x) for x in shown]).pos[: len(shown)]
    drawings = [_prepare(graph, truth, names, pos) for graph in graphs]
    corners = [drawing.corners() for drawing in drawings]
    lo = np.min([low for low, _ in corners], axis=0)
    hi = np.max([high for _, high in corners], axis=0)
    title_room = _TITLE_ROOM * any(labels) + _ERROR_ROOM * (truth is not None)
    # Room for the texts over each panel, whose middle the drawings share.
    texts = [_title_width(label) for label in labels]
    texts += [_title_width(_errors(drawing)) / _TITLE_SIZE for drawing in drawings]
    spare = max(0.0, max(texts) - float(hi[0] - lo[0])) / 2
    lo[0], hi[0] = lo[0] - spare, hi[0] + spare

    width, height = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    if columns is None:
        columns = max(1, int(_PAGE // width))
    columns = min(columns, len(graphs))
    n_rows = -(-len(graphs) // columns)
    scale = min(1.0, _MAX_SIZE[0] / (columns * width), _MAX_SIZE[1] / height)
    width, height = width * scale, height * scale
    kinds = [k for k in STATUS if any(drawing.counts.get(k) for drawing in drawings)]
    legend_room = 0.45 if kinds else 0.0
    total = max(columns * width, 1.6 * len(kinds)), n_rows * (height + title_room) + legend_room
    fig = plt.figure(figsize=total)
    left = (total[0] - columns * width) / 2
    axes = []
    for i, (drawing, label) in enumerate(zip(drawings, labels, strict=True)):
        row, column = divmod(i, columns)
        bottom = total[1] - (row + 1) * (height + title_room)
        ax = fig.add_axes(
            (
                (left + column * width) / total[0],
                bottom / total[1],
                width / total[0],
                height / total[1],
            )
        )
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        _paint(ax, drawing, scale)
        if truth is not None:
            ax.text(
                0.5,
                1.0,
                _errors(drawing),
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=FONT_SIZE,
                color=MUTED,
                **family,
            )
        if label:
            ax.set_title(
                label,
                fontsize=FONT_SIZE * _TITLE_SIZE,
                fontweight="bold",
                color=INK,
                pad=72 * _ERROR_ROOM + 2 if truth is not None else 4,
                **family,
            )
        axes.append(ax)
    if kinds:
        fig.legend(
            handles=_handles({drawings[0].names_of[k]: k for k in kinds}),
            loc="lower center",
            ncol=len(kinds),
            **_legend_style(1.0),
        )
    return axes


def _prepare(
    graph: Any,
    truth: DAG | PDAG | PAG | None,
    names: Sequence[str] | None,
    pos: npt.ArrayLike | None,
) -> _Drawing:
    """Return the nodes and edges to draw, each in its place."""
    drawn, found_names, known, targets = _resolve(graph)
    n = drawn.num_nodes
    if n == 0:
        raise ValueError("the graph has no nodes to draw")
    labels = [str(x) for x in check_names(names if names is not None else found_names, n)]
    arranged = truth if truth is not None else drawn  # laid out before it becomes a class
    if truth is not None:
        if truth.num_nodes != n:
            raise ValueError(f"truth has {truth.num_nodes} nodes, the graph {n}")
        if isinstance(drawn, PDAG) and isinstance(truth, DAG):
            truth = _class_of(truth, known, found_names, targets)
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
    names_of = {
        "correct": "Correct",
        "misoriented": "Wrong marks" if isinstance(drawn, PAG) else "Wrong direction",
        "extra": "Extra",
        "missing": "Missing",
    }
    return _Drawing(labels, xy, widths, edges, curves, counts, names_of)


def _paint(ax: Axes, drawing: _Drawing, scale: float) -> None:
    """Draw nodes and edges on `ax`, whose limits are set, text and lines shrunk by `scale`."""
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
    from matplotlib.path import Path
    from matplotlib.patheffects import withStroke

    family = font()
    labels, xy, widths = drawing.labels, drawing.xy, drawing.widths
    edges, curves = drawing.edges, drawing.curves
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
    for i in range(len(labels)):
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


def _title_width(title: str | None) -> float:
    """Return how wide a title is, in inches, with some air; bold is a tenth wider."""
    return 1.1 * _TITLE_SIZE * float(label_widths([title])[0]) if title else 0.0


def _errors(drawing: _Drawing) -> str:
    """Return how many edges of each kind there are, in words."""
    kinds = (k for k, n in drawing.counts.items() if n or k == "correct")
    return ", ".join(f"{drawing.counts[k]} {drawing.names_of[k].lower()}" for k in kinds)


def _handles(shown: dict[str, str]) -> list[Any]:
    """Return a line for the legend for each text, in the style of its kind of edge."""
    from matplotlib.lines import Line2D

    return [
        Line2D(
            [],
            [],
            color=STATUS[kind]["color"],
            linestyle=STATUS[kind]["style"],
            linewidth=STATUS[kind]["width"],
            label=label,
        )
        for label, kind in shown.items()
    ]


def _legend_style(scale: float) -> dict[str, Any]:
    return {
        "frameon": False,
        "prop": {"size": FONT_SIZE * scale, **font()},
        "labelcolor": INK,
        "handlelength": 2.2,
        "columnspacing": 1.6,
    }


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
