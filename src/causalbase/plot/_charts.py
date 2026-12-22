"""Charts of what is not a graph: how often an edge comes back, and effects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from causalbase.plot._style import (
    FONT_SIZE,
    INK,
    MUTED,
    SERIES,
    arrow,
    escaped,
    new_axes,
    settle,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from causalbase.effects import Effect

__all__ = ["plot_edges", "plot_effects"]

_NO_DIRECTION = "#b7c4d8"
_ROW = 0.27
"""Height of a row of a chart, in inches."""


def plot_edges(bootstrap: Any, *, top: int = 20, ax: Axes | None = None) -> Axes:
    """Draw how often each edge comes back when the rows are drawn again.

    Each bar is an edge, as long as the fraction of the graphs that have it,
    and is split by direction: the one its name shows, none, and the other. A
    dashed line marks the ``threshold`` of ``graph_``.

    Parameters
    ----------
    bootstrap : Bootstrap
        A fitted :class:`~causalbase.resampling.Bootstrap`.
    top : int, default=20
        How many edges to draw, the most frequent ones.
    ax : matplotlib Axes, optional
        Where to draw, in the style it has. By default a new figure.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Raises
    ------
    TypeError
        If `bootstrap` is not a ``Bootstrap``.
    NotFittedError
        If it is not fitted yet.
    ValueError
        If `top` is not positive, or no graph has an edge.
    ImportError
        If matplotlib is not installed (``pip install "causalbase[plot]"``).

    Examples
    --------
    >>> from causalbase import GES, Bootstrap
    >>> from causalbase.datasets import load_asia
    >>> from causalbase.plot import plot_edges
    >>> model = Bootstrap(GES(), n_resamples=20, random_state=0)
    >>> ax = plot_edges(model.fit(load_asia().data))
    """
    from causalbase.exceptions import NotFittedError
    from causalbase.resampling import Bootstrap

    if not isinstance(bootstrap, Bootstrap):
        raise TypeError(f"plot_edges draws a fitted Bootstrap, not {type(bootstrap)!r}")
    if getattr(bootstrap, "edges_", None) is None:
        raise NotFittedError("this Bootstrap is not fitted yet; call fit first")
    if top < 1:
        raise ValueError(f"top must be positive, got {top}")
    table = bootstrap.edges_.head(top)
    if not len(table):
        raise ValueError("no graph has an edge to draw")

    own = ax is None
    if ax is None:
        ax = new_axes((6.4, 0.95 + _ROW * len(table)), grid="x")
    rows = np.arange(len(table))
    total = table["frequency"].to_numpy()
    forward, backward = table["forward"].to_numpy(), table["backward"].to_numpy()
    parts = [
        ("As shown", forward, SERIES[0]),
        ("Undirected", total - forward - backward, _NO_DIRECTION),
        ("Reversed", backward, SERIES[1]),
    ]
    start = np.zeros(len(table))
    for label, width, color in parts:
        if (width > 1e-9).any():
            ax.barh(rows, width, 0.62, left=start, color=color, label=label, linewidth=0, zorder=3)
        start = start + width
    for row, value in zip(rows, total, strict=True):
        ax.annotate(
            f"{100 * value:.0f} %",
            (value, row),
            xytext=(5, 0),
            textcoords="offset points",
            va="center_baseline",
            fontsize=FONT_SIZE * 0.95,
            color=INK,
            zorder=5,
        )
    dashes = (0, (4, 3))
    ax.axvline(
        bootstrap.threshold, color=INK, linestyle=dashes, linewidth=1, zorder=4, label="Threshold"
    )
    names = [
        f"{escaped(str(a))} {arrow(f + b > 0)} {escaped(str(c))}"
        for a, c, f, b in zip(table["from"], table["to"], forward, backward, strict=True)
    ]
    ax.set_yticks(rows, names)
    ax.set_ylim(len(table) - 0.5, -0.5)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlabel("Graphs with the edge")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=4,
        borderaxespad=0.3,
        handlelength=1.1,
        handleheight=0.9,
        columnspacing=1.4,
    )
    if own:
        settle(ax)
    return ax


def plot_effects(
    effects: Mapping[str, Effect | Sequence[Effect]],
    *,
    level: float = 0.95,
    ax: Axes | None = None,
) -> Axes:
    """Draw estimated effects with their confidence intervals, one row per cause.

    Where :func:`~causalbase.effects.possible_effects` gives several, one for
    each answer that the graph leaves open, they share the row. The numbers are
    written at the right, and a hollow dot is an effect that the graph says is
    zero.

    Parameters
    ----------
    effects : mapping of str to Effect or sequence of Effect
        What to write at each row, usually the cause, and what
        :func:`~causalbase.effects.total_effect` or
        :func:`~causalbase.effects.possible_effects` returned.
    level : float, default=0.95
        The confidence level of the intervals.
    ax : matplotlib Axes, optional
        Where to draw, in the style it has. By default a new figure.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on. The rows are at 0, 1, 2 and so on, from the top.

    Raises
    ------
    ValueError
        If there are no effects, or `level` is not between 0 and 1.
    ImportError
        If matplotlib is not installed (``pip install "causalbase[plot]"``).

    Examples
    --------
    >>> from causalbase.datasets import load_asia
    >>> from causalbase.effects import total_effect
    >>> from causalbase.plot import plot_effects
    >>> bundle = load_asia()
    >>> causes = ["smoke", "bronc", "tub"]
    >>> effects = {
    ...     c: total_effect(bundle.truth, bundle.data, c, "dysp") for c in causes
    ... }
    >>> ax = plot_effects(effects)
    """
    rows = [
        (name, list(found) if isinstance(found, Sequence) else [found])
        for name, found in effects.items()
    ]
    if not rows or not all(found for _, found in rows):
        raise ValueError("there are no effects to draw")
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level!r}")
    own = ax is None
    most = max(len(found) for _, found in rows)
    if ax is None:
        ax = new_axes((6.4, 0.75 + 0.24 * (0.45 + most) * len(rows)), grid="x")
    ax.axvline(0, color=MUTED, linewidth=1, zorder=2)
    step = 1 / (most + 0.45)
    beside = ax.get_yaxis_transform()
    for row, (_, found) in enumerate(rows):
        ordered = sorted(found, key=lambda effect: effect.value)
        for k, effect in enumerate(ordered):
            y = row + (k - (len(ordered) - 1) / 2) * step
            low, high = effect.interval(level)
            zero = effect.adjustment is None
            if not zero:
                ax.plot(
                    [low, high],
                    [y, y],
                    color=SERIES[0],
                    alpha=0.35,
                    linewidth=5,
                    solid_capstyle="round",
                    zorder=3,
                )
            ax.plot(
                [effect.value],
                [y],
                "o",
                markersize=6.5,
                markerfacecolor="white" if zero else SERIES[0],
                markeredgecolor=SERIES[0] if zero else "white",
                markeredgewidth=1.4 if zero else 0.9,
                linestyle="none",
                zorder=4,
            )
            ax.text(
                1.02,
                y,
                "0, by the graph" if zero else _short(effect.value, low, high),
                transform=beside,
                va="center_baseline",
                fontsize=FONT_SIZE * 0.95,
                color=INK,
            )
    for row in range(1, len(rows)):
        ax.axhline(row - 0.5, color="white", linewidth=1.1, zorder=1)
    ax.set_yticks(range(len(rows)), [escaped(str(name)) for name, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.margins(x=0.06)
    ax.set_xlabel(f"Effect, with its {100 * level:.3g} % confidence interval")
    if own:
        settle(ax)
    return ax


def _short(value: float, low: float, high: float) -> str:
    """Return an effect and its interval, with the decimals that its width deserves."""
    width = max(high - low, abs(value) * 1e-3, 1e-12)
    decimals = max(0, min(6, 1 - int(np.floor(np.log10(width)))))
    minus = chr(0x2212)
    texts = [f"{x:.{decimals}f}".replace("-", minus) for x in (value, low, high)]
    return f"{texts[0]}  ({texts[1]} to {texts[2]})"
