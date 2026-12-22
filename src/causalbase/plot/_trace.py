"""Draw how the best score of one or more searches improved."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from causalbase.plot._style import FONT_SIZE, INK, SERIES, escaped, font, new_axes, pyplot, settle

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["plot_trace"]


def _is_trace(obj: Any) -> bool:
    return (
        isinstance(obj, Sequence)
        and not isinstance(obj, str)
        and bool(obj)
        and isinstance(obj[0], (tuple, list))
        and len(obj[0]) == 3
    )


def _traces(searches: Any) -> list[tuple[str, list[tuple[float, int, float]]]]:
    """Return a default label and the trace of each search."""
    from causalbase._base import Estimator
    from causalbase.exceptions import NotFittedError

    one = isinstance(searches, Estimator) or hasattr(searches, "trace")
    items = [searches] if one else searches
    if _is_trace(items):
        items = [items]
    out = []
    for item in items:
        if isinstance(item, Estimator) and not hasattr(item, "trace_"):
            if getattr(item, "n_features_in_", None) is None:
                raise NotFittedError(
                    f"this {type(item).__name__} is not fitted yet; call fit first"
                )
            raise TypeError(f"{type(item).__name__} keeps no trace of its search")
        if hasattr(item, "trace_"):
            out.append((type(item).__name__, list(item.trace_)))
        elif hasattr(item, "trace"):
            out.append(("Search", list(item.trace)))
        elif _is_trace(item):
            out.append(("Search", list(item)))
        else:
            raise TypeError(
                "plot_trace takes fitted estimators, SearchResults or lists of "
                f"(seconds, iteration, score), not {type(item)!r}"
            )
    return out


def plot_trace(
    searches: Any,
    *,
    labels: Sequence[str] | None = None,
    x: Literal["time", "iteration"] = "time",
    ax: Axes | None = None,
) -> Axes:
    """Draw the best score of each search against time or iterations.

    Each search is a step line that rises when the search finds a better
    network, with a dot at each improvement, so searches given the same
    budget can be compared at a glance.

    Parameters
    ----------
    searches : estimator, SearchResult, or a list of them
        Fitted estimators (their ``trace_``), results of the search functions
        (their ``trace``), or the traces themselves, lists of
        ``(seconds, iteration, score)``.
    labels : sequence of str, optional
        The name of each search in the legend; by default its class name. One
        search is drawn without a legend.
    x : {"time", "iteration"}, default="time"
        The horizontal axis: seconds, or the search's iterations.
    ax : matplotlib Axes, optional
        Where to draw, in the style it has. By default a new figure.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Raises
    ------
    ValueError
        If `labels` does not have one entry per search, or `x` is unknown.
    TypeError
        If a search has no trace.
    NotFittedError
        If an estimator is not fitted yet.
    ImportError
        If matplotlib is not installed (``pip install "causalbase[plot]"``).

    Examples
    --------
    >>> from causalbase import OrderSearch
    >>> from causalbase.datasets import load_asia
    >>> from causalbase.plot import plot_trace
    >>> model = OrderSearch(max_iter=5, time_limit=None, random_state=0)
    >>> ax = plot_trace(model.fit(load_asia().data))
    """
    pyplot()
    from matplotlib.ticker import Formatter, FuncFormatter, MaxNLocator

    if x not in ("time", "iteration"):
        raise ValueError(f"x must be 'time' or 'iteration', got {x!r}")
    traces = _traces(searches)
    if labels is not None:
        labels = list(labels)
        if len(labels) != len(traces):
            raise ValueError(f"labels has {len(labels)} entries for {len(traces)} searches")
    else:
        labels = [name for name, _ in traces]
    family = font()
    own = ax is None
    if ax is None:
        ax = new_axes((6.4, 3.6))
    column = 0 if x == "time" else 1
    end = max((t[-1][column] for _, t in traces if t), default=0.0)
    ends: list[tuple[float, str, str]] = []
    for k, (label, (_, trace)) in enumerate(zip(labels, traces, strict=True)):
        if not trace:
            continue
        xs = [entry[column] for entry in trace] + [end]
        ys = [entry[2] for entry in trace] + [trace[-1][2]]
        color = SERIES[k % len(SERIES)]
        ax.step(
            xs,
            ys,
            where="post",
            color=color,
            linewidth=2.0,
            solid_joinstyle="round",
            solid_capstyle="round",
            label=escaped(label),
            zorder=3,
        )
        ax.scatter(
            xs[:-1], ys[:-1], s=26, color=color, edgecolors="white", linewidths=1.0, zorder=4
        )
        ends.append((ys[-1], escaped(label), color))
    ax.set_xlabel("Time (s)" if x == "time" else "Iteration")
    ax.set_ylabel("Score")
    if own:  # the look of someone else's axes is theirs
        ax.margins(x=0.03, y=0.09)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(6, integer=axis is ax.xaxis and x == "iteration"))
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: Formatter.fix_minus(f"{value:,.10g}"))
        )
    if len(traces) > 1:
        if own and _far_apart(ax, [y for y, _, _ in ends]):
            for y, label, color in ends:  # the name of each line, at its end
                ax.annotate(
                    label,
                    (1, y),
                    xycoords=ax.get_yaxis_transform(),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center_baseline",
                    color=color,
                    fontweight="bold",
                    fontsize=FONT_SIZE * 1.05,
                )
        else:
            ax.legend(
                loc="best",
                facecolor=ax.get_facecolor(),
                edgecolor="none",
                framealpha=0.85,
                labelcolor=INK,
                prop={"size": FONT_SIZE, **family},
                handlelength=1.6,
            )
    if own:
        settle(ax)
    return ax


def _far_apart(ax: Axes, heights: list[float]) -> bool:
    """Return whether names written at these heights would not touch each other."""
    low, high = ax.get_ylim()
    gaps = np.diff(np.sort(heights))
    return bool(len(gaps) == 0 or gaps.min() > 0.07 * (high - low))
