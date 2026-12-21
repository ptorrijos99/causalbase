"""Draw how the best score of one or more searches improved."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from causalbase.plot._style import GRID, INK, MUTED, SERIES, pyplot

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
        Where to draw. By default a new figure.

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
    plt = pyplot()
    if x not in ("time", "iteration"):
        raise ValueError(f"x must be 'time' or 'iteration', got {x!r}")
    traces = _traces(searches)
    if labels is not None:
        labels = list(labels)
        if len(labels) != len(traces):
            raise ValueError(f"labels has {len(labels)} entries for {len(traces)} searches")
    else:
        labels = [name for name, _ in traces]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    column = 0 if x == "time" else 1
    end = max((t[-1][column] for _, t in traces if t), default=0.0)
    for k, (label, (_, trace)) in enumerate(zip(labels, traces, strict=True)):
        if not trace:
            continue
        xs = [entry[column] for entry in trace] + [end]
        ys = [entry[2] for entry in trace] + [trace[-1][2]]
        color = SERIES[k % len(SERIES)]
        ax.step(xs, ys, where="post", color=color, linewidth=2.0, label=label, zorder=3)
        ax.scatter(
            xs[:-1], ys[:-1], s=22, color=color, edgecolors="white", linewidths=1.0, zorder=4
        )
    ax.set_xlabel("Time (s)" if x == "time" else "Iteration", color=MUTED)
    ax.set_ylabel("Score", color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(True, axis="both", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    if len(traces) > 1:
        ax.legend(frameon=False, labelcolor=INK)
    return ax
