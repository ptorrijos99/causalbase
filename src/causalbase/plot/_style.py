"""Colours and type of the figures, and the lazy import of matplotlib."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "FONT_SIZE",
    "INK",
    "MUTED",
    "NODE_EDGE",
    "NODE_FILL",
    "PANEL",
    "SERIES",
    "STATUS",
    "arrow",
    "escaped",
    "font",
    "label_widths",
    "new_axes",
    "pyplot",
    "set_style",
    "settle",
]

FONT_SIZE = 9.0

INK = "#1c2430"
"""Text."""

MUTED = "#5d6675"
"""Axis labels and ticks."""

PANEL = "#f1f4f9"
"""Behind the lines of a plot, with a white grid."""

NODE_FILL = "#e8edf5"
NODE_EDGE = "#c3cddc"

SERIES = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
"""One colour per search, always in this order; neighbours differ for colour-blind readers."""

STATUS: dict[str, dict[str, Any]] = {
    "plain": {"color": "#55627a", "style": "-", "width": 1.3},
    "correct": {"color": "#7592bd", "style": "-", "width": 1.3},
    "misoriented": {"color": "#ec9400", "style": "-", "width": 1.9},
    "extra": {"color": "#d92f3c", "style": "-", "width": 1.9},
    "missing": {"color": "#5d6675", "style": (0, (2.6, 2.2)), "width": 1.4},
}
"""How each kind of edge is drawn. What is right recedes and the errors stand out; they
differ in lightness as well as hue, and missing edges are dashed."""

_PREFERRED = ("Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans")


def pyplot() -> Any:
    """Return ``matplotlib.pyplot``, or say how to install it."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            'causalbase.plot needs matplotlib: pip install "causalbase[plot]"'
        ) from error
    return plt


def font() -> dict[str, Any]:
    """Return the font of the texts: the one the user has set, or a better default."""
    import matplotlib as mpl
    from matplotlib.font_manager import fontManager

    rc, default = mpl.rcParams, mpl.rcParamsDefault
    own = any(rc[key] != default[key] for key in ("font.family", "font.sans-serif"))
    if own or rc["text.usetex"]:
        return {}
    installed = {entry.name for entry in fontManager.ttflist}
    name = next((name for name in _PREFERRED if name in installed), None)
    return {} if name is None else {"family": name}


def escaped(text: str) -> str:
    """Return `text` so that matplotlib, or LaTeX if it sets the text, prints it as it is."""
    import matplotlib as mpl

    special = "_&%#$" if mpl.rcParams["text.usetex"] else "$"
    return "".join(chr(92) + c if c in special else c for c in text)


def label_widths(labels: Sequence[str]) -> np.ndarray:
    """Return the width of the box of each label, in inches at full size."""
    try:
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
    except ImportError:
        text = [0.078 * len(label) for label in labels]
    else:
        prop = FontProperties(**font())
        text = [
            TextPath((0, 0), escaped(label), size=FONT_SIZE, prop=prop).get_extents().x1 / 72
            if label.strip()
            else 0.0
            for label in labels
        ]
    return np.array([max(0.46, width + 0.24) for width in text])


def _rc() -> dict[str, Any]:
    """Return the settings of matplotlib that give a chart the look of the package."""
    from cycler import cycler

    family = font()
    fonts: dict[str, Any] = {}
    if family:
        fonts = {"font.family": "sans-serif"}
        fonts["font.sans-serif"] = [family["family"], "DejaVu Sans"]
    return {
        **fonts,
        "font.size": FONT_SIZE,
        "text.color": INK,
        "axes.facecolor": PANEL,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "axes.labelsize": FONT_SIZE * 1.05,
        "axes.labelpad": 7.0,
        "axes.titlesize": FONT_SIZE * 1.3,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 10.0,
        "axes.prop_cycle": cycler(color=SERIES),
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "white",
        "grid.linewidth": 1.2,
        **{f"axes.spines.{side}": False for side in ("left", "right", "top", "bottom")},
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "xtick.major.size": 0.0,
        "ytick.major.size": 0.0,
        "xtick.minor.size": 0.0,
        "ytick.minor.size": 0.0,
        "xtick.major.pad": 6.0,
        "ytick.major.pad": 6.0,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": FONT_SIZE,
        "legend.labelcolor": INK,
        "figure.constrained_layout.use": True,
    }


def set_style() -> None:
    """Give every matplotlib figure from here on the look of the ones of this module.

    It sets matplotlib's defaults for the session, as ``seaborn.set_theme``
    does, so that the figures you draw yourself match those of
    :mod:`causalbase.plot`. ``matplotlib.rcdefaults()`` undoes it. The functions
    of this module do not need it.

    Raises
    ------
    ImportError
        If matplotlib is not installed (``pip install "causalbase[plot]"``).

    Examples
    --------
    >>> from causalbase.plot import set_style
    >>> set_style()
    """
    pyplot().rcParams.update(_rc())


def new_axes(size: tuple[float, float], grid: str = "both") -> Any:
    """Return the axes of a new figure in the style of the package."""
    plt = pyplot()
    with plt.rc_context(_rc()):
        _, ax = plt.subplots(figsize=size)
        ax.grid(False)
        ax.grid(True, axis=grid)
        # The ticks still to come copy these ones, made with the font of the style.
        ax.xaxis.get_major_ticks(1)
        ax.yaxis.get_major_ticks(1)
    return ax


def settle(ax: Any) -> None:
    """Give the font of the style to the texts of `ax` that were made without it."""
    family = font()
    legend = ax.get_legend()
    texts = [ax.xaxis.label, ax.yaxis.label, *ax.texts]
    texts += [*ax.get_xticklabels(), *ax.get_yticklabels()]
    for text in texts:
        text.set(**family)
    if legend is not None:
        legend.set_frame_on(False)
        for text in legend.get_texts():
            text.set(fontsize=FONT_SIZE, color=INK, **family)


def arrow(directed: bool) -> str:
    """Return what goes between two names: an arrow, or a dash for an edge without direction."""
    import matplotlib as mpl

    if mpl.rcParams["text.usetex"]:
        return "$" + chr(92) + ("rightarrow$" if directed else "relbar$")
    return chr(0x2192) if directed else chr(0x2013)
