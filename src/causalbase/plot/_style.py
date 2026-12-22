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
    "escaped",
    "font",
    "label_widths",
    "pyplot",
]

FONT_SIZE = 9.0

INK = "#1c2430"
"""Text."""

MUTED = "#5d6675"
"""Axis labels and ticks."""

PANEL = "#eef1f6"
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
