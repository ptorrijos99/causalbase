"""Colours of the figures, and the lazy import of matplotlib."""

from __future__ import annotations

from typing import Any

__all__ = ["GRID", "INK", "MUTED", "NODE_EDGE", "NODE_FILL", "SERIES", "STATUS", "pyplot"]

INK = "#191919"
"""Text."""

MUTED = "#666666"
"""Axis labels and ticks."""

GRID = "#e7e7e7"

NODE_FILL = "#eef4fc"
NODE_EDGE = "#257de0"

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
    "plain": {"color": "#4a4a4a", "style": "-", "width": 1.3},
    "correct": {"color": "#257de0", "style": "-", "width": 1.5},
    "misoriented": {"color": "#f2a600", "style": "-", "width": 1.9},
    "extra": {"color": "#dc3c3d", "style": "-", "width": 1.9},
    "missing": {"color": "#9c9c9c", "style": (0, (3, 2.5)), "width": 1.3},
}
"""How each kind of edge is drawn: blue, yellow and red differ in lightness too, and
missing edges are dashed, so no kind rests on hue alone."""


def pyplot() -> Any:
    """Return ``matplotlib.pyplot``, or say how to install it."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            'causalbase.plot needs matplotlib: pip install "causalbase[plot]"'
        ) from error
    return plt
