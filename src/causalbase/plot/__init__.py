"""Figures: learned networks against the truth, and how searches improve.

* :func:`plot_graph` draws a DAG or an equivalence class in layers, and,
  given the true graph, colours each edge as correct, in the wrong direction,
  extra or missing.
* :func:`plot_trace` draws the best score of one or more searches against
  time or iterations.
* :func:`layered_layout` gives the positions :func:`plot_graph` uses, to draw
  several graphs over the same nodes in the same places.

They need matplotlib, which ``pip install "causalbase[plot]"`` installs.
"""

from causalbase.plot._graph import plot_graph
from causalbase.plot._layout import layered_layout
from causalbase.plot._trace import plot_trace

__all__ = ["layered_layout", "plot_graph", "plot_trace"]
