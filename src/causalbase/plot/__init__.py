"""Figures: learned networks, how sure their edges are, effects, and searches.

* :func:`plot_graph` draws a DAG, an equivalence class or a PAG in layers, and,
  given the true graph, colours each edge as correct, in the wrong direction,
  extra or missing. :func:`plot_graphs` draws several side by side.
* :func:`plot_edges` draws how often each edge of a
  :class:`~causalbase.resampling.Bootstrap` comes back.
* :func:`plot_effects` draws causal effects with their confidence intervals.
* :func:`plot_trace` draws the best score of one or more searches against
  time or iterations.
* :func:`layered_layout` gives the positions :func:`plot_graph` uses, and
  :func:`set_style` gives your own figures the look of these.

They need matplotlib, which ``pip install "causalbase[plot]"`` installs.
"""

from causalbase.plot._charts import plot_edges, plot_effects
from causalbase.plot._graph import plot_graph, plot_graphs
from causalbase.plot._layout import layered_layout
from causalbase.plot._style import set_style
from causalbase.plot._trace import plot_trace

__all__ = [
    "layered_layout",
    "plot_edges",
    "plot_effects",
    "plot_graph",
    "plot_graphs",
    "plot_trace",
    "set_style",
]
