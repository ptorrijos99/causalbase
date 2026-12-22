"""
See which edges the data support
================================

A search returns one graph, and a slightly different sample could have given
another. :class:`~causalbase.resampling.Bootstrap` learns from many resamples of
the rows and counts how often each edge comes back, and in which direction.
"""

import matplotlib.pyplot as plt

from causalbase import GES, Bootstrap
from causalbase.datasets import load_asia
from causalbase.plot import plot_graph

bundle = load_asia()
model = Bootstrap(GES(), n_resamples=100, random_state=0).fit(bundle.data)

# %%
# Each row of ``edges_`` is an edge that at least one graph has. ``frequency``
# is the fraction of the graphs with it, and ``forward`` and ``backward`` the
# fractions with an arrow one way and the other. What is left has the edge
# without a direction, which the data then cannot settle.

model.edges_

# %%
# The seven edges that come back in nearly every graph are in the true network
# (in blue), and those that come and go are not (in red). The dashed line is the
# threshold of ``graph_``.

known = {frozenset(edge) for edge in bundle.truth.edges()}
names = list(model.feature_names_in_)
edges = model.edges_.head(12).iloc[::-1]
found = [
    frozenset((names.index(a), names.index(b))) in known
    for a, b in zip(edges["from"], edges["to"], strict=True)
]
fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
ax.barh(
    [f"{a} -- {b}" for a, b in zip(edges["from"], edges["to"], strict=True)],
    edges["frequency"],
    color=["#7592bd" if right else "#d92f3c" for right in found],
)
ax.axvline(model.threshold, color="0.3", linestyle="--", linewidth=1)
ax.set_xlabel("Fraction of the graphs")
ax.set_facecolor("#eef1f6")
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
ax.grid(axis="x", color="white", linewidth=1.1)
ax.set_axisbelow(True)

# %%
# ``graph`` gives the edges above another threshold without learning again.

plot_graph(model.graph(0.9), truth=bundle.truth, names=names, title="In 90 % of the graphs")
