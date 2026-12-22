"""
See which edges the data support
================================

A search returns one graph, and a slightly different sample could have given
another. :class:`~causalbase.resampling.Bootstrap` learns from many resamples of
the rows and counts how often each edge comes back, and in which direction.
"""

from causalbase import GES, Bootstrap
from causalbase.datasets import load_asia
from causalbase.plot import plot_edges, plot_graph

bundle = load_asia()
model = Bootstrap(GES(), n_resamples=100, random_state=0).fit(bundle.data)

# %%
# Each row of ``edges_`` is an edge that at least one graph has. ``frequency``
# is the fraction of the graphs with it, and ``forward`` and ``backward`` the
# fractions with an arrow one way and the other. What is left has the edge
# without a direction, which the data then cannot settle.

model.edges_

# %%
# :func:`~causalbase.plot.plot_edges` draws the table. Seven edges come back in
# nearly every graph, and they are the ones of the true network. The colours
# split each bar by direction: ``smoke`` is always next to ``bronc``, but the
# data do not tell which causes which.

plot_edges(model, top=12)

# %%
# ``graph`` gives the edges above another threshold without learning again.

names = list(model.feature_names_in_)
plot_graph(
    model.graph(0.9),
    truth=bundle.truth,
    names=names,
    title="In 90 % of the graphs",
)

# sphinx_gallery_thumbnail_number = 1
