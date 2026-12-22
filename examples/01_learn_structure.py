"""
Learn a structure and draw it
=============================

:class:`~causalbase.search.GES` learns the Markov equivalence class of a causal
structure from discrete observations. It takes a DataFrame, an array or a
:class:`~causalbase.data.DiscreteDataset`, and every distinct value of a column
is one level. The data here are 5000 rows sampled from asia, a small network of
lung disease (``dysp`` is shortness of breath, ``tub`` tuberculosis, ``bronc``
bronchitis, and ``either`` whether there is tuberculosis or lung cancer), so the
answer can be checked against the network they came from.
"""

from causalbase import GES
from causalbase.datasets import load_asia
from causalbase.plot import plot_graph

bundle = load_asia()
frame = bundle.data.to_pandas()
frame.head()

# %%
# Fitting follows scikit-learn: hyperparameters go to the constructor, and
# the results end in an underscore. :func:`~causalbase.plot.plot_graph` draws
# what was learned, every arrow pointing down. An edge without an arrowhead is
# one the data cannot orient: every DAG of the class has it, but they do not
# agree on its direction.

model = GES().fit(frame)
plot_graph(model, title="Learned by GES")

# %%
# Given the true network, the same drawing colours each edge: blue if the
# learned class has it as the true class does, orange if it is in the wrong
# direction, red if it should not be there, and dashed grey if it is missing.
# The nodes keep the places of the true network.

plot_graph(model, truth=bundle.truth, title="Against the true network")

# %%
# The numbers behind the colours. The structural Hamming distance counts the
# node pairs on which the two classes differ, which is the number of edges that
# are not blue.

from causalbase.graph import dag_to_cpdag
from causalbase.metrics import compare_edges, shd

truth = dag_to_cpdag(bundle.truth)
edges = compare_edges(truth, model.cpdag_)
names = model.feature_names_in_
print(f"SHD {shd(truth, model.cpdag_)}")
for u, v in edges.missing:
    print(f"Missing: the edge between {names[u]} and {names[v]}")

# %%
# GES finds no edge between ``asia`` and ``tub``: a visit to Asia is rare in
# the data, and 5000 rows are not enough to show its effect on tuberculosis.
#
# ``adjacency_`` is the same graph with the variable names, and
# :meth:`~causalbase.graph.PDAG.to_dot` writes it for Graphviz.

model.adjacency_

# sphinx_gallery_thumbnail_number = 2
