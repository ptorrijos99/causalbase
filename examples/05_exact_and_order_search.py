"""
The best network, exactly and by search over orders
===================================================

:class:`~causalbase.exact.ExactSearch` returns the network of highest score
by dynamic programming over subsets of variables, which takes time and memory
exponential in their number; :class:`~causalbase.order.OrderSearch` searches
over variable orders and has no guarantee, but scales to hundreds of
variables. On child (20 variables) with 500 rows, small enough for the exact
search, the three can be put side by side.
"""

import time

from causalbase import GES, ExactSearch, OrderSearch
from causalbase.datasets import load_child
from causalbase.graph import dag_to_cpdag
from causalbase.metrics import shd
from causalbase.plot import plot_graph

bundle = load_child()
frame = bundle.data.to_pandas().iloc[:500]
truth = dag_to_cpdag(bundle.truth)

results = {}
for name, model in {
    "GES": GES(),
    "OrderSearch": OrderSearch(time_limit=None, max_iter=20, random_state=0),
    "ExactSearch": ExactSearch(),
}.items():
    start = time.perf_counter()
    model.fit(frame)
    seconds = time.perf_counter() - start
    results[name] = model
    errors = shd(truth, model.cpdag_)
    print(f"{name:12s} BDeu {model.score_:9.1f}   SHD {errors:2d}   {seconds:5.1f} s")

# %%
# The search over orders reaches the score of the optimum in a fraction of the
# exact search's time. With few rows, a higher score also means a structure
# closer to the truth: GES stops earlier, with many more errors.

plot_graph(results["GES"], truth=bundle.truth, title="GES")

# %%

plot_graph(results["ExactSearch"], truth=bundle.truth, title="The highest-scoring network")

# sphinx_gallery_thumbnail_number = 2
