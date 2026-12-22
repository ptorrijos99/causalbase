"""
The best network, exactly and by search over orders
===================================================

:class:`~causalbase.exact.ExactSearch` returns the network of highest score
by dynamic programming over subsets of variables, which takes time and memory
exponential in their number; :class:`~causalbase.order.OrderSearch` searches
over variable orders and has no guarantee, but scales to hundreds of
variables. On a small network with few rows the three can be put side by side.
"""

import time

from causalbase import GES, ExactSearch, OrderSearch
from causalbase.datasets import load_child
from causalbase.graph import DAG, dag_to_cpdag
from causalbase.metrics import shd
from causalbase.plot import plot_graphs

bundle = load_child()
frame = bundle.data.to_pandas().iloc[:500]

# Each variable less halves the time of the exact search. The four reports
# cause nothing, so without them the true network is what is left of it.
reports = [name for name in frame.columns if name.endswith("eport")]
kept = [i for i, name in enumerate(frame.columns) if name not in reports]
frame = frame.drop(columns=reports)
arcs = [
    (kept.index(u), kept.index(v))
    for u, v in bundle.truth.edges()
    if v in kept
]
network = DAG.from_edges(len(kept), arcs)
truth = dag_to_cpdag(network)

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
    print(
        f"{name:12s} BDeu {model.score_:9.1f}   SHD {errors:2d}   {seconds:5.1f} s"
    )

# %%
# The search over orders reaches the score of the optimum in a fraction of the
# exact search's time. Its network is also closer to the truth: GES
# stops at a lower score, with almost twice as many errors.

plot_graphs(
    [results["GES"], results["ExactSearch"]],
    truth=network,
    labels=["GES", "The highest-scoring network"],
)
