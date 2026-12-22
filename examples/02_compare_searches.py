"""
Compare the searches on one network
===================================

Every estimator on BDeu reports ``score_``, the score of the network it
learned under the same prior, so the searches can be compared directly, and
against the network the data were sampled from. The network is insurance (27
variables), and the data 5000 rows sampled from it.
"""

from causalbase import FLOP, GES, XGES, HillClimbing, OrderSearch
from causalbase.datasets import load_insurance
from causalbase.graph import dag_to_cpdag
from causalbase.metrics import shd
from causalbase.plot import plot_graph, plot_trace

bundle = load_insurance()
truth = dag_to_cpdag(bundle.truth)

# %%
# The order searches run for ``max_iter`` kicks here, so that the example
# gives the same result every time; in practice ``time_limit`` is the usual
# budget. The SHD is computed between CPDAGs, which does not depend on the
# member of the equivalence class a search returns.

estimators = {
    "GES": GES(),
    "XGES": XGES(),
    "Hill climbing": HillClimbing(),
    "OrderSearch": OrderSearch(time_limit=None, max_iter=10, random_state=0),
    "FLOP": FLOP(time_limit=None, max_iter=10, random_state=0),
}
for name, model in estimators.items():
    model.fit(bundle.data)
    print(
        f"{name:14s} BDeu {model.score_:10.1f}   SHD {shd(truth, model.cpdag_):3d}"
    )

# %%
# The same comparison, drawn for the worst and the best of them. Given the true
# network, :func:`~causalbase.plot.plot_graph` puts the nodes where the true
# network has them, so the two drawings line up and the errors stand out:
# orange edges in the wrong direction, red ones that should not be there, and
# grey dashes for those the search missed.

hill = estimators["Hill climbing"]
plot_graph(
    hill,
    truth=bundle.truth,
    title=f"Hill climbing: SHD {shd(truth, hill.cpdag_)}",
)

# %%

order = estimators["OrderSearch"]
plot_graph(
    order,
    truth=bundle.truth,
    title=f"OrderSearch: SHD {shd(truth, order.cpdag_)}",
)

# %%
# Hill climbing adds one arc at a time over DAGs and stops at the first
# network that no single change improves; the searches over orders escape such
# networks by moving whole variables, and land much closer to the truth.
#
# ``trace_`` records, for the searches that iterate, when the best score
# improved: ``(seconds, iteration, score)``, which
# :func:`~causalbase.plot.plot_trace` draws.

plot_trace(
    [estimators["OrderSearch"], estimators["FLOP"]],
    labels=["OrderSearch", "FLOP"],
    x="iteration",
)

# sphinx_gallery_thumbnail_number = 2
