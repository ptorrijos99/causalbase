"""
Learn from experiments
======================

Observations alone leave the direction of many edges open. An experiment that
sets one of the variables settles some of them: what changes afterwards is an
effect of it, and what does not is not. Every estimator with a score learns from
observations and experiments together, given which variables each row set.
"""

import numpy as np
import pandas as pd

from causalbase import GIES, XGES
from causalbase.graph import DAG, dag_to_cpdag
from causalbase.metrics import shd
from causalbase.plot import plot_graph, plot_graphs

# %%
# The data
# --------
#
# A simulated signalling pathway of a cell, with seven proteins. 400 cells are
# observed as they are, and in two experiments of 400 cells each a drug holds
# one protein down: Mek in the first and Akt in the second.

names = ["Ras", "Raf", "Mek", "Erk", "Pi3k", "Akt", "S6"]
edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (3, 5), (5, 6)]
truth = DAG.from_edges(7, edges)


def measure(rng, n, drug=None):
    """Measure n cells, with a drug against one protein or none."""
    cells = pd.DataFrame(rng.normal(size=(n, 7)), columns=names)
    for v, name in enumerate(names):
        if name == drug:
            cells[name] -= 3
        else:
            for u in truth.parents(v):
                cells[name] += 0.8 * cells[names[u]]
    return cells


rng = np.random.default_rng(0)
observed = measure(rng, 400)
cells = pd.concat(
    [observed, measure(rng, 400, "Mek"), measure(rng, 400, "Akt")],
    ignore_index=True,
)

# %%
# ``interventions`` has one entry per row: the variable it set, a list if there
# were several, or None.

drugs = [None] * 400 + ["Mek"] * 400 + ["Akt"] * 400

# %%
# What the experiments add
# ------------------------
#
# From the observations, every edge comes out but only those around Akt have a
# direction. With the experiments, those of Mek have one too: Raf acts on it,
# and it acts on Erk. Both graphs are all that their data can tell.

alone = GIES("gaussian_bic").fit(observed)
both = GIES("gaussian_bic").fit(cells, interventions=drugs)
plot_graphs(
    [alone, both],
    truth=truth,
    labels=["Observations", "With the experiments"],
)

# %%
# :class:`~causalbase.GIES` is the search made for this kind of data (Hauser and
# Bühlmann, 2012). The others take it the same way, and here find the same.

other = XGES("gaussian_bic").fit(cells, interventions=drugs)
print(other.cpdag_ == both.cpdag_)

# %%
# Say which rows are experiments
# ------------------------------
#
# Without ``interventions``, the rows of the experiments count as observations.
# The drugs then look like part of how the cell works: there is an edge between
# the two proteins they hold down, and those of Mek lose their direction.

untold = GIES("gaussian_bic").fit(cells)
plot_graphs([both, untold], truth=truth, labels=["Told", "Not told"])

# %%
# Choose the next experiment
# --------------------------
#
# Two edges are still open. ``dag_to_cpdag`` takes the variables that each
# experiment sets, an empty list for the observations, and returns what they
# leave open, so it tells what one more would settle. The learned network
# stands for the true one, which in practice is not known.

done = [[], ["Mek"], ["Akt"]]
for name in names:
    targets = [[names.index(v) for v in t] for t in [*done, [name]]]
    left = dag_to_cpdag(both.dag_, targets).undirected_edges()
    print(f"{name:5s} leaves {len(left)} open")

# %%
# A drug against Ras, or against Pi3k, would settle everything.

more = pd.concat([cells, measure(rng, 400, "Ras")], ignore_index=True)
final = GIES("gaussian_bic").fit(more, interventions=drugs + ["Ras"] * 400)
plot_graph(final, truth=truth, title="With a third experiment")
print("Edges that differ from the true network:", shd(truth, final.cpdag_))

# sphinx_gallery_thumbnail_number = 1
