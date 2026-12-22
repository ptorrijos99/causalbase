"""
Learn from continuous data
==========================

With ``criterion="gaussian_bic"`` or ``criterion="bge"``, every estimator
scores a linear Gaussian model of each node given its parents; here
:class:`~causalbase.search.GES` does. The data below come from a known linear
model, so the answer can be checked.
"""

import numpy as np
import pandas as pd

from causalbase import GES, XGES
from causalbase.graph import DAG
from causalbase.plot import plot_graph, plot_graphs

rng = np.random.default_rng(0)
n = 5000
smoking = rng.normal(size=n)
pollution = rng.normal(size=n)
cancer = 0.8 * smoking + 0.6 * pollution + rng.normal(scale=0.5, size=n)
cough = 0.7 * cancer + rng.normal(scale=0.5, size=n)
xray = 0.9 * cancer + rng.normal(scale=0.5, size=n)
frame = pd.DataFrame(
    {
        "smoking": smoking,
        "pollution": pollution,
        "cancer": cancer,
        "cough": cough,
        "xray": xray,
    }
)
truth = DAG.from_edges(5, [(0, 2), (1, 2), (2, 3), (2, 4)])

# %%
# ``smoking -> cancer <- pollution`` is a v-structure, so both of its edges
# are compelled, and so are the edges out of ``cancer``, which the
# v-structure orients: GES recovers every direction of the true model.

model = GES(criterion="gaussian_bic").fit(frame)
plot_graph(model, truth=truth, title="GES with the Gaussian BIC")

# %%
# BGe, the Bayesian score of the same model, learns the same class here, and so
# does XGES; they part ways on denser graphs and smaller samples.

for name, other in {
    "GES, BGe": GES(criterion="bge"),
    "XGES, Gaussian BIC": XGES(criterion="gaussian_bic"),
}.items():
    same = other.fit(frame).adjacency_.equals(model.adjacency_)
    print(f"{name}: {'the same class' if same else 'another class'}")

# %%
# Relations that are not lines
# ----------------------------
#
# Both scores see only straight lines. If a risk is lowest at a middle dose and
# rises at both ends, dose and risk have no correlation, and the edge is lost.
# ``criterion="mixed_bic"``, which also takes amounts alone, finds it.

dose = rng.normal(size=n)
curved = pd.DataFrame(
    {
        "dose": dose,
        "risk": dose**2 + rng.normal(size=n),
        "age": rng.normal(size=n),
    }
)
curved["risk"] += curved["age"]
plot_graphs(
    [
        GES(criterion="gaussian_bic").fit(curved),
        GES(criterion="mixed_bic").fit(curved),
    ],
    truth=DAG.from_edges(3, [(0, 1), (2, 1)]),
    labels=["Gaussian BIC", "Mixed BIC"],
)

# %%
# Held-out rows
# -------------
#
# %%
# ``score(X)`` is the mean log likelihood per row of held-out data under the
# learned structure, with the linear Gaussian model fitted on the training
# rows, which is what a parameter search maximises.

train, test = frame.iloc[:4000], frame.iloc[4000:]
GES(criterion="gaussian_bic").fit(train).score(test)
