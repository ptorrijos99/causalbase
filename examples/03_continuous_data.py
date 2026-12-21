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
from causalbase.plot import plot_graph

rng = np.random.default_rng(0)
n = 5000
smoking = rng.normal(size=n)
pollution = rng.normal(size=n)
cancer = 0.8 * smoking + 0.6 * pollution + rng.normal(scale=0.5, size=n)
cough = 0.7 * cancer + rng.normal(scale=0.5, size=n)
xray = 0.9 * cancer + rng.normal(scale=0.5, size=n)
frame = pd.DataFrame(
    {"smoking": smoking, "pollution": pollution, "cancer": cancer, "cough": cough, "xray": xray}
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

same = [
    GES(criterion="bge").fit(frame).adjacency_.equals(model.adjacency_),
    XGES(criterion="gaussian_bic").fit(frame).adjacency_.equals(model.adjacency_),
]
same

# %%
# ``score(X)`` is the mean log likelihood per row of held-out data under the
# learned structure, with the linear Gaussian model fitted on the training
# rows, which is what a parameter search maximises.

train, test = frame.iloc[:4000], frame.iloc[4000:]
GES(criterion="gaussian_bic").fit(train).score(test)
