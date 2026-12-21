"""
Orient every edge with non-Gaussian noise
=========================================

A linear model with Gaussian noise is identified only up to its equivalence
class, so a score such as the Gaussian BIC leaves some edges undirected. When
the noise is not Gaussian, the higher-order cumulants of the data tell cause
from effect, and :class:`~causalbase.lingam.RCD` learns the whole DAG: the
causal order of the variables, and the coefficient of each edge.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from causalbase import GES, RCD
from causalbase.graph import DAG
from causalbase.plot import plot_graph

edges = [(0, 1, 0.9), (1, 2, -0.8), (0, 3, 0.7), (3, 4, 0.8), (2, 5, 0.6), (4, 5, -0.7)]
truth = DAG.from_edges(6, [(u, v) for u, v, _ in edges])

rng = np.random.default_rng(0)
noise = rng.laplace(size=(5000, 6))
values = np.zeros_like(noise)
for v in range(6):
    values[:, v] = noise[:, v] + sum(w * values[:, u] for u, c, w in edges if c == v)
frame = pd.DataFrame(values, columns=[f"X{i + 1}" for i in range(6)])

# %%
# GES with the Gaussian BIC finds the right adjacencies, but the model has no
# v-structure until ``X6``, so the edges above it stay undirected. RCD orients
# them all.

ges = GES(criterion="gaussian_bic").fit(frame)
rcd = RCD().fit(frame)

fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), layout="constrained")
plot_graph(ges, truth=truth, ax=axes[0], title="GES, Gaussian BIC")
plot_graph(rcd, truth=truth, ax=axes[1], title="RCD")

# %%
# The causal order and the coefficients, close to those of the model.

print(rcd.causal_order_)
pd.DataFrame(rcd.coef_, index=frame.columns, columns=frame.columns).round(2)
