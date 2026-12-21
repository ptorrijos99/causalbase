"""
Learn from independence tests, and from changes between domains
===============================================================

:class:`~causalbase.constraint.PC` needs no score: it removes the edge between
two variables when a conditional independence test finds them independent
given some of their neighbours, and orients what the separations imply. When
the data come from several domains (regions, hospitals, periods) whose causal
mechanisms differ, :class:`~causalbase.constraint.CDNOD` adds the domain index
to the variables: the changes then orient edges that PC leaves undirected, and
the index explains dependences that pooling the domains would turn into
spurious edges.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from causalbase import CDNOD, PC
from causalbase.datasets import load_alarm
from causalbase.graph import DAG, PDAG
from causalbase.plot import plot_graph

# %%
# PC on discrete data
# -------------------
#
# The chi-square test suits categorical data. Each level of the search tests
# the pairs still adjacent given sets of one more neighbour, and ``n_jobs``
# spreads the pairs of a level over threads with the same result.

bundle = load_alarm()
pc = PC(test="chisq", alpha=0.05, n_jobs=-1).fit(bundle.data)
plot_graph(pc, truth=bundle.truth, title="PC, chi-square")
print(f"{pc.n_tests_} tests")

# %%
# For each pair it found independent, PC keeps the set that separated them.

dict(list(pc.sepsets_.items())[:5])

# %%
# Data from several regions
# -------------------------
#
# Rain makes traffic heavier, and traffic causes delays both directly and
# through accidents. The amount of rain and the accident rate differ between
# three regions; how traffic and delays respond to their causes does not.

names = ["Rain", "Traffic", "Accidents", "Delay"]
edges = [(0, 1, 0.8), (1, 3, 0.6), (1, 2, 0.8), (2, 3, 0.7)]
truth = DAG.from_edges(4, [(u, v) for u, v, _ in edges])

rng = np.random.default_rng(0)
region = np.repeat([0, 1, 2], 1000)
shift = {0: 1.2, 2: 1.0}  # Rain and Accidents change with the region
values = np.zeros((len(region), 4))
for v in truth.topological_order():
    values[:, v] = rng.normal(size=len(region)) + shift.get(v, 0.0) * region
    values[:, v] += sum(w * values[:, u] for u, c, w in edges if c == v)
frame = pd.DataFrame(values, columns=names)

# %%
# The true network has no v-structure, so from one region PC could orient no
# edge. Pooling the regions does not help: Rain and Accidents both change with
# the region, which makes them dependent given everything else, and PC joins
# them with an edge the network does not have. CD-NOD, given the region of
# each row, keeps that dependence where it belongs, on the region, and the
# changes orient every edge.

pooled = PC().fit(frame)
cdnod = CDNOD().fit(frame, region)
print("Mechanisms that change:", cdnod.changing_)

augmented = PDAG(5)
for u, v in [*truth.edges(), (4, 0), (4, 2)]:
    augmented.add_directed(u, v)
directed = PDAG(4)
for u, v in truth.edges():
    directed.add_directed(u, v)

# The same place for each variable in every panel, the region above Rain.
pos = np.array([[0.0, 3.0], [0.0, 2.0], [-1.4, 1.0], [0.0, 0.0]])
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
plot_graph(pooled, truth=truth, pos=pos, ax=axes[0], title="PC, regions pooled")
plot_graph(cdnod, truth=directed, pos=pos, ax=axes[1], title="CD-NOD")
plot_graph(
    cdnod.augmented_cpdag_,
    names=[*names, "Region"],
    truth=augmented,
    pos=np.vstack([pos, [-1.4, 3.0]]),
    ax=axes[2],
    title="CD-NOD, with the region",
)

# %%
# The colours compare each panel with the true class. Pooled, PC's best is the
# class of a network without v-structures, all of it undirected; CD-NOD's
# class is a single DAG, since nothing causes the region and every edge at it
# points out.
