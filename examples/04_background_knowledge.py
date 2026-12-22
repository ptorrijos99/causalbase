"""
Add background knowledge
========================

Some of a graph is often known before seeing the data: age is not caused by
an illness, a symptom comes after its disease, two variables have nothing to
do with each other. A :class:`~causalbase.Knowledge` holds it, and every
estimator takes one.
"""

import matplotlib.pyplot as plt

from causalbase import GES, Knowledge, OrderSearch
from causalbase.datasets import load_asia
from causalbase.plot import plot_graph

bundle = load_asia()
frame = bundle.data.to_pandas()

# %%
# The order in time
# -----------------
#
# In asia, a trip and smoking come before the diseases, and these before the
# X-ray and the shortness of breath. ``tiers`` says so: no arc goes from a
# group to an earlier one. The data alone leave the direction of some edges
# open, and the order in time settles them.

tiers = [["asia", "smoke"], ["tub", "lung", "bronc", "either"], ["xray", "dysp"]]

free = GES().fit(frame)
timed = GES(knowledge=Knowledge(tiers=tiers)).fit(frame)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
plot_graph(free, truth=bundle.truth, ax=axes[0], title="No knowledge")
plot_graph(timed, truth=bundle.truth, ax=axes[1], title="Order in time")

# %%
# Arcs
# ----
#
# 5000 rows are too few to show that the trip matters. ``required_arcs`` puts
# that arc in the graph, with its direction, and ``forbidden_arcs`` keeps one
# out. ``required`` and ``forbidden`` do the same with pairs whose direction
# is not known.

knowledge = Knowledge(
    tiers=tiers,
    required_arcs=[("asia", "tub")],
    forbidden_arcs=[("bronc", "lung")],
)
helped = GES(knowledge=knowledge).fit(frame)
plot_graph(helped, truth=bundle.truth, title="Order in time and arcs")

# %%
# The same object serves any other estimator.

print(OrderSearch(knowledge=knowledge, random_state=0).fit(frame).adjacency_)

# %%
# What is wrong costs score
# -------------------------
#
# The search obeys what it is told, true or not. Forbidding ``lung -- either``,
# which the true network has, leaves a network with a lower score than the free
# one: a sign that the data disagree with the knowledge.

wrong = GES(knowledge=Knowledge(forbidden=[("lung", "either")])).fit(frame)
print(f"Free {free.score_:.1f}, with the forbidden pair {wrong.score_:.1f}")
