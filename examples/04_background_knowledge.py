"""
Add background knowledge
========================

:class:`~causalbase.search.GES` and :class:`~causalbase.search.XGES` take
pairs of variables that must be adjacent (``required``) or must not be
(``forbidden``), by name or by column index. Knowledge fixes adjacency, not
direction: a search over equivalence classes still orients edges from the
data.
"""

import matplotlib.pyplot as plt

from causalbase import GES
from causalbase.datasets import load_asia
from causalbase.plot import plot_graph

bundle = load_asia()
frame = bundle.data.to_pandas()

# %%
# In asia, ``either`` is tuberculosis or lung cancer, and GES joins it to both
# of its causes and to its two effects. Forbidding ``lung -- either`` keeps the
# two apart whatever the data say, and the search explains their dependence
# through other edges, which the true network does not have (in red) or has in
# the other direction (in yellow).

free = GES().fit(frame)
constrained = GES(forbidden=[("lung", "either")]).fit(frame)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
plot_graph(free, truth=bundle.truth, ax=axes[0], title="No knowledge")
plot_graph(constrained, truth=bundle.truth, ax=axes[1], title="Forbidden: lung -- either")

# %%
# Requiring an edge works the same way. Here ``asia -- tub``, which 5000 rows
# are too few to show, is put back, and the learned class is the true one.

helped = GES(required=[("asia", "tub")]).fit(frame)
plot_graph(helped, truth=bundle.truth, title="Required: asia -- tub")

# %%
# The forbidden pair costs score: under the same BDeu, the free network is
# better.

print(f"Free {free.score_:.1f}, with the forbidden pair {constrained.score_:.1f}")
